"""Run a bounded, online GRPO foundation check on the pinned local SFT model."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import resource
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from mlxrl.policy.logprobs import adapters_disabled, completion_logprobs, pad_token_id_from_tokenizer
from mlxrl.policy.model import LoRAConfig, load_policy_with_lora
from mlxrl.rollout.naive import (
    Completion,
    SamplingConfig,
    eos_token_ids_from_tokenizer,
    generate_completion,
)
from mlxrl.train.grpo import batch_from_rollouts, optimizer_step

from grpo.model_setup import MODEL_ID, MODEL_REVISION, PROBES, chat_ids
from grpo.objective import ClippedGRPO
from grpo.rewards import QUESTIONS, verified_answer

ROOT = Path(__file__).resolve().parents[1]
MLXRL_REVISION = "d2d9ea89a7168b9737a574ee2cc510af29a0acab"
CDRLHF_REVISION = "467189a5b437cf31208372821cf8fcb8cf77c095"
GROUP_SIZE = 4
MAX_TOKENS = 12
MAX_GROUPS = 16
UPDATES = 3
SEED = 417
LEARNING_RATE = 1e-4
BETA = 0.02
CACHE_LIMIT = 256 * 1024**2
LOGPROB_TOLERANCE = 0.03
SAMPLING = SamplingConfig(
    max_tokens=MAX_TOKENS, temperature=1.0, top_p=1.0, min_p=0.0, top_k=0,
    record_sampler_top_k=1,
)
LORA = LoRAConfig(rank=4, scale=8.0, dropout=0.0, target_suffixes=("q_proj", "v_proj"))


class FloatLogitPolicy(nn.Module):
    """Give sampling and loss the same float32 logits and expose frozen features."""

    def __init__(self, language_model):
        super().__init__()
        self.language_model = language_model

    def __call__(self, ids, cache=None):
        return self.language_model(ids, cache=cache).astype(mx.float32)

    def make_cache(self):
        return make_prompt_cache(self.language_model)

    def reference_hidden_states(self, ids):
        """Final frozen OLMo2 features for a future scorer, without a curiosity reward."""
        with adapters_disabled(self):
            features = mx.stop_gradient(self.language_model.model(ids).astype(mx.float32))
            mx.eval(features)
        return features


class MeasuredAdam(optim.Adam):
    """Observe the exact upstream gradient tree before Adam applies it."""

    def update(self, model, gradients):
        squares = [mx.sum(g.astype(mx.float32) ** 2) for _, g in tree_flatten(gradients)]
        self.last_gradient_norm = float(mx.sqrt(sum(squares)))
        if not math.isfinite(self.last_gradient_norm):
            raise FloatingPointError("Nonfinite adapter gradient")
        super().update(model, gradients)


def verify_source_checkout(name, revision):
    path = ROOT / "references" / name
    def git(*command):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(path), *command], text=True
        ).strip()
    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain"):
        raise RuntimeError(f"{name} must be clean and pinned at {revision}")


def load_actor(path):
    core, tokenizer, layout = load_policy_with_lora(str(path), LORA)
    # Quantized weights stay packed integers. Float32 arithmetic reduces numeric
    # drift between the cached generation and the teacher-forced likelihood pass.
    core.set_dtype(mx.float32)
    policy = FloatLogitPolicy(core)
    policy.eval()
    return policy, tokenizer, layout


def snapshot_adapters(policy):
    return {key: np.array(value) for key, value in tree_flatten(policy.trainable_parameters())}


def frozen_fingerprint(policy):
    digest = hashlib.sha256()
    adapters = dict(tree_flatten(policy.trainable_parameters()))
    for key, value in sorted(tree_flatten(policy.parameters())):
        if key not in adapters:
            array = np.asarray(value)
            digest.update(f"{key}:{array.dtype}:{array.shape}\n".encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def probe(policy, tokenizer, reference):
    ids = mx.array([chat_ids(tokenizer, PROBES[0])], dtype=mx.int32)
    if reference:
        with adapters_disabled(policy):
            logits = np.array(policy(ids)[0, -1])
        return logits, np.array(policy.reference_hidden_states(ids))
    return np.array(policy(ids)[0, -1])


def greedy_probe(policy, tokenizer):
    ids = chat_ids(tokenizer, PROBES[0])
    sampling = SamplingConfig(max_tokens=4, temperature=0.0, top_p=1.0)
    tokens, _, text = generate_completion(policy, tokenizer, ids, sampling)
    return {"token_ids": list(tokens), "text": text}


def sample_group(policy, tokenizer, question, group_index):
    ids = chat_ids(tokenizer, question.prompt)
    eos_ids = eos_token_ids_from_tokenizer(tokenizer)
    mx.random.seed(SEED + group_index)
    rows = []
    for member in range(GROUP_SIZE):
        sampler_trace = []
        tokens, logprobs, _ = generate_completion(
            policy, tokenizer, ids, SAMPLING, eos_token_ids=eos_ids, sampler_trace=sampler_trace
        )
        text = tokenizer.decode(list(tokens), skip_special_tokens=True)
        rows.append(Completion(0, member, ids, tokens, logprobs, text, tuple(sampler_trace)))
    return rows


def verify_probabilities(policy, batch, completions, pad_id):
    """Use actual behavior logprobs and verify equivalent trainer computations."""
    width = batch.mask.shape[1]
    expected = []
    sampled = []
    raw_to_sampler = 0.0
    for row in completions:
        length = len(row.completion_tokens)
        expected.append([1.0] * length + [0.0] * (width - length))
        behavior = [point.logprob for point in row.sampler_trace]
        raw_to_sampler = max(raw_to_sampler, max(abs(p - q) for p, q in zip(
            row.old_policy_logprobs, behavior, strict=True
        )))
        sampled.append(behavior + [0.0] * (width - length))
    np.testing.assert_array_equal(np.asarray(batch.mask), expected)
    actual = mx.array(sampled, dtype=mx.float32)
    cached_to_teacher = float(mx.max(mx.abs((batch.old_policy_logprobs - actual) * batch.mask)))
    if raw_to_sampler > 2e-5 or cached_to_teacher > LOGPROB_TOLERANCE:
        raise AssertionError(
            f"Behavior-likelihood mismatch: sampler normalization={raw_to_sampler}, "
            f"cached versus teacher={cached_to_teacher}"
        )
    with adapters_disabled(policy):
        reference = completion_logprobs(
            policy, batch.prompt_token_ids, batch.completion_token_ids, pad_id
        )
        reference_error = float(mx.max(mx.abs((reference.logprobs - batch.reference_logprobs) * batch.mask)))
    if reference_error > LOGPROB_TOLERANCE:
        raise AssertionError(f"Frozen cached/teacher logprobs differ by {reference_error}")
    return replace(batch, old_policy_logprobs=mx.stop_gradient(actual)), {
        "sampler_vs_raw_max_abs_logprob_error": raw_to_sampler,
        "sampler_vs_old_teacher_max_abs_logprob_error": cached_to_teacher,
        "cached_vs_teacher_reference_max_abs_logprob_error": reference_error,
    }


def adapter_delta(initial, current):
    if initial.keys() != current.keys():
        raise AssertionError("Adapter parameter names changed")
    return max(float(np.max(np.abs(initial[key] - current[key]))) for key in initial)


def run(model_path, output, reward_fn=verified_answer):
    verify_source_checkout("mlxrl", MLXRL_REVISION)
    verify_source_checkout("CD-RLHF", CDRLHF_REVISION)
    output.mkdir(parents=True)
    if mx.default_device() != mx.gpu:
        raise RuntimeError("Training requires the Apple Silicon GPU")
    mx.set_cache_limit(CACHE_LIMIT)
    mx.reset_peak_memory()
    overall = time.perf_counter()

    mx.random.seed(SEED)
    start = time.perf_counter()
    policy, tokenizer, layout = load_actor(model_path)
    load_seconds = time.perf_counter() - start
    baseline = snapshot_adapters(policy)
    initial_frozen = frozen_fingerprint(policy)
    reference_logits, reference_features = probe(policy, tokenizer, reference=True)
    np.testing.assert_array_equal(probe(policy, tokenizer, reference=False), reference_logits)
    pad_id = pad_token_id_from_tokenizer(tokenizer)
    optimizer = MeasuredAdam(learning_rate=LEARNING_RATE)
    algorithm = ClippedGRPO()
    episodes = []
    updates = []
    rollout_seconds = 0.0
    rollout_tokens = 0
    training_seconds = 0.0
    blank_control = None
    loop_start = time.perf_counter()
    for group_index in range(MAX_GROUPS):
        question = QUESTIONS[group_index % len(QUESTIONS)]
        start = time.perf_counter()
        completions = sample_group(policy, tokenizer, question, group_index)
        elapsed = time.perf_counter() - start
        count = sum(len(completion.completion_tokens) for completion in completions)
        rollout_tokens += count
        rollout_seconds += elapsed
        rewards = [float(reward_fn(question, c.text)) for c in completions]
        if not all(math.isfinite(reward) for reward in rewards):
            raise ValueError("Rewards must be finite")
        training = max(rewards) != min(rewards)
        record = {
            "group": group_index, "seed": SEED + group_index, "question": asdict(question),
            "texts": [item.text for item in completions],
            "prompt_tokens": list(completions[0].prompt_tokens),
            "completion_tokens": [list(item.completion_tokens) for item in completions],
            "sampler_logprobs": [[t.logprob for t in item.sampler_trace] for item in completions],
            "rewards": rewards, "rollout_seconds": elapsed, "rollout_tokens": count,
            "nondegenerate": training,
        }
        episodes.append(record)
        with (output / "groups.jsonl").open("a") as log:
            print(json.dumps(record), file=log, flush=True)
        print(f"Group {group_index}: rewards {rewards}, {count} tokens, {elapsed:.2f}s", flush=True)
        if not training:
            continue

        start = time.perf_counter()
        batch = batch_from_rollouts(policy, completions, rewards, GROUP_SIZE, pad_id, algorithm)
        batch, parity = verify_probabilities(policy, batch, completions, pad_id)
        if blank_control is None:
            zero_optimizer = MeasuredAdam(learning_rate=LEARNING_RATE)
            masked = replace(batch, advantages=mx.zeros_like(batch.advantages))
            same_adapters = snapshot_adapters(policy)
            optimizer_step(policy, zero_optimizer, masked, 0.0, pad_id, algorithm, micro_batch_size=1)
            delta = adapter_delta(same_adapters, snapshot_adapters(policy))
            blank_control = {"beta": 0.0, "gradient_norm": zero_optimizer.last_gradient_norm,
                             "adapter_max_delta": delta}
            if delta != 0.0 or zero_optimizer.last_gradient_norm != 0.0:
                raise AssertionError("Zero-advantage control unexpectedly changed adapters")
            del zero_optimizer

        # First update isolates the policy gradient. Subsequent updates add reference KL.
        beta = 0.0 if not updates else BETA
        before = snapshot_adapters(policy)
        update_start = time.perf_counter()
        metrics = optimizer_step(policy, optimizer, batch, beta, pad_id, algorithm, micro_batch_size=1)
        optimizer_seconds = time.perf_counter() - update_start
        delta = adapter_delta(before, snapshot_adapters(policy))
        if optimizer.last_gradient_norm <= 0.0 or delta <= 0.0:
            raise AssertionError("Nondegenerate group failed to update adapters")
        elapsed = time.perf_counter() - start
        training_seconds += elapsed
        update = {
            "group": group_index, "beta": beta, "advantages": batch.advantages.tolist(),
            "completion_mask": batch.mask.tolist(), "adapter_max_delta": delta,
            "gradient_norm": optimizer.last_gradient_norm, "training_seconds": elapsed,
            "optimizer_seconds": optimizer_seconds, **parity,
            "metrics": asdict(metrics),
        }
        updates.append(update)
        with (output / "updates.jsonl").open("a") as log:
            print(json.dumps(update), file=log, flush=True)
        print(f"Update {len(updates)}: gradient {optimizer.last_gradient_norm:.6g}, "
              f"adapter delta {delta:.6g}, {elapsed:.2f}s", flush=True)
        if len(updates) == UPDATES:
            break
    loop_seconds = time.perf_counter() - loop_start

    if len(updates) != UPDATES:
        raise RuntimeError(f"Bounded smoke test produced only {len(updates)} of {UPDATES} required updates")
    measured_training_peak = mx.get_peak_memory()
    frozen_after = frozen_fingerprint(policy)
    if initial_frozen != frozen_after:
        raise AssertionError("Frozen backbone fingerprint changed")
    final_reference_logits, final_reference_features = probe(policy, tokenizer, reference=True)
    np.testing.assert_array_equal(final_reference_logits, reference_logits)
    np.testing.assert_array_equal(final_reference_features, reference_features)
    final_logits = probe(policy, tokenizer, reference=False)
    logits_delta = float(np.max(np.abs(final_logits - reference_logits)))
    if logits_delta <= 0.0:
        raise AssertionError("Adapter updates did not change the policy's probe logits")
    original_greedy = greedy_probe(policy, tokenizer)
    adapter_path = output / "adapters.safetensors"
    mx.save_safetensors(str(adapter_path), dict(tree_flatten(policy.trainable_parameters())))
    final_adapter = snapshot_adapters(policy)
    mx.eval(policy.parameters())
    del policy, optimizer, batch
    gc.collect()
    mx.clear_cache()

    reload_start = time.perf_counter()
    reloaded, reloaded_tokenizer, _ = load_actor(model_path)
    reloaded.load_weights(str(adapter_path), strict=False)
    if adapter_delta(final_adapter, snapshot_adapters(reloaded)) != 0.0:
        raise AssertionError("Adapter arrays did not reload exactly")
    if chat_ids(tokenizer, PROBES[0]) != chat_ids(reloaded_tokenizer, PROBES[0]):
        raise AssertionError("Checkpoint reload changed tokenizer behavior")
    np.testing.assert_array_equal(probe(reloaded, reloaded_tokenizer, reference=False), final_logits)
    if greedy_probe(reloaded, reloaded_tokenizer) != original_greedy:
        raise AssertionError("Checkpoint reload changed greedy generation")
    reload_seconds = time.perf_counter() - reload_start
    with adapter_path.open("rb") as f:
        adapter_sha = hashlib.file_digest(f, "sha256").hexdigest()

    result = {
        "status": "validated", "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "model_path": str(model_path), "mlxrl_revision": MLXRL_REVISION,
        "cdrlhf_revision": CDRLHF_REVISION,
        "platform": platform.platform(), "versions": {
            p: importlib.metadata.version(p) for p in ("mlx", "mlx-lm", "inductive-mlxrl")
        },
        "sampling": asdict(SAMPLING), "group_size": GROUP_SIZE, "seed": SEED,
        "micro_batch_size": 1, "max_groups": MAX_GROUPS, "learning_rate": LEARNING_RATE,
        "optimizer": "Adam, no weight decay", "clip_epsilon": algorithm.epsilon,
        "loss_reduction": algorithm.loss_reduction, "lora": asdict(LORA), "layout": asdict(layout),
        "cache_limit_bytes": CACHE_LIMIT, "logprob_parity_tolerance": LOGPROB_TOLERANCE,
        "groups_attempted": len(episodes), "nondegenerate_groups": len(updates),
        "policy_updates": updates, "zero_advantage_control": blank_control,
        "adapter_max_delta_total": adapter_delta(baseline, final_adapter),
        "frozen_parameter_sha256_before": initial_frozen,
        "frozen_parameter_sha256_after": frozen_after,
        "reference_logits_and_features_exact": True, "policy_probe_logit_max_delta": logits_delta,
        "reference_hidden_shape": list(reference_features.shape),
        "rollout_generated_tokens": rollout_tokens, "rollout_seconds": rollout_seconds,
        "rollout_tokens_per_second": rollout_tokens / rollout_seconds,
        "training_seconds_including_numerical_checks": training_seconds,
        "training_loop_wall_seconds": loop_seconds, "load_seconds": load_seconds,
        "reload_seconds": reload_seconds, "total_wall_seconds": time.perf_counter() - overall,
        "mlx_peak_bytes_through_training": measured_training_peak,
        "mlx_peak_bytes_whole_process": mx.get_peak_memory(),
        "process_peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "adapter_file": adapter_path.name, "adapter_file_bytes": adapter_path.stat().st_size,
        "adapter_sha256": adapter_sha, "reloaded_probe_logits_exact": True,
        "reloaded_greedy_probe": original_greedy,
    }
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved verified smoke-test outputs to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.output)


if __name__ == "__main__":
    main()
