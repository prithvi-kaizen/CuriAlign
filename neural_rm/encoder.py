"""Frozen OLMo2 EOS pooling and resumable, split-scoped feature extraction."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
import resource
import time

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
import numpy as np

from grpo.model_setup import MODEL_REVISION, PROBES as FOUNDATION_PROMPTS, chat_ids
from neural_rm.data import MANIFEST, ROOT, file_sha, pair_rows, sha
from neural_rm.tokens import padded, terminal_ids
from neural_rm.train import RUN

MODEL = ROOT / ".grpo-runs/foundation-001/olmo2-q8"
FILES = {
    "model.safetensors": "f3e9abe3fd09ad5e4136d42a3a5f6988fb2e62942dc1192ca63aebfd1d6f9580",
    "config.json": "bef8b51f01d8c6bdca4261a0facaacd9e8bfcb97dac764a1254f6ab3ae161154",
    "tokenizer.json": "18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300",
    "tokenizer_config.json": "58d66e66689696fc96a2ea1e6e1c365a7cda5b1a1361109c564475381e8f6a25",
    "chat_template.jinja": "fe689ffbd6a4e2d0532d7480696b065b10e0e1eff3f9b9fc4bea415761e4bf4a",
}
POOL = "one-terminal-eos-v1"
CONTEXT = 4096
FEATURE_DIM = 2048
TOKEN_BUDGET = 4096
MAX_BATCH = 32


def write_json(path, value):
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def memory():
    return {"mlx_peak_bytes": mx.get_peak_memory(),
            "macos_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


class Encoder:
    def __init__(self, model_path=MODEL):
        self.model_path = Path(model_path)
        for name, expected in FILES.items():
            if file_sha(self.model_path / name) != expected:
                raise ValueError(f"Foundation artifact differs: {name}")
        foundation = json.loads((MODEL.parent / "hf.json").read_text())
        if foundation["revision"] != MODEL_REVISION:
            raise ValueError("Unexpected foundation provenance")
        if mx.default_device() != mx.gpu:
            raise RuntimeError("Reward encoder requires the tested Metal device")
        self.model, self.tokenizer = load(
            str(self.model_path), trust_remote_code=False,
            tokenizer_config={"trust_remote_code": False},
        )
        self.model.freeze()
        self.model.eval()
        # Keep the converted floating parameters in their stored BF16 dtype.
        # The causal backbone's final state is materialized as FP32 for caching.
        if tree_flatten(self.model.trainable_parameters()):
            raise AssertionError("Encoder unexpectedly has trainable leaves")
        self.eos = self.tokenizer.eos_token_id
        self.pad = self.tokenizer.pad_token_id
        if (self.eos, self.pad) != (100257, 100277):
            raise ValueError("Unexpected EOS/PAD convention")
        if [list(self.prefix(p)) for p in FOUNDATION_PROMPTS] != foundation["prompt_ids"]:
            raise AssertionError("Reward chat prefix differs from the verified Hugging Face IDs")

    @lru_cache(maxsize=2048)
    def prefix(self, prompt):
        return chat_ids(self.tokenizer, prompt)

    def text_ids(self, prompt, response):
        answer = self.tokenizer.encode(response, add_special_tokens=False)
        return terminal_ids(self.prefix(prompt), answer, self.eos)

    def rollout_ids(self, prompt, completion):
        prefix = self.prefix(prompt)
        if tuple(completion.prompt_tokens) != prefix:
            raise ValueError("Rollout prefix does not match reward prompt formatting")
        return terminal_ids(prefix, completion.completion_tokens, self.eos)

    def features(self, sequences):
        inputs, lengths, validity = padded(sequences, self.pad)
        if inputs.shape[1] > CONTEXT:
            raise ValueError(f"Whole response exceeds the {CONTEXT}-token context")
        rows = np.arange(len(sequences))
        if not np.all(inputs[rows, lengths - 1] == self.eos):
            raise ValueError("Terminal pooling requires a real EOS at the final valid index")
        # Causal attention prevents right pads from influencing valid states.
        # Do not mask by token ID because BOS equals EOS for this tokenizer.
        hidden = self.model.model(mx.array(inputs))
        selected = mx.stop_gradient(hidden[mx.array(rows), mx.array(lengths - 1)].astype(mx.float32))
        value = np.asarray(selected)
        if value.shape != (len(sequences), FEATURE_DIM) or not np.isfinite(value).all():
            raise ValueError("Nonfinite or unexpected pooled representation")
        assert np.all(validity[rows, lengths - 1])
        return value


def batch_plan(sequences):
    start = 0
    while start < len(sequences):
        end = start + 1
        width = len(sequences[start])
        while end < len(sequences) and end - start < MAX_BATCH:
            width = max(width, len(sequences[end]))
            if (end - start + 1) * width > TOKEN_BUDGET:
                break
            end += 1
        yield start, end
        start = end


def catalog(encoder):
    pairs = []
    sequences = {}
    for row in pair_rows():
        strength = row["preference_strength"]
        if row["role"] == "rm_train" and strength == 0:
            continue
        encoded = [encoder.text_ids(row["prompt"], row[f"response_{i}"]) for i in (1, 2)]
        pairs.append({
            "id": row["id"], "role": row["role"], "family": row["family"], "strength": strength,
            "lengths": [len(ids) for ids in encoded],
            "word_counts": [len(row[f"response_{i}"].split()) for i in (1, 2)],
            "features": None,
        })
        if max(map(len, encoded)) <= CONTEXT:
            for ids in encoded:
                sequences.setdefault(ids, None)
            pairs[-1]["features"] = encoded
    ordered = sorted(sequences, key=lambda ids: (len(ids), ids))
    index = {ids: i for i, ids in enumerate(ordered)}
    for row in pairs:
        if row["features"] is not None:
            row["features"] = [index[ids] for ids in row["features"]]
    return ordered, pairs


def encoder_checks(encoder, sequences):
    lengths = np.array([len(x) for x in sequences])
    indices = [int(np.searchsorted(lengths, target)) for target in (48, 92, 170, 300)]
    chosen = [sequences[min(i, len(sequences) - 1)] for i in indices]
    solo = np.stack([encoder.features([s])[0] for s in chosen])
    together = encoder.features(chosen)
    swapped = encoder.features(list(reversed(chosen)))[::-1]
    def relative_error(a, b):
        return np.max(np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-8))
    pad = float(relative_error(solo, together))
    order = float(relative_error(together, swapped))
    if pad > 0.035 or order > 0.035:
        raise AssertionError(f"Hidden-state batch invariance failed: {pad}, {order}")
    probe = chosen[0]
    x = mx.array([probe])
    # Recompute the last state from the direct backbone path and verify the
    # labeled EOS position is returned by the pooled path.
    direct = np.asarray(encoder.model.model(x)[0, len(probe) - 1].astype(mx.float32))
    np.testing.assert_array_equal(direct, solo[0])
    perturbed = (*probe[:-2], (probe[-2] + 1) % 100352, probe[-1])
    context_diff = float(np.linalg.norm(encoder.features([perturbed])[0] - solo[0]))
    assert context_diff > 0
    return {"probe_lengths": list(map(len, chosen)), "foundation_hf_tokenizer_prompts_exact": True,
            "solo_vs_padded_relative_l2_max": pad,
            "batch_reverse_relative_l2_max": order, "direct_eos_hidden_exact": True,
            "changed_answer_token_feature_l2": context_diff}


def extract(output, quick):
    output.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(256 * 1024**2)
    mx.reset_peak_memory()
    started = time.perf_counter()
    encoder = Encoder()
    sequences, pairs = catalog(encoder)
    batches = list(batch_plan(sequences))
    fingerprint = sha(json.dumps({
        "pair_index": pairs, "model": FILES, "pool": POOL,
        "features": len(sequences), "manifest_sha256": file_sha(MANIFEST),
        "token_budget": TOKEN_BUDGET, "max_batch": MAX_BATCH, "context": CONTEXT,
        "compute_dtype": "stored BF16",
    }, sort_keys=True).encode())
    shape = (len(sequences), FEATURE_DIM)
    total_tokens = sum(map(len, sequences))
    checks = encoder_checks(encoder, sequences)
    print(f"{shape[0]} unique sequences, {total_tokens} actual tokens, {len(batches)} batches", flush=True)
    print(json.dumps(checks), flush=True)
    if quick:
        before = time.perf_counter()
        tested = [batches[int(q * (len(batches) - 1))] for q in (.15, .40, .60, .80, .95)]
        tokens = 0
        for lo, hi in tested:
            encoder.features(sequences[lo:hi])
            tokens += sum(map(len, sequences[lo:hi]))
        print("representative prefill tokens/s", tokens / (time.perf_counter() - before), memory(), flush=True)
        return

    feature_path = output / "features.npy"
    state_path = output / "encode_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["fingerprint"] != fingerprint:
            raise ValueError("Cannot resume a mismatched cache")
        cache = np.lib.format.open_memmap(feature_path, mode="r+")
        if cache.shape != shape or cache.dtype != np.float32:
            raise ValueError("Cache shape or dtype mismatch")
    else:
        cache = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float32, shape=shape)
        state = {"fingerprint": fingerprint, "next_batch": 0, "seconds": 0.0,
                 "tokens": 0, "maximum_mlx_bytes": 0, "maximum_rss_bytes": 0}
        write_json(output / "pair_index.json", pairs)
        write_json(state_path, state)
    phase_start = time.perf_counter()
    base_time = state["seconds"]
    for n in range(state["next_batch"], len(batches)):
        lo, hi = batches[n]
        cache[lo:hi] = encoder.features(sequences[lo:hi])
        state["tokens"] += sum(map(len, sequences[lo:hi]))
        if (n + 1) % 25 == 0 or n + 1 == len(batches):
            cache.flush()
            stats = memory()
            state.update(next_batch=n + 1, seconds=base_time + time.perf_counter() - phase_start,
                         maximum_mlx_bytes=max(state["maximum_mlx_bytes"], stats["mlx_peak_bytes"]),
                         maximum_rss_bytes=max(state["maximum_rss_bytes"], stats["macos_max_rss_bytes"]))
            write_json(state_path, state)
            print(f"Encoded {hi}/{shape[0]} sequences, {state['tokens']} tokens, "
                  f"{state['tokens'] / state['seconds']:.0f} tokens/s", flush=True)
    assert state["tokens"] == total_tokens
    write_json(output / "encoding.json", {
        **state, "checks": checks, "complete": True, "shape": list(shape),
        "batches": len(batches), "features_sha256": file_sha(feature_path),
        "throughput_actual_tokens_s": total_tokens / state["seconds"],
        "last_invocation_wall_s": time.perf_counter() - started,
        "manifest_sha256": file_sha(MANIFEST), "pair_index_sha256": file_sha(output / "pair_index.json"),
        "compute_dtype": "stored BF16 floats with packed affine INT8", "pool": POOL,
        "backbone_sha256": FILES["model.safetensors"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    extract(args.output, args.quick)
