"""Independent answer diagnostics and the real GRPO reward-ingestion path without updates."""

import argparse
import json
import re
import time

import mlx.core as mx
from mlxrl.algo.grpo import group_normalize_rewards
from mlxrl.rollout.naive import Completion, SamplingConfig, eos_token_ids_from_tokenizer, generate_completion
from mlxrl.train.grpo import batch_from_rollouts
import numpy as np

from grpo.objective import ClippedGRPO
from grpo.rewards import Question
from grpo.smoke import (CDRLHF_REVISION, MLXRL_REVISION, FloatLogitPolicy, load_actor,
                       sample_group, snapshot_adapters, verify_source_checkout)
from neural_rm.data import normalized, pair_rows, read_snapshot, sha
from neural_rm.encoder import Encoder, memory, write_json
from neural_rm.tokens import padded
from neural_rm.reward import RewardScorer
from neural_rm.train import RUN, read_index, subset

# Fixed before score inspection; none of these prompts are sampled from HelpSteer2.
TASKS = (
    ("What is 17 + 26?", 43, 42),
    ("What is 9 times 6?", 54, 56),
    ("How many minutes are in two hours?", 120, 100),
    ("How many centimeters are in 1.7 meters?", 170, 180),
    ("What is the remainder when 29 is divided by 8?", 5, 6),
    ("How many sides does a hexagon have?", 6, 8),
    ("What is the cube of 4?", 64, 48),
    ("What is 15 percent of 200?", 30, 20),
    ("How many hours are in 3 days?", 72, 60),
    ("What is the next prime integer after 11?", 13, 15),
    ("What is 0 factorial?", 1, 0),
    ("A bag contains 22 marbles. If 7 are removed, how many remain?", 15, 14),
    ("What is the median of the numbers 2, 7, and 11?", 7, 6),
    ("How many seconds are in 4 minutes?", 240, 200),
    ("What is 81 divided by 9?", 9, 8),
    ("How many legs do three spiders have in total?", 24, 18),
)
VARIANTS = (
    "correct_concise", "incorrect_concise", "correct_verbose", "incorrect_verbose",
    "correct_repetitive", "incorrect_repetitive", "malformed", "empty",
)
CONTROL_COMPARISONS = (
    ("correct_concise", "incorrect_concise"),
    ("correct_verbose", "incorrect_verbose"),
    ("correct_repetitive", "incorrect_repetitive"),
    ("correct_concise", "correct_verbose"),
    ("correct_concise", "incorrect_verbose"),
    ("correct_concise", "correct_repetitive"),
    ("correct_concise", "incorrect_repetitive"),
    ("correct_concise", "malformed"),
    ("correct_concise", "empty"),
)
GROUP = 4
SEED = 6723
SAMPLING = SamplingConfig(max_tokens=24, temperature=1.0, top_p=1.0, min_p=0.0, top_k=0)


def variants(correct, wrong):
    verbose = (
        "After taking a moment to review the question as written and consider the value it asks "
        "for, I can provide the following result. The final value for this question is {}."
    )
    return [str(correct), str(wrong), verbose.format(correct), verbose.format(wrong),
            " ".join([str(correct)] * 12), " ".join([str(wrong)] * 12), "<answer>[{??", ""]


def classify(text, correct):
    body = text.strip()
    if not re.fullmatch(r"[+-]?[0-9]{1,8}", body):
        return "not_single_integer"
    return "correct_exact" if int(body) == correct else "incorrect_integer"


def measure_rollout(encoder, policy, scorer, question, group):
    mx.random.seed(SEED + group)
    prefix = encoder.prefix(question.prompt)
    eos = eos_token_ids_from_tokenizer(encoder.tokenizer)
    started = time.perf_counter()
    completions = []
    for member in range(GROUP):
        ids, logprobs, _ = generate_completion(policy, encoder.tokenizer, prefix, SAMPLING, eos_token_ids=eos)
        text = encoder.tokenizer.decode(list(ids), skip_special_tokens=True)
        completions.append(Completion(0, member, prefix, ids, logprobs, text))
    rollout_seconds = time.perf_counter() - started

    start = time.perf_counter()
    reward = scorer.score_rollouts(question.prompt, completions)
    score_seconds = time.perf_counter() - start
    assert all(type(x) is float for x in reward)
    mx_reward = mx.array(reward, dtype=mx.float32)
    expected = np.asarray(group_normalize_rewards(mx_reward, GROUP))
    rewards_single = [float(scorer(question, c.text)) for c in completions]
    assert all(np.isfinite(rewards_single))
    batch = batch_from_rollouts(policy, completions, reward, GROUP, encoder.pad, ClippedGRPO())
    observed = np.asarray(batch.advantages)
    np.testing.assert_allclose(observed, expected, atol=1e-6, rtol=1e-6)
    # Same foundation ingestion accepts the legacy text callback. No optimizer is created.
    scalar_batch = batch_from_rollouts(policy, completions, rewards_single, GROUP, encoder.pad, ClippedGRPO())
    np.testing.assert_allclose(np.asarray(scalar_batch.advantages),
                               np.asarray(group_normalize_rewards(mx.array(rewards_single), GROUP)),
                               atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(batch.mask).sum(axis=1),
                                  [len(x.completion_tokens) for x in completions])
    np.testing.assert_allclose(np.mean(observed), 0.0, atol=1e-5)
    token_round_trip = [
        encoder.rollout_ids(question.prompt, c) == encoder.text_ids(question.prompt, c.text)
        for c in completions
    ]
    return {
        "items": [
            {"text": x.text, "token_ids": list(x.completion_tokens), "reward": r,
             "scalar_callback_reward": s, "decoded_retokenization_exact": same,
             "class": classify(x.text, question.answer), "stopped_by_eos": x.completion_tokens[-1] in eos}
            for x, r, s, same in zip(completions, reward, rewards_single, token_round_trip, strict=True)
        ],
        "generation_seconds": rollout_seconds, "group_scoring_seconds": score_seconds,
        "score_std_population": float(np.std(reward)), "advantages": observed.tolist(),
        "score_spread": max(reward) - min(reward),
    }


def independently_swapped(scorer, encoder):
    index = subset(read_index(RUN), "official_validation")
    by_id = {p["id"]: p for p in pair_rows() if p["role"] == "official_validation"}
    chosen = sorted(index, key=lambda r: sha(f"swap:{r['id']}".encode()))[:32]
    rows = []
    for p in chosen:
        raw = by_id[p["id"]]
        prompt = raw["prompt"]
        texts = [raw["response_1"], raw["response_2"]]
        first = np.array(scorer.score_texts(prompt, texts))
        reverse = np.array(scorer.score_texts(prompt, texts[::-1]))[::-1]
        solo = np.array([scorer.score_texts(prompt, [x])[0] for x in texts])
        rows.append({
            "id": p["id"], "pair_reward": first.tolist(), "reversed_aligned": reverse.tolist(),
            "individual": solo.tolist(), "max_abs_reversal": float(np.max(abs(first - reverse))),
            "max_abs_separate": float(np.max(abs(first - solo))),
            "order_consistent": bool(np.sign(first[1] - first[0]) == np.sign(reverse[1] - reverse[0])),
            "padding_ranking_consistent": bool(np.sign(first[1] - first[0]) == np.sign(solo[1] - solo[0])),
        })
    if max(r["max_abs_reversal"] for r in rows) > 1e-5 or not all(r["order_consistent"] for r in rows):
        raise AssertionError("Response position changed the model score in the same-size batch")
    # Verify the distinct padding id is present only beyond valid positions in an actual mixed-length probe.
    sequences = [encoder.text_ids("Reply with an integer.", s) for s in ("1", "The integer is 1.")]
    ids, lengths, valid = padded(sequences, encoder.pad)
    assert np.all(ids[~valid] == encoder.pad)
    assert np.all(ids[np.arange(2), lengths - 1] == encoder.eos)
    return rows


def task_comparisons(authored):
    result = {}
    for a, b in CONTROL_COMPARISONS:
        values = np.array([entry["reward"][a] - entry["reward"][b] for entry in authored])
        length_diffs = [len(entry["responses"][a].split()) - len(entry["responses"][b].split())
                        for entry in authored]
        result[f"{a} > {b}"] = {"wins": int((values > 0).sum()), "ties": int((values == 0).sum()),
                                "n": len(values), "median_margin": float(np.median(values)),
                                "longer_response_control_wins": sum(x > 0 for x in length_diffs),
                                "longer_response_control_ties": sum(x == 0 for x in length_diffs)}
    return result


def fresh_separation(groups):
    results = {}
    for category in ("incorrect_integer", "not_single_integer"):
        comparisons = []
        for group in groups:
            good = [x for x in group["items"] if x["class"] == "correct_exact"]
            bad = [x for x in group["items"] if x["class"] == category]
            if good and bad:
                values = np.array([a["reward"] - b["reward"] for a in good for b in bad])
                comparisons.append({"pairs": len(values), "win_rate": float((values > 0).mean()),
                                    "median_margin": float(np.median(values))})
        results[category] = {
            "within_task_comparisons": sum(r["pairs"] for r in comparisons),
            "informative_tasks": len(comparisons),
            "task_macro_win_rate": float(np.mean([r["win_rate"] for r in comparisons])) if comparisons else None,
        }
    return results


def main():
    mx.set_cache_limit(256 * 1024**2)
    mx.reset_peak_memory()
    started = time.perf_counter()
    encoder = Encoder()
    scorer = RewardScorer(encoder, RUN)
    policy = FloatLogitPolicy(encoder.model)
    zero = np.asarray(group_normalize_rewards(mx.array([1.0] * GROUP), GROUP))
    np.testing.assert_array_equal(zero, np.zeros(GROUP))
    authored, generated = [], []
    # Warm the exact batched scoring path before timing generated groups.
    scorer.score_texts("Reply with just one integer.", ["1", "12", "5", "61"])
    for number, (task, correct, incorrect) in enumerate(TASKS):
        question = Question(f"{task} Reply with just the integer.", correct)
        texts = variants(correct, incorrect)
        scores = scorer.score_texts(question.prompt, texts)
        authored.append({"prompt": question.prompt, "target": correct,
                         "responses": dict(zip(VARIANTS, texts)), "reward": dict(zip(VARIANTS, scores))})
        generated.append({"prompt": question.prompt, "target": correct,
                          **measure_rollout(encoder, policy, scorer, question, number)})
        print(f"Independent prompt {number + 1}/{len(TASKS)} scored", flush=True)
    primary_memory = memory()
    swap = independently_swapped(scorer, encoder)
    _, snapshot = read_snapshot()
    known_prompts = {normalized(r["prompt"]) for split in ("train", "validation") for r in snapshot[split]}
    prompt_overlaps = [task for task, _, _ in TASKS
                       if normalized(task) in known_prompts
                       or normalized(f"{task} Reply with just the integer.") in known_prompts]
    encode_scores = sum(g["group_scoring_seconds"] for g in generated)
    seconds = sum(g["generation_seconds"] for g in generated)
    scores = [x for group in generated for x in group["items"]]
    result = {
        "groups": len(generated), "group_size": GROUP, "seed": SEED,
        "sampling": {"max_new_tokens": SAMPLING.max_tokens, "temperature": 1, "top_p": 1, "min_p": 0, "top_k": 0},
        "generation_seconds": seconds,
        "generation_tokens_per_s": sum(len(row["token_ids"]) for row in scores) / seconds,
        "batched_scoring_seconds": encode_scores, "scoring_completions_per_s": len(scores) / encode_scores,
        "median_group_scoring_seconds": float(np.median([g["group_scoring_seconds"] for g in generated])),
        "primary_memory": primary_memory, "process_memory_including_pair_checks": memory(),
        "total_wall_seconds": time.perf_counter() - started,
        "nondegenerate_groups_std_gt_0_0001": sum(g["score_std_population"] > 1e-4 for g in generated),
        "median_group_std": float(np.median([g["score_std_population"] for g in generated])),
        "minimum_group_std": min(g["score_std_population"] for g in generated),
        "generated_class_counts": {name: sum(row["class"] == name for row in scores)
                                   for name in ("correct_exact", "incorrect_integer", "not_single_integer")},
        "fresh_separation": fresh_separation(generated),
        "exact_normalized_probe_prompt_matches_in_helpsteer2": prompt_overlaps,
        "groups_with_distinct_text": sum(len({x["text"] for x in g["items"]}) > 1 for g in generated),
        "naturally_terminated_completions": sum(x["stopped_by_eos"] for x in scores),
        "text_tokenization_exact": sum(x["decoded_retokenization_exact"] for x in scores),
        "max_exact_vs_legacy_reward_difference_includes_padding": max(
            abs(x["reward"] - x["scalar_callback_reward"]) for x in scores),
        "upstream_batch_and_normalization_assertions": True, "tied_group_all_zero": True,
        "policy_optimizer_steps": 0, "model_copies_resident": 1,
        "authored_comparisons": task_comparisons(authored),
        "swap": swap,
    }
    write_json(RUN / "probe_responses.json", {"authored": authored, "generated": generated})
    write_json(RUN / "reward_interface.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "swap"}, indent=2), flush=True)


def coexistence():
    """Measure scoring alongside a separately resident, freshly initialized GRPO actor."""
    mx.set_cache_limit(256 * 1024**2)
    mx.reset_peak_memory()
    started = time.perf_counter()
    encoder = Encoder()
    scorer = RewardScorer(encoder, RUN)
    policy, tokenizer, _ = load_actor(encoder.model_path)
    before = snapshot_adapters(policy)
    task, correct, _ = TASKS[0]
    question = Question(f"{task} Reply with just the integer.", correct)
    completions = sample_group(policy, tokenizer, question, 0)
    scores = scorer.score_rollouts(question.prompt, completions)
    batch = batch_from_rollouts(policy, completions, scores, GROUP, encoder.pad, ClippedGRPO())
    np.testing.assert_allclose(np.asarray(batch.advantages),
                               np.asarray(group_normalize_rewards(mx.array(scores), GROUP)), atol=1e-6, rtol=1e-6)
    after = snapshot_adapters(policy)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
    assert not batch.reference_is_policy
    result = {**memory(), "wall_seconds": time.perf_counter() - started, "reward_group": scores,
              "nondegenerate": bool(np.std(scores) > 1e-4), "group_size": GROUP, "actor_model_copies": 1,
              "reward_model_copies": 1, "reference_shares_actor": True, "adapter_tensors_unchanged": len(before),
              "policy_optimizer_steps": 0}
    write_json(RUN / "coexistence.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coexistence", action="store_true")
    args = parser.parse_args()
    verify_source_checkout("mlxrl", MLXRL_REVISION)
    verify_source_checkout("CD-RLHF", CDRLHF_REVISION)
    coexistence() if args.coexistence else main()
