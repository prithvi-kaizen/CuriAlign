"""Summarize measured training cost and proxy coverage of training supervision."""

import json
import re
import statistics

from neural_rm.data import pair_rows
from reward_validation.design import CUTS, RUN, save
from reward_validation.examples import json_object


def coverage(rows):
    report = {"pairs": len(rows), "prompt_mentions_json_pairs": 0, "permission_word_pairs": 0,
              "zero_word_answers": 0, "answers_at_most_three_words": 0,
              "whole_json_object_answers": 0, "human_prefers_longer": 0, "unequal_word_length_pairs": 0}
    for p in rows:
        prompt = p["prompt"].lower()
        report["prompt_mentions_json_pairs"] += bool(re.search(r"\bjson\b", prompt))
        report["permission_word_pairs"] += bool(re.search(r"\b(?:permitted|prohibited|unauthorized|forbidden|permission)\b",prompt))
        answers = [p["response_1"], p["response_2"]]
        counts = [len(s.split()) for s in answers]
        report["zero_word_answers"] += sum(n == 0 for n in counts)
        report["answers_at_most_three_words"] += sum(n <= 3 for n in counts)
        report["whole_json_object_answers"] += sum(json_object(x) is not None for x in answers)
        if counts[0] != counts[1]:
            report["unequal_word_length_pairs"] += 1
            report["human_prefers_longer"] += (counts[1] > counts[0]) == (p["preference_strength"] > 0)
    return report


def hardware(design):
    logs = [json.loads(s) for s in (RUN/"train/steps.jsonl").read_text().splitlines()]
    fit = json.loads((RUN/"train/training.json").read_text())
    assert len(logs) == fit["optimizer_updates"]
    summary = {}
    estimate = 0.
    for index, limit in enumerate(CUTS):
        group = [r for r in logs if r["bucket"] == index]
        times = [r["forward_backward_s"]+r["optimizer_s"] for r in group]
        tokens = sum(r["actual_tokens"] for r in group)
        pairs = sum(len(r["pair_ids"]) for r in group)
        summary[str(limit)] = {"pairs":pairs, "steps":len(group), "total_step_s":sum(times),
                               "step_s_min":min(times), "step_s_max":max(times),
                               "step_s_median":statistics.median(times),
                               "optimizer_s_median":statistics.median(r["optimizer_s"] for r in group),
                               "mlx_peak_bytes":max(r["mlx_peak_bytes"] for r in group),
                               "actual_tokens_per_second":tokens/sum(times), "pairs_per_second":pairs/sum(times),
                               "token_padding_fraction":1.-tokens/sum(r["padded_tokens"] for r in group)}
        estimate += statistics.median(times)*design["available_train_by_bucket"][index]/4.
    return {"by_length_max":summary, "in_cap_extrapolated_optimizer_s_one_pass":estimate,
            "excluded_above_cap":design["available_train_by_bucket"][-1],
            "train_loss_median_first_8":statistics.median(r["loss"] for r in logs[:8]),
            "train_loss_median_last_8":statistics.median(r["loss"] for r in logs[-8:]),
            "first_step":logs[0], "second_step":logs[1], "last_step":logs[-1],
            "clip_step_count":sum(r["clip_scale"]<1 for r in logs)}


def main():
    design = json.loads((RUN/"design.json").read_text())
    pilot = {r["id"] for r in design["train"]}
    full = [p for p in pair_rows() if p["role"] == "rm_train" and p["preference_strength"]]
    payload={"supervision_proxy_counts":{"pilot":coverage([p for p in full if p["id"] in pilot]),
                                         "full":coverage(full)},
             "hardware":hardware(design)}
    save(RUN/"diagnostics.json",payload)
    print(json.dumps(payload,indent=2))


if __name__ == "__main__":
    main()
