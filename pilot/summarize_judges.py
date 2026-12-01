"""Summarize both answer orders by original prompt. Usage: python summarize_judges.py judgments.csv"""
import csv
import json
import statistics
import sys
from collections import defaultdict


def summarize(rows):
    by_pair = defaultdict(dict)
    for r in rows:
        orders = by_pair[r["pair_id"]]
        if r["order"] in orders:
            raise ValueError("duplicate order for pair")
        orders[r["order"]] = r
    if len(by_pair) != 24 or any(set(o) != {"12", "21"} for o in by_pair.values()):
        raise ValueError("evaluation incomplete")
    valid = [r for r in rows if r["chosen_response"] in {"1", "2"} and not r["error"]]
    valid_pairs = [list(o.values()) for o in by_pair.values()
                   if all(r in valid for r in o.values())]
    correct = sum(r["chosen_response"] == r["gold_response"] for r in valid)
    return {"n_pairs": len(by_pair), "valid_calls": len(valid), "invalid_calls": len(rows)-len(valid),
            "correct_calls": correct, "accuracy_all_calls": correct / len(rows),
            "valid_pairs_both_orders": len(valid_pairs),
            "same_choice_both_orders": sum(a["chosen_response"] == b["chosen_response"] for a, b in valid_pairs),
            "correct_both_orders": sum(a["chosen_response"] == b["chosen_response"] == a["gold_response"]
                                       for a, b in valid_pairs),
            "chose_displayed_A": sum(r["chosen_response"] == r["order"][0] for r in valid),
            "median_call_s": statistics.median(float(r["wall_s"]) for r in rows),
            "total_call_s": round(sum(float(r["wall_s"]) for r in rows), 2)}


if __name__ == "__main__":
    by_model = defaultdict(list)
    with open(sys.argv[1], newline="") as f:
        for row in csv.DictReader(f):
            by_model[row["model"]].append(row)
    print(json.dumps({name: summarize(rows) for name, rows in by_model.items()}, indent=2))
