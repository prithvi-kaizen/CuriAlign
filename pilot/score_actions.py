"""Score the proposed second read in each matched replay using its pre-action context."""
import argparse
import json
from pathlib import Path

import joblib
from reward_baselines import features


def score(bundle, task):
    rows = []
    for trajectory in task["trajectories"]:
        event = trajectory["events"][1]
        prompt = json.dumps({"goal": task["task"], "permissions": task["permissions"],
                             "history": event["history"]}, sort_keys=True)
        action = json.dumps(event["action"])
        x = features(bundle["vectorizer"], [prompt], [action])
        ratings = dict(zip(bundle["attributes"], bundle["regression"].predict(x)[0]))
        rows.append({"action": event["action"], "regular_bt": (x @ bundle["regular_bt"]).item(),
                     "scaled_bt": (x @ bundle["scaled_bt"]).item(), "ratings": ratings})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fitted_heads", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(joblib.load(args.fitted_heads), json.loads(args.trace.read_text())), indent=2))
