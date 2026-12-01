"""Report completed, valid, and remaining HelpSteer2 requests without loading a model."""
import argparse
from contextlib import closing
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from full_helpsteer import ATTRIBUTES, OUTPUT, load_data


def mean(values):
    return sum(values) / len(values) if values else None


def summarize(folder):
    revision, examples = load_data()
    manifest = json.loads((folder / "helpsteer_manifest.json").read_text())
    database = folder / "helpsteer.sqlite3"
    output = {"revision": revision, "checkpoints": len(manifest["models"]), "requests_expected": 0,
              "requests_recorded": 0, "valid_outputs": 0, "model_seconds": 0, "models": {}}
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
        for model in manifest["models"]:
            scores = defaultdict(dict)
            for split, track, order, ordinal, value, error, seconds in db.execute(
                "SELECT split,track,display_order,ordinal,value,error,seconds FROM scores WHERE model=?",
                (model["digest"],),
            ):
                scores[split, track, order][ordinal] = (value, error, seconds)
            summarize_model(model, examples, scores, output)
    output["requests_remaining"] = output["requests_expected"] - output["requests_recorded"]
    output["model_seconds"] = round(output["model_seconds"], 2)
    return output


def summarize_model(model, examples, scores, output):
    model_stats = {"aliases": model["aliases"], "splits": {}}
    output["models"][model["model"]] = model_stats
    for key, records in examples.items():
        split, track, order = key
        logged = scores.get(key, {})
        valid = {i: json.loads(v) for i, (v, error, _) in logged.items() if error is None}
        expected = dict(records)
        if not logged.keys() <= expected.keys():
            raise ValueError("Unexpected dataset ordinal")
        stats = {"expected": len(records), "recorded": len(logged), "valid": len(valid),
                 "errors": len(logged) - len(valid),
                 "model_seconds": round(sum(v[2] for v in logged.values()), 2)}
        output["requests_expected"] += stats["expected"]
        output["requests_recorded"] += stats["recorded"]
        output["valid_outputs"] += stats["valid"]
        output["model_seconds"] += stats["model_seconds"]
        if track == "rating":
            stats["mae"] = {a: mean([abs(v[a] - expected[i][a]) for i, v in valid.items()]) for a in ATTRIBUTES}
        else:
            non_ties = [i for i in valid if expected[i]["preference_strength"]]
            ties = [i for i in valid if not expected[i]["preference_strength"]]
            stats["accuracy_non_tied"] = mean([
                valid[i]["winner"] == ("2" if expected[i]["preference_strength"] > 0 else "1") for i in non_ties
            ])
            stats["accuracy_tied"] = mean([valid[i]["winner"] == "tie" for i in ties])
            counterpart = scores.get((split, track, "12"), {})
            if order == "21":
                both = [i for i in valid if counterpart.get(i, (None,))[0] is not None]
                stats["order_consistency_pairs"] = len(both)
                stats["order_consistency"] = mean([valid[i] == json.loads(counterpart[i][0]) for i in both])
        model_stats["splits"].setdefault(split, {})[f"{track}/{order}"] = stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    status = summarize(args.output.resolve())
    if args.compact:
        status.pop("models")
    print(json.dumps(status, indent=2))
