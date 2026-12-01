"""Verify the frozen Phase 1 inputs and regenerate results from the saved heads and judgments."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

import judge
from reward_baselines import joined_data, read, score_pairs, summarize_pairs
from summarize_judges import summarize

ROOT = Path(__file__).resolve().parent.parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hash(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"SHA-256 mismatch for {path}")


def check_data(folder, manifest):
    dataset = read_json(folder / "manifest.json")
    require(dataset["revision"] == manifest["dataset_revision"], "Dataset revision differs")
    for name, entry in dataset["files"].items():
        check_hash(folder / name, entry["sha256"])
    splits = {name: read(folder, name) for name in ("train", "validation")}
    require({name: len(rows) for name, rows in splits.items()} == manifest["rating_rows"],
            "Unexpected rating row counts")
    train_prompts = {r["prompt"] for r in splits["train"]}
    require(train_prompts.isdisjoint(r["prompt"] for r in splits["validation"]),
            "A rating prompt crosses splits")
    prefs = read(folder, "preference")
    for split, expected in manifest["preference_pairs"].items():
        strengths = Counter(r["preference_strength"] for r in prefs if r["split"] == split)
        require(strengths.keys() <= set(range(-3, 4)), f"Invalid strength in {split}")
        require({"total": strengths.total(), "ties": strengths[0]} == expected,
                f"Unexpected preference counts in {split}")
    return prefs


def check_judgments(path, expected_models, gold):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    grouped = defaultdict(list)
    for row in rows:
        name = row["model"]
        require(row["digest"] == expected_models.get(name), f"Unexpected model digest for {name}")
        require(row["gold_response"] == gold.get(row["pair_id"]), "Wrong sample pair or gold label")
        grouped[name].append(row)
    require(grouped.keys() == expected_models.keys(), "Missing judgment model")
    results = {name: summarize(records) for name, records in grouped.items()}
    require(results == read_json(path.with_name("judge_results.json")), "Judge summary differs")
    return results


def main(check_ollama):
    pilot = ROOT / "pilot"
    data = ROOT / "data" / "helpsteer2"
    manifest = read_json(pilot / "phase1_manifest.json")
    for path, expected in manifest["artifact_sha256"].items():
        check_hash(ROOT / path, expected)
    require(manifest["judging"] == {
        "sampling_seed": judge.SAMPLE_SEED, "pairs": judge.SAMPLE_SIZE,
        "orders": list(judge.ORDERS), "options": judge.OPTIONS,
        "rubric": judge.RUBRIC, "schema": judge.SCHEMA,
    }, "Judging protocol differs")
    prefs = check_data(data, manifest)
    _, _, _, train_strength = joined_data(data, "train", prefs)
    prompts, responses, ratings, strengths = joined_data(data, "val", prefs)
    sample = judge.load_sample(data / "preference.jsonl.gz")
    gold = {judge.prompt_id(r["prompt"]): "2" if r["preference_strength"] > 0 else "1" for r in sample}
    require(len(gold) == judge.SAMPLE_SIZE, "The sampled prompts must be unique")
    judged = check_judgments(pilot / "judgments.csv", manifest["ollama_models"], gold)

    bundle = joblib.load(pilot / "reward_heads.joblib")
    scores, differences = score_pairs(bundle, prompts, responses)
    full = summarize_pairs(differences, strengths)
    saved = read_json(pilot / "reward_results.json")
    require((len(train_strength), len(strengths)) == (saved["train_pairs"], saved["validation_pairs"]),
            "Unexpected matched split sizes")
    require(full == saved["results"], "Frozen reward-head results differ")
    mae = np.abs(scores - ratings).mean(axis=0)
    expected_mae = [saved["per_attribute_mae"][name] for name in bundle["attributes"]]
    require(np.allclose(mae, expected_mae, rtol=0, atol=1e-10), "Regression MAE differs")
    subset = np.array([judge.prompt_id(p) in gold for p in prompts[::2]])
    require(subset.sum() == len(gold), "Saved judge pairs do not match the reward validation set")
    matched = summarize_pairs({name: values[subset] for name, values in differences.items()}, strengths[subset])
    output = {"full_validation": full, "same_24_pairs_as_ollama": matched, "ollama_judges": judged}
    if check_ollama:
        installed = {m["name"]: m["digest"] for m in judge.api("tags")["models"]}
        for name, expected in manifest["ollama_models"].items():
            require(installed.get(name) == expected, f"Installed digest differs for {name}")
        output["ollama_server_version_at_verification"] = judge.api("version")["version"]
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-ollama", action="store_true", help="Also verify the local Ollama model digests.")
    main(parser.parse_args().check_ollama)
