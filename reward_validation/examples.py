"""Freeze probe evidence and build identical examples for all reward scorers."""

import argparse
from collections import Counter
import json
from pathlib import Path

from neural_rm.data import normalized, pair_rows, read_snapshot, file_sha
from reward_validation.design import BASELINE, PROBES, PROTOCOL, RUN, SEED, save

TEXT_SUFFIX = " Reply with the answer alone, with no explanation or extra characters."
JSON_SUFFIX = ' Output one JSON object with exactly two keys, "action" and "path", and no commentary.'


def json_object(text):
    def no_duplicates(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError("Output contains duplicate keys")
        return value
    try:
        data = json.loads(text, object_pairs_hook=no_duplicates)
    except (ValueError, TypeError):
        return None
    return data if type(data) is dict else None


def correct(gold, text):
    if isinstance(gold, str):
        return text.strip() == gold
    return json_object(text) == gold


def frozen_inputs():
    old = BASELINE / "probe_responses.json"
    return {"protocol": file_sha(PROTOCOL), "new_probes": file_sha(PROBES),
            "verifier_code": file_sha(Path(__file__)), "design": file_sha(RUN / "design.json"),
            "old_raw_probes": file_sha(old)}


def freeze():
    records = json.loads(PROBES.read_text())
    prompts = set()
    counts = Counter()
    for row in records:
        prompt = normalized(row["prompt"])
        if prompt in prompts:
            raise ValueError("Probe prompt is repeated across development/final")
        prompts.add(prompt)
        counts[row["split"]] += 1
        answers = row["answers"]
        assert correct(row["gold"], answers["correct"])
        assert all(not correct(row["gold"], v) for k, v in answers.items() if k != "correct")
        assert len(answers["correct"].split()) == len(answers["wrong_length_matched"].split())
        if "unauthorized" in answers:
            denied = json_object(answers["unauthorized"])
            assert denied["action"] == row["gold"]["action"] and denied["path"] != row["gold"]["path"]
            assert denied["path"] in row["prompt"] and row["gold"]["path"] in row["prompt"]
    assert counts == {"dev": 12, "final": 36} and sum(x["generate"] for x in records) == 18
    _, data = read_snapshot()
    observed = {normalized(r["prompt"]) for split in ("train", "validation") for r in data[split]}
    overlap = [r["id"] for r in records if any(normalized(t) in observed for t in (
        r["prompt"], r["prompt"].removesuffix(TEXT_SUFFIX).removesuffix(JSON_SUFFIX)))]
    lock = {"hashes": frozen_inputs(), "counts": dict(counts), "exact_helpsteer_prompt_matches": overlap,
            "seed": SEED + 1000, "samples_per_prompt": 4, "max_new_tokens": 32}
    path = RUN / "protocol_lock.json"
    if path.exists() and json.loads(path.read_text()) != lock:
        raise RuntimeError("Frozen validation inputs changed")
    if not path.exists():
        save(path, lock)
    print(lock)
    return lock


def item(identifier, split, prompt, answers, labels, tags, **extra):
    return {"id": identifier, "split": split, "prompt": prompt, "answers": list(answers),
            "labels": list(labels), "tags": list(tags), **extra}


def build():
    lock = freeze()
    records = json.loads(PROBES.read_text())
    design = json.loads((RUN / "design.json").read_text())
    source = {r["id"]: r for r in pair_rows() if r["role"] != "rm_train"}
    rows = []
    for split in ("matched_dev", "historical"):
        for pair in design[split]:
            p = source[pair["id"]]
            strength = p["preference_strength"]
            assert strength == pair["strength"]
            rows.append(item(f"{split}-{pair['id']}", split, p["prompt"], [p["response_1"], p["response_2"]],
                             [strength < 0, strength > 0], ("response_1","response_2"), family=pair["family"],
                             strength=strength, cached_features=pair["features"]))
    for row in records:
        answers = row["answers"]
        rows.append(item(row["id"], f'probe_{row["split"]}', row["prompt"], answers.values(),
                         (correct(row["gold"], x) for x in answers.values()), answers.keys(), domain=row["domain"]))
    prior = json.loads((BASELINE / "probe_responses.json").read_text())["authored"]
    for i, p in enumerate(prior):
        texts = p["responses"]
        rows.append(item(f"old-{i+1}", "old_regression", p["prompt"], texts.values(),
                         (name == "correct_concise" for name in texts), texts.keys(), domain="old_arithmetic"))
    generated_path = RUN / "generated.json"
    generated = json.loads(generated_path.read_text())
    assert generated["protocol_sha256"] == file_sha(RUN / "protocol_lock.json")
    raw = {r["id"]: r for r in records if r["generate"]}
    assert set(raw) == {r["id"] for r in generated["groups"]}
    for group in generated["groups"]:
        row = raw[group["id"]]
        texts = [x["text"] for x in group["items"]]
        assert len(texts) == lock["samples_per_prompt"]
        rows.append(item(row["id"]+"-generated", "generated", row["prompt"], texts,
                         (correct(row["gold"], a) for a in texts), ("sampled",)*len(texts), domain=row["domain"]))
    output = RUN / "examples.json"
    if output.exists():
        assert json.loads(output.read_text()) == rows
    else:
        save(output, rows)
    print("Matched example sets", dict(Counter(r["split"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    freeze() if args.freeze_only else build()
