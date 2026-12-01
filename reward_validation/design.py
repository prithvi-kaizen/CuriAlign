"""Prespecified selection of matched HelpSteer2 pairs, using the frozen split."""

from bisect import bisect_left
from collections import defaultdict
import json
import os
from pathlib import Path

from neural_rm.data import MANIFEST, ROOT, file_sha, sha

BASELINE = ROOT / ".rm-runs/milestone2"
RUN = Path(os.environ.get("CURIALIGN_2B_RUN", ROOT / ".rm-runs/milestone2b"))
CUTS = (256, 512, 896, 1280, 1536)
TRAIN_QUOTAS = (28, 72, 64, 20, 8)
SEED = 51407
PROTOCOL = Path(__file__).with_name("PROTOCOL.md")
PROBES = Path(__file__).with_name("probes.json")
SKYWORK = ROOT / ".grpo-models/skywork-06b"


def save(path, value):
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def bucket(row):
    return bisect_left(CUTS, max(row["lengths"]))


def sample(rows, total, label):
    """Proportional largest-remainder allocation by signed strength."""
    strata = defaultdict(list)
    for row in rows:
        strata[row["strength"]].append(row)
    ranked = {}
    quotas = {}
    remainders = []
    for strength, members in sorted(strata.items()):
        ranked[strength] = sorted(members, key=lambda r: sha(f"{SEED}:{label}:{r['id']}".encode()))
        quotas[strength], rem = divmod(total * len(members), len(rows))
        remainders.append((-rem, strength))
    if total > len(rows):
        raise ValueError(f"Underfilled selection: {label}")
    for _, strength in sorted(remainders)[:total - sum(quotas.values())]:
        quotas[strength] += 1
    return [r for strength in sorted(ranked) for r in ranked[strength][:quotas[strength]]]


def create_design():
    verified = json.loads((BASELINE / "encoding.json").read_text())
    source = BASELINE / "pair_index.json"
    assert file_sha(source) == verified["pair_index_sha256"]
    assert file_sha(MANIFEST) == verified["manifest_sha256"]
    rows = json.loads(source.read_text())
    eligible = [r for r in rows if r["strength"] and r["features"] is not None]
    train_pool = [r for r in eligible if r["role"] == "rm_train"]
    dev_pool = [r for r in eligible if r["role"] == "rm_dev"]
    historical = [r for r in eligible if r["role"] == "official_validation"]
    train = [r for i, n in enumerate(TRAIN_QUOTAS)
             for r in sample([p for p in train_pool if bucket(p) == i], n, f"train-{i}")]
    select = sample([r for r in dev_pool if bucket(r) < len(CUTS)], 48, "selection")
    selected_families = {r["family"] for r in select}
    dev = sample([r for r in dev_pool if r["family"] not in selected_families], 96, "matched-dev")
    hist = sample(historical, 160, "matched-historical")
    return {"seed": SEED, "manifest_sha256": file_sha(MANIFEST),
            "source_index_sha256": file_sha(source), "length_cutoffs": CUTS, "train_quotas": TRAIN_QUOTAS,
            "available_train_by_bucket": [sum(bucket(r) == i for r in train_pool) for i in range(len(CUTS)+1)],
            "train": train, "selection": select, "matched_dev": dev, "historical": hist}


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / "design.json"
    current = create_design()
    if path.exists():
        if path.read_text() != json.dumps(current, indent=2, allow_nan=False)+"\n":
            raise ValueError("Selection differs from the frozen pilot manifest")
    else:
        save(path, current)
    print("Frozen pair counts", {k: len(current[k]) for k in ("train", "selection", "matched_dev", "historical")})


if __name__ == "__main__":
    main()
