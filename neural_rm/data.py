"""Deterministic, leakage-aware splits of the pinned HelpSteer2 snapshot."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/helpsteer2"
MANIFEST = Path(__file__).with_name("partition_manifest.json")
ASSIGNMENTS = Path(__file__).with_name("prompt_assignments.csv.gz")
ROLES = {"rm_train": 65, "rm_dev": 10, "grpo_reserved": 20, "policy_dev": 5}
REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
SEED = "curialign-neural-bt-v1:42"
THRESHOLD = 0.85


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(prompt):
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def prompt_key(prompt):
    return sha(normalized(prompt).encode())


def read_snapshot():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("Unexpected HelpSteer2 revision")
    records = {}
    for name, meta in manifest["files"].items():
        path = SOURCE / name
        if file_sha(path) != meta["sha256"]:
            raise ValueError(f"Unexpected digest for {name}")
        with gzip.open(path, "rt", encoding="utf-8") as source:
            records[name.split(".")[0]] = [json.loads(line) for line in source]
    return manifest, records


def clustered_prompts(prompts):
    """Group normalized matches, numeric/URL template matches, and 5-shingle near duplicates."""
    parent = {p: p for p in prompts}

    def root(prompt):
        while parent[prompt] != prompt:
            parent[prompt] = parent[parent[prompt]]
            prompt = parent[prompt]
        return prompt

    def union(a, b):
        a, b = sorted((root(a), root(b)))
        if a == b:
            return False
        parent[b] = a
        return True

    templates = {}
    template_hits = near_hits = 0
    shingles = {}
    for p in sorted(prompts):
        tokens = p.split()
        if len(tokens) >= 12:
            template, count = re.subn(r"https?://\S+|(?<!\w)\d+(?:[.,:/-]\d+)*(?!\w)", "<slot>", p)
            if count >= 2:
                if template in templates:
                    template_hits += union(p, templates[template])
                else:
                    templates[template] = p
            shingles[p] = {tuple(tokens[i:i + 5]) for i in range(len(tokens) - 4)}

    frequency = Counter(s for values in shingles.values() for s in values)
    index = defaultdict(list)
    for p in sorted(shingles, key=lambda key: (len(shingles[key]), key)):
        current = shingles[p]
        size = len(current)
        # Prefix filtering under one global shingle order is complete for this
        # Jaccard threshold. Exact overlap is checked for every candidate.
        prefix = sorted(current, key=lambda key: (frequency[key], key))[:size - math.ceil(THRESHOLD * size) + 1]
        candidates = {q for s in prefix for q in index[s] if len(shingles[q]) >= THRESHOLD * size}
        for q in sorted(candidates):
            overlap = len(current & shingles[q])
            if overlap >= THRESHOLD * (size + len(shingles[q]) - overlap):
                near_hits += union(p, q)
        for s in prefix:
            index[s].append(p)
    return {p: root(p) for p in sorted(parent)}, {"template_merges": template_hits, "near_duplicate_merges": near_hits}


def apportion(size):
    counts = {role: size * pct // 100 for role, pct in ROLES.items()}
    order = sorted(ROLES, key=lambda role: -(size * ROLES[role] % 100))
    for role in order[:size - sum(counts.values())]:
        counts[role] += 1
    return counts


def assign_families(strata):
    """Use exact global quotas and minimize rounding errors within strata."""
    targets = apportion(sum(map(len, strata.values())))
    counts = {key: apportion(len(rows)) for key, rows in strata.items()}
    actual = Counter()
    for values in counts.values():
        actual.update(values)
    for needy in ROLES:
        while actual[needy] < targets[needy]:
            choices = []
            for key, values in counts.items():
                size = len(strata[key])
                for donor in ROLES:
                    if actual[donor] <= targets[donor] or not values[donor]:
                        continue
                    loss = 2 * (
                        values[needy] - size * ROLES[needy] / 100
                        - values[donor] + size * ROLES[donor] / 100 + 1
                    )
                    choices.append((loss, key, donor))
            _, key, donor = min(choices)
            counts[key][donor] -= 1
            counts[key][needy] += 1
            actual[donor] -= 1
            actual[needy] += 1
    assert dict(actual) == targets
    assignment = {}
    for key, prompts in strata.items():
        order = iter(sorted(prompts, key=lambda p: sha((SEED + p).encode())))
        for role in ROLES:
            for _ in range(counts[key][role]):
                assignment[next(order)] = role
    return assignment


def pair_signature(row):
    a, b = row["response_1"], row["response_2"]
    strength = row["preference_strength"]
    if b < a:
        a, b, strength = b, a, -strength
    return (normalized(row["prompt"]), a, b), strength


def duplicate_audit(rows):
    signatures = defaultdict(list)
    for index, row in enumerate(rows):
        key, strength = pair_signature(row)
        signatures[(row["split"], key)].append((index, strength))
    extras = {}
    for items in signatures.values():
        if len(items) < 2:
            continue
        labels = {0 if s == 0 else 1 if s > 0 else -1 for _, s in items}
        if len(labels) > 1:
            extras.update((index, "conflicting_pair") for index, _ in items)
        else:
            extras.update((index, "duplicate_pair") for index, _ in items[1:])
    for index, row in enumerate(rows):
        if row["response_1"] == row["response_2"] and row["preference_strength"]:
            extras[index] = "identical_non_tie_response"
    return extras


def prepare():
    source, records = read_snapshot()
    original = defaultdict(set)
    for role, rows in (("train", records["train"]), ("validation", records["validation"])):
        for row in rows:
            original[normalized(row["prompt"])].add(role)
    for row in records["preference"]:
        official = "train" if row["split"] == "train" else "validation"
        if official not in original[normalized(row["prompt"])]:
            raise ValueError("Preference prompt missing from its rating split")
    families, clustering = clustered_prompts(original)
    train = {p for p, roles in original.items() if "train" in roles}
    official = {p for p, roles in original.items() if "validation" in roles}
    blocked = {families[p] for p in official}
    rating_lookup = {
        split: {(r["prompt"], r["response"]) for r in records[split]}
        for split in ("train", "validation")
    }
    strength = defaultdict(list)
    for row in records["preference"]:
        split = "train" if row["split"] == "train" else "validation"
        if any((row["prompt"], row[f"response_{i}"]) not in rating_lookup[split] for i in (1, 2)):
            raise ValueError("Exact within-split rating join failed")
        if split == "train":
            strength[families[normalized(row["prompt"])]].append(abs(row["preference_strength"]))
    members = defaultdict(list)
    for prompt in sorted(train):
        family = families[prompt]
        if family not in blocked:
            members[family].append(prompt)
    strata = defaultdict(list)
    for family, prompts in members.items():
        size = max(len(p.split()) for p in prompts)
        strata[(max(strength.get(family, [-1])), 0 if size <= 32 else 1 if size <= 128 else 2)].append(family)
    assignment = assign_families(strata)
    assigned = {}
    for split, prompts in (("train", train), ("validation", official)):
        for p in sorted(prompts):
            family = families[p]
            role = "official_validation" if split == "validation" else assignment.get(family, "excluded_overlap")
            assigned[(split, sha(p.encode()))] = (sha(family.encode()), role)
    duplicates = duplicate_audit(records["preference"])
    totals = {}
    for split in ("train", "validation"):
        rows = records[split]
        for row in rows:
            family, role = assigned[(split, prompt_key(row["prompt"]))]
            summary = totals.setdefault(role, {"rating_rows": 0, "normalized_prompts": set(), "families": set(),
                                               "preference_strength": Counter(), "eligible_strength": Counter()})
            summary["rating_rows"] += 1
            summary["normalized_prompts"].add(prompt_key(row["prompt"]))
            summary["families"].add(family)
    for i, row in enumerate(records["preference"]):
        split = "train" if row["split"] == "train" else "validation"
        _, role = assigned[(split, prompt_key(row["prompt"]))]
        label = str(row["preference_strength"])
        totals[role]["preference_strength"][label] += 1
        if i not in duplicates:
            totals[role]["eligible_strength"][label] += 1
    for summary in totals.values():
        for key in ("normalized_prompts", "families"):
            summary[key] = len(summary[key])
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("official_split", "normalized_prompt_sha256", "family_sha256", "role"))
    for key, value in sorted(assigned.items()):
        writer.writerow((*key, *value))
    content = gzip.compress(buffer.getvalue().encode(), mtime=0)
    manifest = {
        "dataset_revision": REVISION, "dataset_files": source["files"], "seed": SEED,
        "unicode_database": unicodedata.unidata_version,
        "assignment_sha256": sha(content), "target_families_percent": ROLES,
        "normalization": "Unicode NFKC, casefold, whitespace collapse. Raw text preserved for scoring.",
        "near_duplicate": "Connected components across both official splits. Token 5-shingle set Jaccard >=0.85 on >=12-word prompts, plus exact full template after >=2 numeric/URL substitutions.",
        "strata": "Maximum absolute human strength (-1 if no preference) and maximum raw normalized words (<=32, <=128, >128).",
        "exact_normalized_train_validation_overlap": len(train & official),
        "all_train_prompts_excluded_by_validation_family": sum(families[p] in blocked for p in train),
        "rating_duplicate_rows_by_exact_prompt_response": {
            split: len(records[split]) - len(rating_lookup[split]) for split in rating_lookup
        },
        "pair_duplicate_filter": dict(Counter(duplicates.values())),
        "excluded_pair_ordinals": duplicates, "clustering": clustering, "roles": totals,
    }
    return manifest, content


def pair_rows():
    """Read row membership, then expose only the reward-model roles."""
    original, data = read_snapshot()
    manifest = json.loads(MANIFEST.read_text())
    if original["files"] != manifest["dataset_files"] or file_sha(ASSIGNMENTS) != manifest["assignment_sha256"]:
        raise ValueError("Split manifest or membership digest mismatch")
    with gzip.open(ASSIGNMENTS, "rt", encoding="utf-8") as source:
        assigned = {(row["official_split"], row["normalized_prompt_sha256"]): row for row in csv.DictReader(source)}
    skip = {int(index) for index in manifest["excluded_pair_ordinals"]}
    permitted = {"rm_train", "rm_dev", "official_validation"}
    for index, row in enumerate(data["preference"]):
        split = "train" if row["split"] == "train" else "validation"
        member = assigned[(split, prompt_key(row["prompt"]))]
        if index not in skip and member["role"] in permitted:
            yield {"id": index, "role": member["role"], "family": member["family_sha256"],
                   **{key: row[key] for key in ("prompt", "response_1", "response_2", "preference_strength")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute without overwriting the frozen manifest")
    args = parser.parse_args()
    manifest, content = prepare()
    encoded = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.check:
        assert MANIFEST.read_text() == encoded and ASSIGNMENTS.read_bytes() == content
    else:
        if MANIFEST.exists() or ASSIGNMENTS.exists():
            raise FileExistsError("The partition is frozen. Use --check to reproduce it.")
        MANIFEST.write_text(encoded)
        ASSIGNMENTS.write_bytes(content)
    for role, values in sorted(manifest["roles"].items()):
        print(role, values, flush=True)
