"""Audit split isolation and repeated answer text without using it to fit the model."""

from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations
import json

from neural_rm.data import ASSIGNMENTS, MANIFEST, normalized, prompt_key, read_snapshot
from neural_rm.train import RUN


def main():
    _, records = read_snapshot()
    with gzip.open(ASSIGNMENTS, "rt", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    keyed = {(row["official_split"], row["normalized_prompt_sha256"]): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("Nonunique prompt assignment")
    families = defaultdict(set)
    for row in rows:
        if row["role"] != "excluded_overlap":
            families[row["family_sha256"]].add(row["role"])
    if any(len(roles) != 1 for roles in families.values()):
        raise ValueError("A retained prompt family appears in multiple roles")
    by_role = defaultdict(set)
    serialized_turns = defaultdict(set)
    for split in ("train", "validation"):
        for row in records[split]:
            prompt_hash = prompt_key(row["prompt"])
            role = keyed[(split, prompt_hash)]["role"]
            if role != "excluded_overlap":
                by_role[role].add(normalized(row["response"]))
                if "<extra_id_1>assistant" in row["prompt"].casefold():
                    serialized_turns[role].add(prompt_hash)
    overlap = {}
    for left, right in combinations(sorted(by_role), 2):
        repeats = by_role[left] & by_role[right]
        overlap[f"{left}|{right}"] = {
            "exact_normalized_answer_strings": len(repeats),
            "answer_strings_at_least_20_words": sum(len(x.split()) >= 20 for x in repeats),
        }
    manifest = json.loads(MANIFEST.read_text())
    all_counts = Counter(row["role"] for row in rows)
    if dict(all_counts) != {name: r["normalized_prompts"] for name, r in manifest["roles"].items()}:
        raise ValueError("Membership counts differ from split manifest")
    result = {
        "retained_family_role_overlap": 0,
        "unique_answer_strings_per_role": {role: len(rows) for role, rows in sorted(by_role.items())},
        "cross_role_answer_strings": overlap,
        "prompts_with_literal_assistant_turn_marker": {role: len(serialized_turns[role]) for role in sorted(by_role)},
        "answer_normalization": "NFKC, casefold, collapse whitespace; different prompts can have identical answers.",
    }
    (RUN / "contamination.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
