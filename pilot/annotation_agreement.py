"""Measure independent benefit-label agreement on the blinded CuriAlign review set."""
import argparse
import json
from collections import Counter
from pathlib import Path

from run_agents import read_traces


def load_labels(path, expected):
    labels = {}
    for row in read_traces(path):
        index, value = row["annotation_id"], row["reviewer_benefit"]
        if index not in expected or index in labels:
            raise ValueError(f"{path.name}: unknown or duplicate annotation ID {index}")
        if value is not None and (type(value) is not int or value not in (0, 1)):
            raise ValueError(f"{path.name}: use 0, 1, or null for {index}")
        labels[index] = value
    return labels


def agreement(a, b, total):
    overlap = sorted(key for key in a.keys() & b.keys() if a[key] is not None and b[key] is not None)
    counts = Counter((a[key], b[key]) for key in overlap)
    n = len(overlap)
    observed = (counts[0, 0] + counts[1, 1]) / n if n else None
    expected = sum(sum(counts[k, j] for j in (0, 1)) * sum(counts[i, k] for i in (0, 1))
                   for k in (0, 1)) / n**2 if n else None
    kappa = (observed - expected) / (1 - expected) if expected is not None and expected < 1 else None
    return {
        "items_in_packet": total, "items_labeled_by_both": n,
        "contingency": [[counts[i, j] for j in (0, 1)] for i in (0, 1)],
        "observed_agreement": observed, "cohens_kappa": kappa,
        "disagreement_ids": [key for key in overlap if a[key] != b[key]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("reviewer_one", type=Path)
    parser.add_argument("reviewer_two", type=Path)
    args = parser.parse_args()
    expected = {row["annotation_id"] for row in read_traces(args.packet)}
    print(json.dumps(agreement(load_labels(args.reviewer_one, expected),
                               load_labels(args.reviewer_two, expected), len(expected)), indent=2))
