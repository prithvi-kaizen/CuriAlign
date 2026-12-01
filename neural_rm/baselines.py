"""Fit matched lexical and length controls, retaining legacy scores for history."""

import json
import resource
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from joint_reward import forward as joint_forward
from neural_rm.bt import fit_positive_scale
from neural_rm.data import ROOT, pair_rows
from neural_rm.train import RUN, read_index, subset
from pilot.reward_baselines import features, fit_bt, score_pairs


def flatten(rows, lookup):
    prompts, answers = [], []
    for row in rows:
        source = lookup[row["id"]]
        prompts.extend([source["prompt"], source["prompt"]])
        answers.extend([source["response_1"], source["response_2"]])
    return prompts, answers


def main():
    start = time.perf_counter()
    rows = read_index(RUN)
    lookup = {p["id"]: p for p in pair_rows()}
    train, dev = subset(rows, "rm_train"), subset(rows, "rm_dev")
    prompts, answers = flatten(train, lookup)
    vectorizer = TfidfVectorizer(max_features=24000, sublinear_tf=True).fit(answers)
    design = features(vectorizer, prompts, answers)
    strengths = np.array([r["strength"] for r in train])
    weights = fit_bt(design[1::2] - design[::2], strengths, scaled=False)
    positive = (np.sum(strengths > 0) + 0.5) / (len(strengths) + 1.0)
    prior = float(np.log(positive / (1 - positive)))
    if prior <= 0:
        raise ValueError("Matched training positional prior does not favor position 2")
    def length_diffs(records):
        counts = np.log1p([r["word_counts"] for r in records])
        return counts[:, 1] - counts[:, 0]
    length_scale = fit_positive_scale(
        length_diffs(dev) * np.sign([p["strength"] for p in dev]), 1.0, 1e-6, 25.0
    )
    paths = {}
    for role in ("rm_dev", "official_validation"):
        evaluate = subset(rows, role, include_ties=True)
        p, a = flatten(evaluate, lookup)
        design = features(vectorizer, p, a)
        margins = {
            "lexical_bt": (design[1::2] - design[::2]) @ weights,
            "word_count": length_scale * length_diffs(evaluate),
            "position_2": np.full(len(evaluate), prior),
            "chance": np.zeros(len(evaluate)),
        }
        if role == "official_validation":
            original = joblib.load(ROOT / "pilot/reward_heads.joblib")
            _, legacy = score_pairs(original, p, a)
            for old, new in (
                ("Regular BT", "legacy_lexical_bt"),
                ("Scaled BT", "legacy_scaled_bt"),
                ("Regression (helpfulness output)", "legacy_helpfulness"),
            ):
                margins[new] = legacy[old]
            joint = joblib.load(ROOT / "data/full_experiment/joint_reward.joblib")
            projected = joint["scaler"].transform(joint["reducer"].transform(features(joint["vectorizer"], p, a)))
            score, _ = joint_forward(joint["weights"]["joint"], projected)
            margins["legacy_joint_bt"] = score[1::2, 0] - score[::2, 0]
        paths[role] = {name: array.tolist() for name, array in margins.items()}
        paths[role]["ids"] = [r["id"] for r in evaluate]
    joblib.dump({"vectorizer": vectorizer, "regular_bt": weights}, RUN / "matched_lexical_head.joblib", compress=3)
    result = {
        "train_pairs": len(train), "length_dev_pairs": len(dev), "length_scale": length_scale,
        "position_2_probability": float(positive), "legacy_trained_on_all_official_train": True,
        "seconds": time.perf_counter() - start,
        "macos_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "splits": paths,
    }
    (RUN / "baselines.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "splits"})


if __name__ == "__main__":
    main()
