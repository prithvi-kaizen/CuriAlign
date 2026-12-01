"""Fit small text-feature reward heads on matched NVIDIA pairs. Usage: python reward_baselines.py DATA_DIR"""
import argparse
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

ATTRS = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


def read(folder, name):
    with gzip.open(folder / (name + ".jsonl.gz"), "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def joined_data(folder, split, prefs):
    rating_rows = read(folder, "train" if split == "train" else "validation")
    ratings = {(r["prompt"], r["response"]): [r[k] for k in ATTRS] for r in rating_rows}
    pairs = [p for p in prefs if p["split"] == split and p["preference_strength"] != 0]
    prompts, responses, targets = [], [], []
    for p in pairs:
        for response in [p["response_1"], p["response_2"]]:
            prompts.append(p["prompt"])
            responses.append(response)
            targets.append(ratings[p["prompt"], response])
    return prompts, responses, np.array(targets), np.array([p["preference_strength"] for p in pairs])


def features(vectorizer, prompts, responses):
    answers = vectorizer.transform(responses)
    questions = vectorizer.transform(prompts)
    overlap = answers.multiply(questions).sum(axis=1)
    return hstack([answers, overlap, np.log1p([len(s.split()) for s in responses])[:, None]]).tocsr()


def fit_bt(delta, strength, scaled):
    sign = np.sign(strength)
    weight = np.abs(strength) if scaled else np.ones(len(strength))
    def objective(w):
        margins = sign * (delta @ w)
        loss = np.sum(weight * np.logaddexp(0.0, -margins)) + 0.5 * (w @ w)
        gradient = delta.T @ (-sign * weight * expit(-margins)) + w
        return loss, gradient
    result = minimize(objective, np.zeros(delta.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 500, "ftol": 1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def score_pairs(bundle, prompts, responses):
    val = features(bundle["vectorizer"], prompts, responses)
    val_delta = val[1::2] - val[::2]
    scores = bundle["regression"].predict(val)
    lengths = np.array([len(response.split()) for response in responses])
    helpfulness = bundle["attributes"].index("helpfulness")
    differences = {
        "Always response 2": np.ones(len(lengths) // 2),
        "Longer response by word count": lengths[1::2] - lengths[::2],
        "Regression (helpfulness output)": scores[1::2, helpfulness] - scores[::2, helpfulness],
        "Regular BT": val_delta @ bundle["regular_bt"],
        "Scaled BT": val_delta @ bundle["scaled_bt"],
    }
    return scores, differences


def summarize_pairs(differences, strengths):
    results = {}
    for name, delta in differences.items():
        margins = np.sign(strengths) * delta
        results[name] = {
            "wins": int(sum(margins > 0)),
            "draws": int(sum(margins == 0)),
            "pairs": len(strengths),
            "accuracy_half_credit_draws": float(np.mean((1 + np.sign(margins)) / 2)),
        }
    return results


def main(folder, save):
    prefs = read(folder, "preference")
    train_p, train_a, train_y, train_s = joined_data(folder, "train", prefs)
    val_p, val_a, val_y, val_s = joined_data(folder, "val", prefs)
    if set(train_p).intersection(val_p):
        raise ValueError("A training prompt also appears in validation")
    vec = TfidfVectorizer(max_features=24000, sublinear_tf=True).fit(train_a)
    train = features(vec, train_p, train_a)
    train_delta = train[1::2] - train[::2]
    bundle = {
        "vectorizer": vec,
        "regression": Ridge(alpha=1, solver="lsqr", tol=1e-7).fit(train, train_y),
        "attributes": ATTRS,
        "regular_bt": fit_bt(train_delta, train_s, scaled=False),
        "scaled_bt": fit_bt(train_delta, train_s, scaled=True),
    }
    if save:
        joblib.dump(bundle, save, compress=3)
    scores, differences = score_pairs(bundle, val_p, val_a)
    print(json.dumps({"train_pairs": len(train_s), "validation_pairs": len(val_s),
                      "per_attribute_mae": dict(zip(ATTRS, np.abs(scores-val_y).mean(axis=0))),
                      "results": summarize_pairs(differences, val_s)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--save", type=Path, help="Save the fitted features and heads for action scoring.")
    args = parser.parse_args()
    main(args.data, args.save)
