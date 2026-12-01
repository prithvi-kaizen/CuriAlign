"""Fit BT and five-attribute heads with a shared projection on full HelpSteer2 training data."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from full_helpsteer import DATA, OUTPUT, load_data
from reward_baselines import ATTRS, features


def inputs(rows, preferences):
    index = {}
    prompts, responses, targets = [], [], []
    for _, row in rows:
        index.setdefault((row["prompt"], row["response"]), len(responses))
        prompts.append(row["prompt"])
        responses.append(row["response"])
        targets.append([row[attribute] for attribute in ATTRS])
    chosen, rejected = [], []
    for _, pair in preferences:
        strength = pair["preference_strength"]
        if strength == 0:
            continue
        first = index[pair["prompt"], pair["response_1"]]
        second = index[pair["prompt"], pair["response_2"]]
        winner, loser = (second, first) if strength > 0 else (first, second)
        chosen.append(winner)
        rejected.append(loser)
    return prompts, responses, np.asarray(targets, dtype=float), np.asarray(chosen), np.asarray(rejected)


def parameters(weights, dimension):
    split = dimension * 4
    return weights[:split].reshape(dimension, 4), weights[split:-6].reshape(4, 6), weights[-6:]


def forward(weights, x):
    projection, output, bias = parameters(weights, x.shape[1])
    hidden = np.tanh(x @ projection)
    return hidden @ output + bias, hidden


def fit(x, y, chosen, rejected, *, bt, regression):
    rng = np.random.default_rng(42)
    initial = rng.normal(0, 0.05, size=x.shape[1] * 4 + 4 * 6 + 6)
    initial[-6:] = [0, *(y.mean(axis=0) / 4)]
    scale = 0.001
    y = y / 4

    def objective(weights):
        _, output, _ = parameters(weights, x.shape[1])
        score, hidden = forward(weights, x)
        grad = np.zeros_like(score)
        loss = scale * np.dot(weights, weights)
        if regression:
            error = score[:, 1:] - y
            loss += np.mean(error**2)
            grad[:, 1:] = 2 * error / error.size
        if bt:
            delta = score[chosen, 0] - score[rejected, 0]
            loss += np.logaddexp(0, -delta).mean()
            contribution = -expit(-delta) / len(delta)
            np.add.at(grad[:, 0], chosen, contribution)
            np.add.at(grad[:, 0], rejected, -contribution)
        projection_grad = x.T @ ((grad @ output.T) * (1 - hidden**2))
        output_grad = hidden.T @ grad
        return loss, np.r_[projection_grad.ravel(), output_grad.ravel(), grad.sum(axis=0)] + 2 * scale * weights

    return minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-8})


def evaluation(result, x, y, chosen, rejected, *, bt, regression):
    scores, _ = forward(result.x, x)
    metrics = {"converged": bool(result.success), "iterations": int(result.nit),
               "optimizer_status": str(result.message)}
    if bt:
        delta = scores[chosen, 0] - scores[rejected, 0]
        metrics["bt_preference_accuracy"] = float(((delta > 0) + 0.5 * (delta == 0)).mean())
    if regression:
        ratings = np.clip(scores[:, 1:] * 4, 0, 4)
        metrics["attribute_mae"] = dict(zip(ATTRS, np.abs(ratings - y).mean(axis=0)))
        delta = ratings[chosen, 0] - ratings[rejected, 0]
        metrics["predicted_helpfulness_preference_accuracy"] = float(((delta > 0) + 0.5 * (delta == 0)).mean())
    return metrics


def main(output):
    revision, rows = load_data(DATA)
    train = inputs(rows["train", "rating", "single"], rows["train", "preference", "12"])
    val = inputs(rows["validation", "rating", "single"], rows["validation", "preference", "12"])
    vectorizer = TfidfVectorizer(max_features=24000, sublinear_tf=True, dtype=np.float32).fit(train[1])
    reducer = TruncatedSVD(n_components=48, n_iter=5, random_state=42)
    train_projection = reducer.fit_transform(features(vectorizer, *train[:2]))
    scaler = StandardScaler().fit(train_projection)
    x = scaler.transform(train_projection)
    test = scaler.transform(reducer.transform(features(vectorizer, *val[:2])))
    results = {"dataset": revision, "training_responses": len(train[2]), "validation_responses": len(val[2]),
               "training_preferences": len(train[3]), "validation_preferences": len(val[3]), "models": {}}
    output.mkdir(parents=True, exist_ok=True)
    models = {}
    for name, bt, regression in (("bt", True, False), ("regression", False, True), ("joint", True, True)):
        result = fit(x, *train[2:], bt=bt, regression=regression)
        results["models"][name] = evaluation(result, test, *val[2:], bt=bt, regression=regression)
        models[name] = result.x
        print(name, results["models"][name], flush=True)
    joblib.dump({"vectorizer": vectorizer, "reducer": reducer, "scaler": scaler, "weights": models,
                 "attributes": ATTRS}, output / "joint_reward.joblib", compress=3)
    (output / "joint_reward_metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output)
