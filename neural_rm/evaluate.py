"""Evaluate frozen scores on matched examples with paired family bootstrap intervals."""

import csv
import json

import numpy as np
from scipy.stats import spearmanr

from neural_rm.bt import fit_positive_scale, terms
from neural_rm.data import file_sha
from neural_rm.train import RUN, Head, load_cache, subset


def quantiles(x):
    return dict(zip(("p05", "p25", "median", "p75", "p95"),
                    map(float, np.quantile(x, [.05, .25, .5, .75, .95]))))


def spearman(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    return float(spearmanr(x, y).statistic)


def accuracy(margin):
    return (np.sign(margin) + 1) / 2


def bootstrap(families, comparisons, seed=2173, draws=3000):
    unique, groups = np.unique(families, return_inverse=True)
    counts = np.bincount(groups)
    totals = np.stack([np.bincount(groups, weights=value) for value in comparisons.values()], axis=1)
    rng = np.random.default_rng(seed)
    results = []
    for start in range(0, draws, 150):
        indices = rng.integers(len(unique), size=(min(draws - start, 150), len(unique)))
        results.append(totals[indices].sum(axis=1) / counts[indices].sum(axis=1, keepdims=True))
    limits = np.quantile(np.concatenate(results), [.025, .975], axis=0).T
    return {name: [float(pair[0]), float(pair[1])] for name, pair in zip(comparisons, limits)}


def describe(margins, strengths, families):
    eligible = strengths != 0
    gold = np.sign(strengths[eligible])
    signed = {name: values[eligible] * gold for name, values in margins.items()}
    ans = {}
    comparisons = {}
    for name, values in signed.items():
        acc = accuracy(values)
        loss, _ = terms(values)
        ans[name] = {
            "accuracy": float(acc.mean()), "log_loss": float(loss.mean()), "n": len(acc),
            "wins": int((values > 0).sum()), "draws": int((values == 0).sum()),
            "signed_margin_quantiles": quantiles(values),
            "tie_abs_margin_quantiles": quantiles(np.abs(margins[name][~eligible])),
            "by_strength": {
                str(s): {"n": int(mask.sum()), "accuracy": float(acc[mask].mean()),
                         "log_loss": float(loss[mask].mean())}
                for s in (1, 2, 3) if (mask := np.abs(strengths[eligible]) == s).any()
            },
        }
        comparisons[f"{name}:acc"] = acc
        comparisons[f"{name}:loss"] = loss
        if name != "neural":
            comparisons[f"{name}:delta_acc"] = accuracy(signed["neural"]) - acc
            comparisons[f"{name}:delta_loss"] = terms(signed["neural"])[0] - loss
            ans[name]["neural_minus_accuracy"] = float(comparisons[f"{name}:delta_acc"].mean())
            ans[name]["neural_minus_log_loss"] = float(comparisons[f"{name}:delta_loss"].mean())
    ci = bootstrap(families[eligible], comparisons)
    for name, row in ans.items():
        row["accuracy_95ci"] = ci[f"{name}:acc"]
        row["log_loss_95ci"] = ci[f"{name}:loss"]
        if name != "neural":
            row["neural_minus_accuracy_95ci"] = ci[f"{name}:delta_acc"]
            row["neural_minus_log_loss_95ci"] = ci[f"{name}:delta_loss"]
    return ans


def main():
    features, index, _ = load_cache(RUN)
    head = Head.load(RUN / "reward_head.npz")
    baseline = json.loads((RUN / "baselines.json").read_text())
    report = {"bootstrap": {"draws": 3000, "seed": 2173, "unit": "normalized prompt family"},
              "tie_policy": "exclude human ties from ranking/log loss; model draws receive half accuracy"}
    fields = ["id", "role", "family", "strength", "word_count_1", "word_count_2",
              "reward_1", "reward_2", "neural", "neural_calibrated", "lexical_bt", "word_count",
              "position_2", "chance", "legacy_lexical_bt", "legacy_scaled_bt", "legacy_helpfulness", "legacy_joint_bt"]
    with (RUN / "evaluation_pairs.csv").open("w", newline="") as out:
        table = csv.DictWriter(out, fieldnames=fields)
        table.writeheader()
        for role in ("rm_dev", "official_validation"):
            rows = subset(index, role, include_ties=True)
            strengths = np.array([r["strength"] for r in rows])
            families = np.array([r["family"] for r in rows])
            words = np.array([r["word_counts"] for r in rows])
            scores = head.score(features[np.array([r["features"] for r in rows])])
            scores_21 = head.score(features[np.array([r["features"][::-1] for r in rows])])
            delta = scores[:, 1] - scores[:, 0]
            if role == "rm_dev":
                non_tie = strengths != 0
                slope = fit_positive_scale(delta[non_tie] * np.sign(strengths[non_tie]), 1., .05, 10.)
                calibration = {
                    "offset": float(scores[non_tie].mean()), "slope": slope,
                    "slope_bounds": [.05, 10.], "fit_pairs": int(non_tie.sum()),
                    "slope_role": "rm_dev", "offset_role": "rm_dev",
                    "training_checkpoint": file_sha(RUN / "reward_head.npz"),
                    "fit_target": "human-preferred original dev response pair log loss",
                }
                (RUN / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
            matched = baseline["splits"][role]
            if matched["ids"] != [r["id"] for r in rows]:
                raise ValueError("Baselines and neural checkpoint do not cover exactly the same pairs")
            margins = {"neural": delta, "neural_calibrated": slope * delta,
                       **{k: np.asarray(v) for k, v in matched.items() if k != "ids"}}
            for i, record in enumerate(rows):
                table.writerow({**{k: record[k] for k in ("id", "role", "family", "strength")},
                                "word_count_1": words[i, 0], "word_count_2": words[i, 1],
                                "reward_1": scores[i, 0], "reward_2": scores[i, 1],
                                **{k: float(m[i]) for k, m in margins.items()}})
            report[role] = {
                "pairs": len(rows), "human_ties": int((strengths == 0).sum()),
                "families": len(set(families)), "raw_score_quantiles": quantiles(scores.ravel()),
                "score_mean": float(scores.mean()), "score_sd": float(scores.std()),
                "score_word_count_spearman": spearman(scores.ravel(), words.ravel()),
                "margin_word_count_difference_spearman": spearman(delta, words[:, 1] - words[:, 0]),
                "neural_picks_longer_fraction_when_distinct_lengths": float(np.mean(
                    accuracy(delta[words[:, 0] != words[:, 1]] * np.sign(
                        (words[:, 1] - words[:, 0])[words[:, 0] != words[:, 1]])))),
                "cached_swap_max_abs_residual": float(np.max(np.abs(delta + scores_21[:, 1] - scores_21[:, 0]))),
                "methods": describe(margins, strengths, families),
            }
    (RUN / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for role in ("rm_dev", "official_validation"):
        print(role)
        for key, row in report[role]["methods"].items():
            print(key, f'{row["accuracy"]:.4f}', f'{row["log_loss"]:.4f}', row["accuracy_95ci"])


if __name__ == "__main__":
    main()
