"""Fit the primary regular Bradley–Terry head on cached features."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from neural_rm.bt import differences, linear_loss
from neural_rm.data import MANIFEST, ROOT, file_sha

RUN = Path(os.environ.get("CURIALIGN_REWARD_RUN", ROOT / ".rm-runs/milestone2"))


@dataclass(frozen=True)
class Head:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def score(self, features):
        return ((np.asarray(features, dtype=np.float64) - self.mean) / self.scale) @ self.weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            mean, scale, weights = (saved[key] for key in ("mean", "scale", "weights"))
        if (mean.ndim != 1 or mean.shape != scale.shape or scale.shape != weights.shape
                or any(not np.isfinite(x).all() for x in (mean, scale, weights)) or (scale <= 0).any()):
            raise ValueError("Invalid scalar head checkpoint")
        return cls(mean, scale, weights)


def read_index(output):
    return json.loads((output / "pair_index.json").read_text())


def load_cache(output):
    encoding = json.loads((output / "encoding.json").read_text())
    path = output / "features.npy"
    if not encoding["complete"] or file_sha(path) != encoding["features_sha256"]:
        raise ValueError("Frozen feature cache failed verification")
    if file_sha(MANIFEST) != encoding["manifest_sha256"] or file_sha(output / "pair_index.json") != encoding["pair_index_sha256"]:
        raise ValueError("Manifest or index does not match the feature cache")
    features = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(features.shape) != encoding["shape"] or features.dtype != np.float32:
        raise ValueError("Feature schema mismatch")
    return features, read_index(output), encoding


def subset(rows, role, include_ties=False):
    return [r for r in rows if r["role"] == role and r["features"] is not None
            and (include_ties or r["strength"] != 0)]


def fit_adam(train, train_strengths, dev, variant, steps):
    weights = np.zeros(train.shape[1], dtype=np.float64)
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    history = []
    best_loss = float("inf")
    best_step = 0
    for step in range(steps + 1):
        loss, gradient = linear_loss(train, weights, variant, train_strengths)
        # Select all experimental variants by the same regular dev log loss.
        dev_loss, _ = linear_loss(dev, weights)
        history.append({"step": step, "train_loss": loss, "dev_log_loss": dev_loss,
                        "gradient_l2": float(np.linalg.norm(gradient))})
        if not np.isfinite((loss, dev_loss)).all() or not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite reward training")
        if dev_loss < best_loss:
            best_loss, best_step, best_weights = dev_loss, step, weights.copy()
        if step == steps or step - best_step >= 30:
            break
        first = .9 * first + .1 * gradient
        second = .999 * second + .001 * gradient**2
        weights -= .003 * (first / (1.0 - .9**(step + 1))) / (
            np.sqrt(second / (1.0 - .999**(step + 1))) + 1e-8)
    return best_weights, best_step, history


def train(output, variant, steps):
    started = time.perf_counter()
    features, rows, encoding = load_cache(output)
    training, development = subset(rows, "rm_train"), subset(rows, "rm_dev")
    train_indices = np.unique([r["features"] for r in training])
    train_features = features[train_indices]
    mean = np.mean(train_features, axis=0, dtype=np.float64)
    scale = np.maximum(np.std(train_features, axis=0, dtype=np.float64), 1e-4)
    del train_features
    train_delta, train_strengths = differences(features, training, mean, scale)
    dev_delta, _ = differences(features, development, mean, scale)
    weights, step, history = fit_adam(train_delta, train_strengths, dev_delta, variant, steps)
    if step == 0 or not np.linalg.norm(weights) > 0:
        raise RuntimeError("Reward gradients did not select a nonzero head on development")
    suffix = "" if variant == "regular" else f"_{variant}"
    path = output / f"reward_head{suffix}.npz"
    np.savez(path, mean=mean, scale=scale, weights=weights)
    loaded = Head.load(path)
    result = {
        "variant": variant, "train_pairs": len(training), "dev_pairs": len(development),
        "unique_train_features": len(train_indices), "selected_step": step,
        "optimizer": {"name": "full batch Adam", "learning_rate": .003, "beta1": .9,
                      "beta2": .999, "epsilon": 1e-8, "steps_cap": steps, "patience": 30},
        "weight_l2": float(np.linalg.norm(weights)), "reload_bit_exact": bool(np.array_equal(loaded.weights, weights)),
        "fresh_reload_score_bit_exact": bool(np.array_equal(loaded.score(features[:8]), Head(mean, scale, weights).score(features[:8]))),
        "checkpoint_sha256": file_sha(path), "feature_sha256": encoding["features_sha256"],
        "backbone_sha256": encoding["backbone_sha256"], "manifest_sha256": file_sha(MANIFEST),
        "initial": history[0], "selected": history[step], "last": history[-1],
        "seconds": time.perf_counter() - started,
        "macos_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    for name, value in ((f"training{suffix}.json", result), (f"training_steps{suffix}.json", history)):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--variant", choices=("regular", "scaled", "margin"), default="regular")
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    train(args.output, args.variant, args.steps)
