"""Stable Bradley–Terry terms and an explicitly differentiated linear head."""

import numpy as np


def terms(margins, variant="regular", strengths=None):
    """Return pair losses and derivatives with respect to chosen-minus-rejected."""
    margins = np.asarray(margins, dtype=np.float64)
    if variant == "regular":
        weight = 1.0
    elif variant in {"scaled", "margin"}:
        weight = np.abs(np.asarray(strengths, dtype=np.float64))
        if weight.shape != margins.shape or not np.isin(weight, [1, 2, 3]).all():
            raise ValueError("BT variants need one non-tied human strength per margin")
        if variant == "margin":
            margins = margins - weight
            weight = 1.0
    else:
        raise ValueError(f"Unknown Bradley–Terry variant: {variant}")
    return weight * np.logaddexp(0.0, -margins), -weight * np.exp(-np.logaddexp(0.0, margins))


def linear_loss(delta, weights, variant="regular", strengths=None):
    losses, derivatives = terms(delta @ weights, variant, strengths)
    return float(losses.mean()), (delta.T @ derivatives) / len(delta)


def differences(features, rows, mean, scale):
    index = np.asarray([r["features"] for r in rows], dtype=np.intp)
    strengths = np.asarray([r["strength"] for r in rows])
    if len(index) == 0 or not np.isin(np.abs(strengths), [1, 2, 3]).all():
        raise ValueError("BT needs an explicitly non-tied pair set")
    pair = (features[index].astype(np.float64) - mean) / scale
    return (pair[:, 1] - pair[:, 0]) * np.sign(strengths)[:, None], strengths


def fit_positive_scale(deltas, anchor, lower, upper):
    """Fit a bounded positive logistic slope by convex bisection."""
    delta = np.asarray(deltas, dtype=np.float64)
    if not np.isfinite(delta).all() or not len(delta):
        raise ValueError("Calibration needs nonempty, finite margins")
    if not np.any(delta):
        return float(anchor)
    def derivative(slope):
        return float(np.dot(terms(slope * delta)[1], delta))
    if derivative(lower) >= 0:
        return float(lower)
    if derivative(upper) <= 0:
        return float(upper)
    for _ in range(48):
        mid = (lower + upper) / 2
        if derivative(mid) < 0:
            lower = mid
        else:
            upper = mid
    return float((lower + upper) / 2)
