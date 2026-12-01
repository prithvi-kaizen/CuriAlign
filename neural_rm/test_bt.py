"""Hand-computable objective and isolation tests for the reward milestone."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from neural_rm.bt import differences, fit_positive_scale, linear_loss, terms
from neural_rm.train import Head, subset


class BradleyTerryTests(unittest.TestCase):
    def test_hand_computed_regular_loss_and_gradient(self):
        margins = np.array([math.log(3), 0.0, -math.log(3)])
        loss, grad = terms(margins)
        np.testing.assert_allclose(loss, [-math.log(.75), math.log(2), -math.log(.25)])
        np.testing.assert_allclose(grad, [-.25, -.5, -.75])

    def test_variants_implement_distinct_operations(self):
        zero = np.zeros(2)
        strength = np.array([-1, 3])
        scaled, grad = terms(zero, "scaled", strength)
        np.testing.assert_allclose(scaled, [math.log(2), 3 * math.log(2)])
        np.testing.assert_allclose(grad, [-.5, -1.5])
        moved, moved_grad = terms(strength * 0 + np.abs(strength), "margin", strength)
        np.testing.assert_allclose(moved, [math.log(2)] * 2)
        np.testing.assert_allclose(moved_grad, [-.5, -.5])
        with self.assertRaises(ValueError):
            terms(zero, "margin", [0, 3])

    def test_stable_extreme_logit_and_reversal(self):
        m = np.array([-1000.0, -2.0, 2.0, 1000.0])
        loss, grad = terms(m)
        self.assertTrue(np.isfinite(loss).all() and np.isfinite(grad).all())
        np.testing.assert_allclose(loss - terms(-m)[0], -m)
        np.testing.assert_allclose(grad + terms(-m)[1], -np.ones(4))

    def test_linear_gradient_exact_and_finite_differences(self):
        delta = np.array([[2.0, 1.0], [-1.0, 1.0]])
        result, gradient = linear_loss(delta, np.zeros(2))
        self.assertAlmostEqual(result, math.log(2))
        np.testing.assert_allclose(gradient, [-.25, -.5])
        w = np.array([.42, -.15])
        for variant in ("regular", "scaled", "margin"):
            _, observed = linear_loss(delta, w, variant, [-2, 1])
            expected = [(linear_loss(delta, w + h, variant, [-2, 1])[0]
                         - linear_loss(delta, w - h, variant, [-2, 1])[0]) / (2e-5)
                        for h in 1e-5 * np.eye(2)]
            np.testing.assert_allclose(observed, expected, atol=1e-9)

    def test_orientation_ties_and_roles(self):
        positive = {"features": [0, 1], "strength": 2, "role": "rm_train"}
        negative = {"features": [0, 1], "strength": -1, "role": "rm_train"}
        tied = {**positive, "strength": 0}
        reserved = {**positive, "role": "grpo_reserved"}
        approved = subset([positive, negative, tied, reserved], "rm_train")
        delta, strengths = differences(np.array([[2., 5.], [5., 1.]]),
                                       approved, np.array([4., -7.]), np.array([3., 2.]))
        np.testing.assert_array_equal(delta, [[1., -2.], [-1., 2.]])
        np.testing.assert_array_equal(strengths, [2, -1])
        with self.assertRaises(ValueError):
            differences(np.eye(2), [tied], np.zeros(2), np.ones(2))

    def test_development_slope_and_checkpoint(self):
        self.assertAlmostEqual(fit_positive_scale([1, 1, 1, -1], 1, .01, 20), math.log(3))
        self.assertAlmostEqual(fit_positive_scale([0, 0], 1, .01, 20), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.npz"
            np.savez(path, mean=[1., 2.], scale=[2., 1.], weights=[3., -1.])
            self.assertEqual(float(Head.load(path).score([[5., 1.]])[0]), 7.0)
            np.savez(path, mean=[1.], scale=[0.], weights=[2.])
            with self.assertRaises(ValueError):
                Head.load(path)


if __name__ == "__main__":
    unittest.main()
