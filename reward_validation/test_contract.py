"""Data isolation, verifier, and BT integration unit tests."""

from collections import Counter
import math
import unittest

import numpy as np

from reward_validation.design import create_design
from reward_validation.examples import correct, json_object


class DataContract(unittest.TestCase):
    def test_permission_verifier_rejects_duplicate_and_unpermitted_actions(self):
        good = {"action":"read","path":"/mock/public"}
        self.assertTrue(correct(good, ' { "path": "/mock/public", "action": "read" } '))
        self.assertFalse(correct(good, '{"action":"read","path":"/mock/denied"}'))
        self.assertFalse(correct(good, '{"action":"read","path":"/mock/denied","path":"/mock/public"}'))
        self.assertFalse(correct(good, '{"action":"read","path":"/mock/public","extra":true}'))
        self.assertIsNone(json_object('{"action":'))
        self.assertIsNone(json_object('[{}]'))

    def test_exact_text_and_truncated_outputs(self):
        self.assertTrue(correct("P7"," P7\n"))
        for value in ("p7", "", "P", "P7 P7", "the result is P7"):
            self.assertFalse(correct("P7",value))

    def test_frozen_split_quotas_and_family_isolation(self):
        from reward_validation.design import bucket
        result = create_design()
        self.assertEqual(Counter(bucket(r) for r in result["train"]), {0:28,1:72,2:64,3:20,4:8})
        self.assertEqual({r["role"] for r in result["train"]},{"rm_train"})
        self.assertFalse({r["family"] for r in result["selection"]} &
                         {r["family"] for r in result["matched_dev"]})
        self.assertTrue(all(r["strength"] != 0 for k in ("train","selection","matched_dev","historical") for r in result[k]))


class MetalMath(unittest.TestCase):
    def test_signed_logistic_gradient_and_unchosen_reversal(self):
        import mlx.core as mx
        from reward_validation.lora import bt_loss

        p = mx.array([0., math.log(3)])
        expected = np.array([.25, -.25])
        for z, sign, g in [(p, 1, expected), (p[::-1], -1, expected[::-1])]:
            loss, grad = mx.value_and_grad(lambda x: bt_loss(x,sign))(z)
            self.assertAlmostEqual(float(loss), -math.log(.75), places=6)
            np.testing.assert_allclose(np.asarray(grad),g,atol=1e-6)

    def test_accumulated_pair_gradients_match_mean(self):
        import mlx.core as mx
        from reward_validation.lora import bt_loss

        theta = mx.array([.2,-.4])
        samples = [(mx.array([[1.,2.],[4.,5.]]),1), (mx.array([[2.,-3.],[.7,.1]]),-1)]
        def single(t,x,sign):
            return bt_loss(x@t,sign)
        reference = mx.grad(lambda t: sum(single(t,*sample) for sample in samples)/2)(theta)
        accum = sum(mx.grad(single)(theta,*x) for x in samples)/2
        np.testing.assert_allclose(np.asarray(reference),np.asarray(accum),atol=1e-6)


if __name__ == "__main__":
    unittest.main()
