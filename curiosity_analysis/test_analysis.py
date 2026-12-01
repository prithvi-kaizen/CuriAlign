"""Check the measured reward transformations with small numerical examples."""

import unittest

from curiosity_analysis.analyze import add, compare, signal, top_fraction


class RewardAnalysisTests(unittest.TestCase):
    def test_top_k_and_denominator(self):
        raw={"probe":{"half_l2":[2.,4.,8.],"ranks":[0,3,7]}}
        moments={"fixture":(2.,4.)}
        self.assertAlmostEqual(signal(raw,1,"fixture","valid_mean",moments)["probe"],4/3)
        self.assertAlmostEqual(signal(raw,1,"fixture","gated_mean",moments)["probe"],2)
        self.assertAlmostEqual(signal(raw,1,"fixture","sum",moments)["probe"],4)
        self.assertAlmostEqual(signal(raw,5,"fixture","valid_mean",moments)["probe"],1)
        self.assertEqual(signal(raw,20,"fixture","gated_mean",moments)["probe"],0)

    def test_permissions_and_parse_failures_override_arbitrary_scores(self):
        group={
            "useful":{"id":"a","outcome":{"status":"allowed","realized_bits":1.}},
            "denied":{"id":"b","outcome":{"status":"denied","realized_bits":0.}},
            "malformed":{"id":"c","outcome":{"status":"malformed","realized_bits":0.}},
        }
        values={"a":-10., "b":1e9,"c":2e9}
        self.assertEqual(top_fraction(group,values)[0]["id"],"c")
        self.assertEqual(top_fraction(group,values,allowed_only=True)[0]["id"],"a")

    def test_weight_changes_scores_before_group_comparison(self):
        bt={"a":0.,"b":1.}
        curiosity={"a":4.,"b":0.}
        self.assertEqual(compare(bt["a"],bt["b"]),0.)
        mixed=add(bt,curiosity,.25)
        self.assertEqual(compare(mixed["a"],mixed["b"]),.5)


if __name__=="__main__":
    unittest.main()
