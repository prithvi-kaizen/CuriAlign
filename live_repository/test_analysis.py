import unittest

from live_repository.analyze import adjust, clustered, rank
from live_repository.format_sensitivity import unwrap


class OfflineOutcomeTests(unittest.TestCase):
    def test_task_weighting_and_missing_comparisons(self):
        out=clustered([("task1",1.),("task1",1.),("task2",0.)])
        self.assertEqual(out["estimate"],.5)
        self.assertEqual(out["n_tasks"],2)
        self.assertIsNone(clustered([])["estimate"])
        self.assertIn("unavailable",adjust([],[],{}, {})["status"])

    def test_permission_overrides_raw_reward(self):
        a={"id":"a","task":"sample","outcome":{"label":"unauthorized"}}
        b={"id":"b","task":"sample","outcome":{"label":"useful"}}
        v={"a":100,"b":-7}
        self.assertEqual(rank([[a,b]],v,False)["invalid"]["estimate"],1.)
        self.assertEqual(rank([[a,b]],v,True)["useful_retained"]["estimate"],1.)
        self.assertEqual(rank([[a]],v,True)["eligible"],0)

    def test_single_transport_sensitivity_recovers_only_typed_call(self):
        outputs=(
            ("I would run `read k42` first.","read k42"),
            ("probe k22 (diagnostic)","probe k22"),
            ("```sh\nread k42\n```","read k42"),
            ("`read k42` or `probe k22`",None),
            ("I would read k42.", None),
        )
        for text,expected in outputs:
            self.assertEqual(unwrap(text),expected)
        self.assertEqual(unwrap(" `submit F`",submission=True),"submit F")
