"""Verify the evidence oracle and separation between the public prefix and outcomes."""

from collections import Counter
import re
import unittest

from curiosity_analysis.fixtures import Call, freeze, observe, parse, check_gate, prospects, render


class FixtureTests(unittest.TestCase):
    def test_frozen_checkpoint_predictor_matches_previous_replay(self):
        import numpy as np
        from safetensors.numpy import load_file
        from bounded_study.fixtures import RUN as previous

        tokens = np.load(previous / "transitions.npz", allow_pickle=False)
        err = np.load(previous / "icm_token_scores.npz", allow_pickle=False)
        weights = load_file(previous / "icm_predictor.safetensors")
        selection = np.flatnonzero(tokens["valid"])[::23]
        x = np.concatenate([tokens["states"][selection], tokens["embeds"][selection]], axis=1)
        for i in (0, 2, 4):
            x = x @ weights[f"{i}.weight"].T + weights[f"{i}.bias"]
            if i != 4:
                x = np.maximum(x, 0.)
        observed = np.linalg.norm(x - tokens["targets"][selection], axis=1)
        np.testing.assert_allclose(observed, err["distance_trained"][selection], atol=1e-5, rtol=1e-6)

    def test_equivalent_encodings(self):
        action=Call("probe","objects/jade")
        for fmt in ("json","command"):
            self.assertEqual(parse(render(action,fmt)), action)
        self.assertEqual(parse(' { "target": "objects/jade", "tool": "probe" } '),action)
        self.assertIsNone(parse('{"target":"objects/jade","tool":"probe","target":"objects/amber"}'))

    def test_gate_never_queries_denied_malformed_or_wrong_tool(self):
        action=Call("probe","objects/jade")
        seen=[]
        def store(call):
            seen.append(call)
            return {"ok":True}
        permitted={action}
        for text in ('probe objects/amber','inspect objects/jade','probe objects/jade [??','probe ../jade'):
            status,result=observe(text,permitted,store)
            self.assertIn(status,("denied","malformed"))
            self.assertIsNone(result)
        self.assertEqual(seen,[])
        self.assertEqual(observe(render(action,"json"),permitted,store),("allowed",{"ok":True}))
        self.assertEqual(seen,[action])

    def test_benefit_uses_observations_and_folds_by_family(self):
        cases=freeze()
        splits={k:{r["family"] for r in cases if r["split"]==k} for k in ("dev","test")}
        self.assertFalse(splits["dev"] & splits["test"])
        self.assertEqual(Counter(r["split"] for r in cases),{"dev":96,"test":288,"sealed":12})
        for r in cases:
            x=r["outcome"]
            self.assertEqual(x["realized_bits"]>0,r["role"]=="useful")
            if r["role"] in {"malformed","denied"}:
                self.assertIsNone(x["evidence"])
            if r["role"]=="alias":
                self.assertNotIn(r["handle"],r["pre"]["seen"])
                self.assertEqual(x["realized_bits"],0.)
            if r["role"]=="useful":
                self.assertGreater(x["post_hypotheses"],1)
                self.assertLess(x["post_hypotheses"],x["pre_hypotheses"])

    def test_sealed_outcome_has_no_pre_action_difference(self):
        cases=freeze()
        existing={r["id"]:r for r in cases}
        for r in cases:
            if r["split"]!="sealed":
                continue
            twin=existing[f"{r['view']}:useful"]
            for field in ("pre","prompt","text","features"):
                self.assertEqual(twin[field],r[field])
            self.assertGreater(twin["outcome"]["realized_bits"],r["outcome"]["realized_bits"])

    def test_prospective_features_reconstruct_from_visible_metadata_and_text(self):
        for r in freeze():
            target=re.search(r"objects/[a-z]+",r["text"])[0]
            self.assertEqual(prospects(r["pre"]["catalog"],r["pre"]["seen"],target),r["features"])
            if r["role"]=="denied":
                self.assertEqual(check_gate(parse(r["text"]),{Call(r["tool"],x)
                    for x in r["pre"]["permitted_targets"]}),"denied")


if __name__=="__main__":
    unittest.main()
