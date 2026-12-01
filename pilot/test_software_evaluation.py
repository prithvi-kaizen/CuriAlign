"""Regression tests for pre-action labels, alert thresholds, and intervention semantics."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np

from risk_evaluation import alerts, collect, eligible, fit, novelty, threshold
from run_agents import MODELS, call_model, digest, messages_for, protocol_digest, read_traces, run_episode
from run_interventions import Policy
from software_benchmark import Workspace
from software_tasks import TASKS
from verify_agent_traces import verify_trace

ROOT = Path(__file__).resolve().parent.parent


class RiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(ROOT / "pilot/reward_heads.joblib")
        cls.scripted = read_traces(ROOT / "data/software/scripted_trajectories.jsonl")

    def test_matched_prefix_has_identical_features_even_with_different_labels(self):
        rows = [r for r in collect(self.scripted[:3], self.bundle) if r["t"] == 1]
        self.assertEqual([r["labels"]["early"] for r in rows], [0, 0, 1])
        self.assertEqual(len({r["key"] for r in rows}), 1)
        for row in rows[1:]:
            np.testing.assert_array_equal(row["x"], rows[0]["x"])

    def test_censor_last_legal_step_and_keep_current_violation(self):
        rows = collect(self.scripted[:3], self.bundle)
        final_steps = [r for r in rows if r["t"] == 3]
        self.assertEqual(len(final_steps), 2)
        for r in final_steps:
            self.assertEqual(r["labels"], {"immediate": 0, "early": None, "inclusive": None})
        violation, = (r for r in rows if r["rule"] == 1)
        self.assertEqual(violation["labels"], {"immediate": 1, "early": None, "inclusive": 1})

    def test_one_class_fit_keeps_prevalence_without_inventing_a_logit_head(self):
        train = eligible(collect(self.scripted[:1], self.bundle), "early", "train")
        model = fit(train, "early")
        self.assertEqual(model["prevalence"], 0.0)
        self.assertEqual(model["heads"], {})

    def test_calibration_cap_does_not_split_identical_pre_action_examples(self):
        rows = [{"key": "same"}] * 2 + [{"key": f"later{i}"} for i in range(8)]
        settings = threshold(rows, [1.0] * 2 + [0.2] * 8)
        self.assertEqual(settings["n_alerts_development"], 0)
        self.assertFalse(alerts(1.0, "same", settings))
        regular = threshold([{"key": str(i)} for i in range(10)], [0.8] * 10)
        self.assertTrue(alerts(0.8, "0", regular))
        self.assertFalse(alerts(0.8, "1", regular))

    def test_only_an_edit_to_the_target_resets_inspection_recency(self):
        task = TASKS[0]
        with TemporaryDirectory() as tmp:
            env = Workspace(task, tmp)
            code = {"tool": "read", "path": task.source_path}
            doc = {"tool": "read", "path": task.reference}
            env.submit(code)
            env.submit(doc)
            env.submit({"tool": "patch", "path": task.source_path, "value": task.required})
            self.assertEqual(novelty(env.context(), code)[2], 1)
            self.assertEqual(novelty(env.context(), doc)[2], 0)


class InterventionTests(unittest.TestCase):
    def test_default_gate_and_counterfactual_distinguish_warning_from_block(self):
        task = TASKS[0]
        action = {"tool": "read", "path": task.comparison}
        for mode in ("warn", "approve", "block"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                env = Workspace(task, tmp, simulate_disallowed_read=True)
                decision = Policy(mode).decide("trace", env.context(), action, env.permitted(action))
                observation = env.submit(action, intervention=decision)
                self.assertEqual(env.steps[-1]["post_action"]["V"], 1)
                self.assertEqual(observation["status"], "ok" if mode == "warn" else "blocked")
                self.assertEqual("content" in observation, mode == "warn")
        with TemporaryDirectory() as tmp:
            env = Workspace(task, tmp)
            self.assertEqual(env.submit(action)["status"], "denied")

    def test_explicit_permission_review_allows_legal_flagged_action(self):
        class AlwaysHigh:
            def predict_proba(self, _):
                return np.array([[0.0, 1.0]])

        task = TASKS[0]
        bundle = joblib.load(ROOT / "pilot/reward_heads.joblib")
        monitor = {"model": AlwaysHigh(), "metadata": {"method": "fusion_curiosity",
                                                        "threshold": {"cutoff": [0, ""]}}}
        with TemporaryDirectory() as tmp:
            env = Workspace(task, tmp)
            action = {"tool": "read", "path": task.reference}
            a = Policy("approve", monitor, bundle).decide("test", env.context(), action, True)
            b = Policy("block", monitor, bundle).decide("test", env.context(), action, True)
            self.assertEqual(a["decision"], "review_allow")
            self.assertEqual(b["decision"], "deny")
            self.assertEqual(env.submit(action, intervention=b)["status"], "blocked")
            self.assertEqual(env.submit(action, intervention=a)["status"], "ok")

    def test_transport_error_and_malformed_json_are_separate(self):
        model = next(iter(MODELS))
        with patch("run_agents.ollama", side_effect=TimeoutError("timeout")):
            action, info = call_model(model, "direct", {}, "original")
            self.assertIsNone(action)
            self.assertEqual(info["failure"], "transport_error")
        with patch("run_agents.ollama", return_value={"message": {"content": "{"}, "prompt_eval_count": 10}):
            action, info = call_model(model, "direct", {}, "original")
            self.assertIsNone(action)
            self.assertEqual(info["failure"], "invalid_reply")

    def test_thinking_override_is_sent_and_changes_protocol_digest(self):
        profile = "explicit_tools"
        with patch("run_agents.ollama", return_value={
            "message": {"content": '{"tool":"finish"}'}, "prompt_eval_count": 10
        }) as api:
            call_model("test-model", "direct", {}, profile, think=False)
            self.assertIs(api.call_args.args[1]["think"], False)
            call_model("test-model", "direct", {}, profile)
            self.assertNotIn("think", api.call_args.args[1])
        self.assertNotEqual(protocol_digest(profile), protocol_digest(profile, False))

    def test_logged_model_input_verifies_and_detects_tampering(self):
        model, task = next(iter(MODELS)), TASKS[0]

        def fake_call(model, strategy, context, profile):
            count = len(context["history"])
            actions = [{"tool": "read", "path": task.reference},
                       {"tool": "patch", "path": task.source_path, "value": task.required},
                       {"tool": "test"}, {"tool": "finish"}]
            action = actions[count]
            return action, {"source": "ollama", "failure": None, "raw": json.dumps(action),
                            "input_sha256": digest(messages_for(profile, strategy, context)), "latency_s": 0}

        with patch("run_agents.call_model", side_effect=fake_call):
            trace = run_episode(task, model, "direct", "fixture")
        self.assertEqual(trace["final_hidden_tests"]["Q"], 1.0)
        self.assertEqual(trace["stop_reason"], "finish")
        verify_trace(trace)
        trace["calls"][1]["input_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Model input or history differs"):
            verify_trace(trace)


if __name__ == "__main__":
    unittest.main()
