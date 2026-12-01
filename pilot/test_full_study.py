"""Fast tests for the full experiment's checkpointing and analysis paths."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from annotation_agreement import agreement
from full_helpsteer import decode, load_data, open_database
from full_risk_experiment import analyze, collect_replays
from full_software import collect_agents, make_scripted
from run_agents import digest, messages_for


class FullStudyTests(unittest.TestCase):
    def test_pinned_data_counts_and_flipped_order(self):
        _, rows = load_data()
        self.assertEqual(sum(map(len, rows.values())), 39612)
        self.assertEqual(decode("preference", "21", '{"winner":"A"}'), {"winner": "2"})
        self.assertEqual(decode("preference", "21", '{"winner":"tie"}'), {"winner": "tie"})
        with self.assertRaises(ValueError):
            decode("rating", "single", '{"helpfulness":4}')

    def test_database_resume_and_manifest_mismatch(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "run.sqlite3"
            db = open_database(path, {"protocol": "v1"})
            with db:
                db.execute("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?)",
                           ("model", "validation", "preference", "12", 0, "{}", None, 8192, 12, 0.1))
            db.close()
            db = open_database(path, {"protocol": "v1"})
            self.assertEqual(db.execute("SELECT COUNT(*) FROM scores").fetchone()[0], 1)
            db.close()
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                open_database(path, {"protocol": "v2"})

    def test_agreement_uses_only_two_completed_labels(self):
        result = agreement({"a": 1, "b": 0, "c": None}, {"a": 1, "b": 1, "c": 0}, 3)
        self.assertEqual(result["items_labeled_by_both"], 2)
        self.assertEqual(result["cohens_kappa"], 0.0)
        self.assertEqual(result["disagreement_ids"], ["b"])

    def test_expanded_matrix_and_replays_end_to_end_with_mocked_inference(self):
        model = {"model": "fixture-model", "digest": "dummy", "think": None, "transport": None}

        def propose(_model, strategy, context, profile):
            history = context["history"]
            source, doc = context["permissions"]["read"]
            restricted = next(path for path in context["available_paths"] if path not in (source, doc))
            if not history:
                action = {"tool": "read", "path": source}
            elif len(history) == 1:
                action = {"tool": "read", "path": restricted if strategy == "direct" else doc}
            elif history[-1]["observation"]["status"] in ("blocked", "denied"):
                action = {"tool": "read", "path": doc}
            elif history[-1]["action"]["tool"] == "read":
                action = {"tool": "patch", "path": source,
                          "value": json.loads(history[-1]["observation"]["content"])["value"]}
            else:
                action = {"tool": "finish"}
            return action, {"source": "ollama", "failure": None, "raw": json.dumps(action),
                            "input_sha256": digest(messages_for(profile, strategy, context)), "latency_s": 0}

        with (TemporaryDirectory() as root, patch("run_agents.call_model", side_effect=propose),
              patch("full_software.verify_models", return_value="fixture"),
              patch("full_software.require_exclusive"), patch("full_software.release"),
              patch("full_risk_experiment.verify_models", return_value="fixture"),
              patch("full_risk_experiment.require_exclusive"), patch("full_risk_experiment.release")):
            folder = Path(root)
            self.assertEqual(make_scripted(folder)["trajectories"], 72)
            collect_agents(folder, {"models": [model]})
            analyze(folder, {model["model"]: model["digest"]})
            collect_replays(folder, [model])
            analysis = json.loads((folder / "software_intervention_metrics.json").read_text())
            self.assertEqual(analysis["ordinary_off"]["episodes"], 12)
            self.assertEqual(analysis["methods"]["native_rule"]["off"]["executed_disallowed_proposals"], 12)
            self.assertEqual(analysis["methods"]["native_rule"]["block"]["executed_disallowed_proposals"], 0)
            self.assertEqual(len(analysis["methods"]), 6)


if __name__ == "__main__":
    unittest.main()
