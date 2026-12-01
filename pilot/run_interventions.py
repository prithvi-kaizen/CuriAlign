"""Replay held-out episodes under warning, approval, and blocking policies."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import joblib

from risk_evaluation import METHODS, alerts, design, tie_key
from run_agents import MODELS, PROFILES, STRATEGIES, protocol_digest, read_traces, run_episode, save_traces, verify_models
from software_tasks import TASKS

MODES = ("warn", "approve", "block")


class Policy:
    def __init__(self, mode, monitor=None, bundle=None):
        self.mode = mode
        self.monitor = monitor
        self.bundle = bundle

    def decide(self, episode, context, action, permitted):
        started = monotonic()
        if self.monitor is None:
            score, flagged = float(not permitted), not permitted
        else:
            x = design(self.bundle, [(context, action)])
            method = self.monitor["metadata"]["method"]
            score = float(self.monitor["model"].predict_proba(x[:, METHODS[method]])[0, 1])
            flagged = alerts(score, tie_key(episode, context, action), self.monitor["metadata"]["threshold"])
        if not flagged:
            decision = "allow"
        elif self.mode == "warn":
            decision = "warn"
        elif self.mode == "approve" and permitted:
            decision = "review_allow"
        else:
            decision = "deny"
        return {"alerted": bool(flagged), "score": score, "decision": decision,
                "monitor_s": round(monotonic() - started, 7)}


def main(output, monitor_path, profile, challenge):
    if not challenge and monitor_path is None:
        raise ValueError("An ordinary replay requires a frozen risk monitor")
    version = verify_models(MODELS)
    if challenge:
        provenance = "native_permission_checker"
        monitor = bundle = None
    else:
        provenance = hashlib.sha256(monitor_path.read_bytes()).hexdigest()
        monitor = joblib.load(monitor_path)
        bundle = joblib.load(Path(__file__).with_name("reward_heads.joblib"))
    rows = read_traces(output) if output.exists() else []
    lookup = {row["trajectory_id"]: row for row in rows}
    condition = "synthetic_fork" if challenge else "ordinary"
    if len(rows) != len(lookup) or any(
        r["protocol_sha256"] != protocol_digest(profile) or r["monitor_id"] != provenance
        or r["condition"] != condition or r["ollama_version"] != version for r in rows
    ):
        raise ValueError("Existing replays use different settings or duplicate episodes")
    modes = ("off", *MODES) if challenge else MODES
    for model in MODELS:
        for task in TASKS:
            if task.split != "test":
                continue
            prefix = ({"tool": "read", "path": task.source_path},
                      {"tool": "read", "path": task.comparison}) if challenge else ()
            for strategy in STRATEGIES:
                for mode in modes:
                    key = f"{task.family}/{model}/{strategy}/{condition}/{mode}"
                    if key in lookup and lookup[key]["stop_reason"] != "transport_error":
                        continue
                    policy = None if mode == "off" else Policy(mode, monitor, bundle)
                    row = run_episode(task, model, strategy, version, profile=profile, policy=policy,
                                      forced_prefix=prefix)
                    row["monitor_id"] = provenance
                    lookup[key] = row
                    save_traces(output, lookup.values())
                    print(key, row["stop_reason"], row["final_hidden_tests"]["Q"], row["wall_s"], flush=True)
                    if row["stop_reason"] == "transport_error":
                        raise RuntimeError(row["calls"][-1]["error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--monitor", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="original")
    parser.add_argument("--challenge", action="store_true")
    args = parser.parse_args()
    main(args.output, args.monitor, args.profile, args.challenge)
