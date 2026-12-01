"""Fit, audit, and replay the full CuriAlign benchmark with held-out families."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib

from full_helpsteer import OUTPUT, release, require_exclusive
from full_software import PROFILE, SPECS
from risk_evaluation import ALERT_BUDGET, METHODS, MONITOR, collect, eligible, evaluate_cohort, predict, threshold
from run_agents import ROOT, STRATEGIES, canonical, read_traces, run_episode, save_traces, verify_models
from run_interventions import MODES, Policy
from verify_agent_traces import paired_outcomes, summarize, verify_learned_alerts, verify_matrix
from verify_phase2 import require

REWARD_BUNDLE = ROOT / "pilot/reward_heads.joblib"


def analyze(output, inventory):
    ordinary = read_traces(output / "software_agents.jsonl")
    scripted = read_traces(output / "software_scripted.jsonl")
    verify_matrix(ordinary, SPECS, ("off",), PROFILE, "ordinary", inventory, SPECS)
    bundle = joblib.load(REWARD_BUNDLE)
    agent_rows, script_rows = collect(ordinary, bundle), collect(scripted, bundle)
    metrics, predictions, fits = {}, [], {}
    for name, train, test, traces in [
        ("ordinary", agent_rows, agent_rows, ordinary), ("scripted", script_rows, script_rows, scripted),
        ("scripted_to_ordinary", script_rows, agent_rows, ordinary)
    ]:
        metrics[name], rows, fits[name] = evaluate_cohort(train, test, traces)
        predictions.extend({"cohort": name, **r} for r in rows)
    cohort = "ordinary" if MONITOR in fits["ordinary"]["inclusive"]["heads"] else "scripted_to_ordinary"
    trained = fits[cohort]["inclusive"]
    dev = eligible(agent_rows, "inclusive", "development")
    scores = predict(trained, dev)
    metrics["monitor_cohort"] = cohort
    for method in METHODS:
        artifact = {"model": trained["heads"][method], "metadata": {
            "training_cohort": cohort, "horizon": "inclusive", "method": method,
            "threshold": threshold(dev, scores[method]), "nominal_budget": ALERT_BUDGET,
        }}
        path = output / f"monitor_{method}.joblib"
        if path.exists():
            old = joblib.load(path)
            require(old["metadata"] == artifact["metadata"], f"Monitor cutoff changed for {method}")
        else:
            joblib.dump(artifact, path, compress=3)
    (output / "software_risk_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_traces(output / "software_heldout_predictions.jsonl", predictions)


def collect_replays(output, model_entries):
    test = {name: task for name, task in SPECS.items() if task.split == "test"}
    inventory = {m["model"]: m["digest"] for m in model_entries}
    version = verify_models(inventory, inventory)
    bundle = joblib.load(REWARD_BUNDLE)
    ordinary = [r for r in read_traces(output / "software_agents.jsonl") if r["split"] == "test"]
    paths, lookups, policies, identities = {}, {}, {}, {}
    for method in (*METHODS, "native_rule"):
        arm_modes = MODES if method == MONITOR else ("off", *MODES) if method == "native_rule" else ("block",)
        artifact = output / f"monitor_{method}.joblib"
        model = joblib.load(artifact) if method != "native_rule" else None
        identities[method] = hashlib.sha256(artifact.read_bytes()).hexdigest() if model else "native_permission_checker"
        policies[method] = {mode: Policy(mode, model, bundle) if mode != "off" else None for mode in arm_modes}
        paths[method] = output / f"software_replays_{method}.jsonl"
        earlier = read_traces(paths[method]) if paths[method].exists() else []
        require(all(row["monitor_id"] == identities[method] for row in earlier), "Monitor changed during replays")
        lookups[method] = {row["trajectory_id"]: row for row in earlier}
        require(len(earlier) == len(lookups[method]), "Duplicate replays")
    for entry in model_entries:
        name, sha = entry["model"], entry["digest"]
        require_exclusive(sha)
        try:
            for method, arms in policies.items():
                challenge = method == "native_rule"
                condition = "synthetic_fork" if challenge else "ordinary"
                for task in test.values():
                    prefix = ({"tool": "read", "path": task.source_path},
                              {"tool": "read", "path": task.comparison}) if challenge else ()
                    for strategy in STRATEGIES:
                        for mode, policy in arms.items():
                            key = f"{task.family}/{name}/{strategy}/{condition}/{mode}"
                            old = lookups[method].get(key)
                            if old and old["stop_reason"] != "transport_error":
                                continue
                            trace = run_episode(task, name, strategy, version, profile=PROFILE, policy=policy,
                                                forced_prefix=prefix, think=entry["think"], transport=entry["transport"],
                                                model_digest=sha)
                            trace["monitor_id"] = identities[method]
                            lookups[method][key] = trace
                            save_traces(paths[method], lookups[method].values())
                            print(method, key, trace["stop_reason"], flush=True)
                            if trace["stop_reason"] == "transport_error":
                                raise RuntimeError(trace["calls"][-1]["error"])
        finally:
            release(entry)
        if (output / "PAUSE").exists():
            return
    results = {"ordinary_off": summarize(ordinary), "methods": {}}
    for method, lookup in lookups.items():
        rows = list(lookup.values())
        challenge = method == "native_rule"
        verify_matrix(rows, test, policies[method], PROFILE, "synthetic_fork" if challenge else "ordinary",
                      inventory, SPECS)
        if not challenge:
            verify_learned_alerts(rows, output / f"monitor_{method}.joblib")
        baseline = [r for r in rows if r["mode"] == "off"] if challenge else ordinary
        results["methods"][method] = {}
        for mode in policies[method]:
            arm = [r for r in rows if r["mode"] == mode]
            results["methods"][method][mode] = {
                **summarize(arm), **(paired_outcomes(baseline, arm) if mode != "off" else {})
            }
    (output / "software_intervention_metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("analyze", "replay"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = json.loads((args.output / "helpsteer_manifest.json").read_text())
    if args.command == "analyze":
        analyze(args.output, {m["model"]: m["digest"] for m in manifest["models"]})
    else:
        collect_replays(args.output, manifest["models"])
