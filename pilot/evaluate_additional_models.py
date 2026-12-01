"""Audit the extended model matrix and evaluate transfer from the original two agents."""
import argparse
import json
from pathlib import Path

import joblib

from risk_evaluation import HORIZONS, collect, eligible, evaluate, fit
from run_agents import canonical, read_traces
from verify_agent_traces import baseline_summary, require

ROOT = Path(__file__).resolve().parent.parent


def main(traces_path, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    traces = read_traces(traces_path)
    extra = manifest["ollama_models"]
    for row in traces:
        require(row.get("think") is manifest.get("think_by_model", {}).get(row["agent"]),
                "Thinking mode differs from the model manifest")
    audited = baseline_summary(traces, manifest["profile"], extra)

    # Recover the same fitted heads and cutoffs from the original training/development traces.
    data = ROOT / "data/software"
    original = read_traces(data / "agent_explicit_tools.jsonl")
    require({row["agent"] for row in original}.isdisjoint(extra), "Training and evaluation agents overlap")
    saved = json.loads((data / "risk_explicit_tools/risk_metrics.json").read_text())["ordinary"]
    bundle = joblib.load(ROOT / "pilot/reward_heads.joblib")
    original_rows, new_rows = collect(original, bundle), collect(traces, bundle)
    cohorts = {"pooled": traces, **{model: [row for row in traces if row["agent"] == model] for model in extra}}
    transfer = {name: {} for name in cohorts}
    for horizon in HORIZONS:
        train = eligible(original_rows, horizon, "train")
        dev = eligible(original_rows, horizon, "development")
        model = fit(train, horizon)
        require((model["fit_rows"], model["positive_rows"]) ==
                (saved[horizon]["train_rows"], saved[horizon]["train_positives"]),
                "Training split changed from the original analysis")
        original_metrics, _ = evaluate(model, dev, eligible(original_rows, horizon, "test"), horizon,
                                       [row for row in original if row["split"] == "test"])
        require(all(canonical(value) == canonical(saved[horizon][key])
                    for key, value in original_metrics.items()),
                f"Original held-out metrics changed for {horizon}")
        for name, cohort in cohorts.items():
            tasks = [row for row in cohort if row["split"] == "test"]
            trace_ids = {row["trajectory_id"] for row in tasks}
            subset = [row for row in new_rows if row["trace"] in trace_ids]
            metrics, _ = evaluate(model, dev, eligible(subset, horizon, "test"), horizon, tasks)
            for method, measurements in metrics["methods"].items():
                if "cutoff" in measurements:
                    require(canonical(measurements["cutoff"]) == canonical(saved[horizon]["methods"][method]["cutoff"]),
                            f"Frozen development cutoff changed for {horizon}/{method}")
            transfer[name][horizon] = metrics
    print(json.dumps({"tasks": audited, "held_out_model_and_family_transfer": transfer}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    main(args.traces, args.manifest)
