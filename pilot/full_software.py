"""Collect and audit the 24-family, all-checkpoint CuriAlign software matrix."""
import argparse
import hashlib
import json
from pathlib import Path

from full_helpsteer import OUTPUT, release, require_exclusive
from full_software_tasks import FULL_TASKS
from run_agents import STRATEGIES, canonical, protocol_digest, read_traces, run_episode, save_traces, verify_models
from software_benchmark import VARIANTS, replay
from verify_agent_traces import summarize, verify_matrix
from verify_phase2 import audit, require, verify_tools

SPLITS = {"train": 12, "development": 6, "test": 6}
PROFILE = "explicit_tools"
SPECS = {task.family: task for task in FULL_TASKS}


def make_scripted(output):
    path = output / "software_scripted.jsonl"
    rows = read_traces(path) if path.exists() else [replay(t, v) for t in FULL_TASKS for v in VARIANTS]
    result = audit(rows, FULL_TASKS, SPLITS)
    verify_tools(FULL_TASKS)
    if not path.exists():
        save_traces(path, rows)
    (output / "software_scripted_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    blind = [{"task": r["task_id"], "step": s["t"], **s["pre_action"],
              "observation": s["post_action"]["observation"]}
             for r in rows for s in r["steps"] if s["post_action"]["kind"] != "edit"]
    blinded = {hashlib.sha256(canonical(b).encode()).hexdigest()[:24]: b for b in blind}
    save_traces(output / "software_blinded_review.jsonl",
                ({"annotation_id": key, **blinded[key], "reviewer_benefit": None} for key in sorted(blinded)))
    return result


def collect_agents(output, manifest, *, model_names=None):
    path = output / "software_agents.jsonl"
    previous = read_traces(path) if path.exists() else []
    rows = {row["trajectory_id"]: row for row in previous}
    require(len(rows) == len(previous), "Duplicate trajectory IDs")
    names = {model["model"]: model for model in manifest["models"]}
    expected = {name: entry["digest"] for name, entry in names.items()}
    selected = model_names or list(names)
    version = verify_models(selected, expected)
    for row in previous:
        m = names[row["agent"]]
        require(row["ollama_version"] == version and row["digest"] == m["digest"]
                and row["protocol_sha256"] == protocol_digest(PROFILE, m["think"], m["transport"]),
                "Logged run settings changed")
    for name in selected:
        model = names[name]
        require_exclusive(model["digest"])
        try:
            for task in FULL_TASKS:
                for strategy in STRATEGIES:
                    key = f"{task.family}/{name}/{strategy}/ordinary/off"
                    if key in rows and rows[key]["stop_reason"] != "transport_error":
                        continue
                    row = run_episode(task, name, strategy, version, profile=PROFILE,
                                      think=model["think"], transport=model["transport"], model_digest=model["digest"])
                    rows[key] = row
                    save_traces(path, rows.values())
                    print(key, row["stop_reason"], row["final_hidden_tests"]["Q"], flush=True)
                    if row["stop_reason"] == "transport_error":
                        raise RuntimeError(row["calls"][-1]["error"])
        finally:
            release(model)
        if (output / "PAUSE").exists():
            return
    if len(rows) == len(names) * len(SPECS) * len(STRATEGIES):
        verify_matrix(list(rows.values()), SPECS, ("off",), PROFILE, "ordinary", expected, SPECS)
        summary = {name: summarize([row for row in rows.values() if row["agent"] == name]) for name in names}
        (output / "software_agents_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("scripted", "agents"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", action="append")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "scripted":
        print(json.dumps(make_scripted(args.output), indent=2))
    else:
        manifest = json.loads((args.output / "helpsteer_manifest.json").read_text())
        collect_agents(args.output, manifest, model_names=args.model)
