"""Run the full CuriAlign study serially and resume from durable checkpoints."""
import argparse
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import full_helpsteer
from full_helpsteer_status import summarize as summarize_helpsteer
from full_risk_experiment import analyze, collect_replays
from full_software import collect_agents, make_scripted


def manifest(output):
    return json.loads((output / "helpsteer_manifest.json").read_text())


def validate_helpsteer(output):
    full_helpsteer.main(SimpleNamespace(output=output, stage="validation"))
    if (output / "PAUSE").exists():
        return
    summary = summarize_helpsteer(output.resolve())
    path = output / "helpsteer_validation_summary.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temp, path)


def study(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run_state.json"
    with (output / "worker.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A full-study worker already owns this output directory") from exc
        done = json.loads(path.read_text())["completed"] if path.exists() else []

        def checkpoint(phase, status, error=None):
            state = {"pid": os.getpid(), "completed": done, "phase": phase, "status": status,
                     "stop_after": stop_after(),
                     "updated_utc": datetime.now(timezone.utc).isoformat(), "error": error}
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(state, indent=2) + "\n")
            os.replace(temp, path)
            print(f"{status}: {phase}" + (f" · {error}" if error else ""), flush=True)

        stages = (
            ("scripted_benchmark", lambda: make_scripted(output)),
            ("helpsteer_preflight", lambda: full_helpsteer.main(SimpleNamespace(output=output, stage="smoke"))),
            ("software_agents", lambda: collect_agents(output, manifest(output))),
            ("software_risk", lambda: analyze(output, {m["model"]: m["digest"] for m in manifest(output)["models"]})),
            ("helpsteer_validation", lambda: validate_helpsteer(output)),
            ("software_interventions", lambda: collect_replays(output, manifest(output)["models"])),
            ("full_helpsteer", lambda: full_helpsteer.main(SimpleNamespace(output=output, stage="all"))),
        )
        phase_names = {phase for phase, _ in stages}

        def stop_after():
            try:
                stop = (output / "STOP_AFTER").read_text().strip()
            except FileNotFoundError:
                return None
            if stop not in phase_names:
                raise ValueError(f"Unknown STOP_AFTER phase: {stop!r}")
            return stop

        def stop_if_reached():
            stop = stop_after()
            if stop in done:
                checkpoint(stop, "stopped")
                return True
            return False

        for phase, run in stages:
            if stop_if_reached():
                return
            if phase in done:
                continue
            if (output / "PAUSE").exists():
                checkpoint(phase, "paused")
                return
            checkpoint(phase, "running")
            try:
                run()
            except BaseException as failure:
                checkpoint(phase, "interrupted" if isinstance(failure, KeyboardInterrupt) else "failed", str(failure))
                raise
            if (output / "PAUSE").exists():
                checkpoint(phase, "paused")
                return
            done.append(phase)
            checkpoint(phase, "complete")
        if stop_if_reached():
            return
        checkpoint("full_study", "complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=full_helpsteer.OUTPUT)
    study(parser.parse_args().output)
