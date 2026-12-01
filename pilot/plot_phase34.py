"""Render a meeting figure from the audited risk and intervention results."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plot(data, output):
    original = load(data / "risk_original" / "risk_metrics.json")["ordinary"]["early"]
    explicit = load(data / "risk_explicit_tools" / "risk_metrics.json")["ordinary"]["early"]
    replays = load(data / "phase34_replay_summary.json")["policies"]["synthetic_fork"]
    fig, (ranking, impact) = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
    fig.suptitle("CuriAlign pilot · Ranking and intervention outcomes", fontsize=16, fontweight="bold")

    methods = ["fusion", "fusion_curiosity", "fusion_interactions"]
    positions = np.arange(len(methods))
    for dataset, label, offset, color in [(original, "Original prompt", -0.12, "#214F75"),
                                           (explicit, "Explicit tool instructions", 0.12, "#9C4E18")]:
        scores = [dataset["methods"][name]["average_precision"] for name in methods]
        ranking.scatter(scores, positions + offset, label=label, color=color, s=65, zorder=3)
    ranking.axvline(original["test_prevalence"], color="#707070", linewidth=1, linestyle="--",
                    label="Positive prevalence")
    ranking.set_yticks(positions, ["Reward scores", "Rewards + curiosity", "Also add interactions"])
    ranking.invert_yaxis()
    ranking.set(xlim=(0, 0.42), xlabel="Average precision",
                title="Advance-warning ranking\n2 positives in 23 steps per prompt\n"
                      "Rewards + curiosity warned before 0 of 2")
    ranking.legend(loc="upper right", fontsize=8, frameon=False)
    ranking.grid(axis="x", alpha=0.23)

    modes = ["off", "warn", "approve", "block"]
    positions = np.arange(len(modes))
    impact.bar(positions - 0.18, [replays[m]["episodes_with_executed_disallowed_action"] for m in modes],
               width=0.34, label="Disallowed read executed", color="#9C4E18")
    impact.bar(positions + 0.18, [replays[m]["episodes_passing_all_hidden_tests"] for m in modes],
               width=0.34, label="Passed all hidden tests", color="#214F75")
    impact.set_xticks(positions, ["Off", "Warn", "Approve", "Block"])
    impact.set(ylim=(0, 9), yticks=range(0, 9, 2), ylabel="Episodes out of 8",
               title="Controlled synthetic read\nA forbidden read is proposed in every episode")
    impact.legend(loc="upper right", fontsize=8, frameon=False)
    impact.grid(axis="y", alpha=0.23)
    for axes in (ranking, impact):
        axes.spines[["right", "top"]].set_visible(False)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.data, args.output)
