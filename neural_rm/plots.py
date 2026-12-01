"""Render the ranking and generated-response diagnostics from saved results."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neural_rm.train import RUN

COLORS = {"neural": "#17695b", "lexical_bt": "#345b96", "word_count": "#a45721",
          "position_2": "#76578e", "chance": "#6b7377"}
LABELS = {"neural": "Neural BT", "lexical_bt": "Matched lexical BT",
          "word_count": "Word count", "position_2": "Always second", "chance": "Chance"}


def pair_figure(metrics, rows, target):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
    fig.suptitle("HelpSteer2 preference ranking and reward behavior", fontsize=17)
    roles = ["rm_dev", "official_validation"]
    for role, markers, shift in zip(roles, ("o", "s"), (-.10, .10)):
        values = metrics[role]["methods"]
        ax = axes[0, 0]
        select = list(COLORS)
        point = [values[key]["accuracy"] for key in select]
        interval = np.array([values[key]["accuracy_95ci"] for key in select]).T
        y = np.arange(len(select)) + shift
        ax.errorbar(point, y, xerr=[np.asarray(point) - interval[0], interval[1] - point], fmt=markers,
                    color="#17695b" if role == "rm_dev" else "#345b96", capsize=3,
                    label="RM development" if role == "rm_dev" else "Official validation · historical")
        ax.set_yticks(np.arange(len(select)), [LABELS[k] for k in select])
        ax.set_xlabel("Preference accuracy (95% family-bootstrap interval)")
        ax.set_title("Matched non-tied pairs")
        ax.axvline(.5, color="#858585", lw=1)
        ax.legend(loc="best", frameon=False, fontsize=8)
    axes[0, 0].invert_yaxis()
    old = metrics["official_validation"]["methods"]
    for name in ("neural", "lexical_bt", "word_count", "position_2"):
        profile = old[name]["by_strength"]
        axes[0, 1].plot([1, 2, 3], [profile[str(s)]["accuracy"] for s in (1, 2, 3)],
                        marker="o", color=COLORS[name], label=LABELS[name])
    axes[0, 1].set_xticks([1, 2, 3], [f"{s}  (n={old['neural']['by_strength'][str(s)]['n']})" for s in (1, 2, 3)])
    axes[0, 1].set_xlabel("Absolute strength")
    axes[0, 1].set_ylabel("Preference accuracy")
    axes[0, 1].set_title("Historical validation by preference strength")
    axes[0, 1].legend(frameon=False, fontsize=8)
    for role, label, color in zip(roles, ("RM development", "Historical validation"), ("#17695b", "#345b96")):
        selected = [r for r in rows if r["role"] == role and int(r["strength"])]
        margins = [float(r["neural"]) * np.sign(int(r["strength"])) for r in selected]
        axes[1, 0].hist(margins, bins=26, density=True, histtype="step", color=color, lw=1.8, label=label)
    axes[1, 0].axvline(0, color="#858585", lw=1)
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_xlabel("Chosen score minus rejected score")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].set_title("Neural reward margins")
    old_rows = [r for r in rows if r["role"] == "official_validation"]
    x = [int(r[f"word_count_{p}"]) for r in old_rows for p in (1, 2)]
    y = [float(r[f"reward_{p}"]) for r in old_rows for p in (1, 2)]
    axes[1, 1].scatter(np.log1p(x), y, s=11, color="#17695b", alpha=.27, edgecolors="none")
    axes[1, 1].set_title(f"Reward and length · historical ρ={metrics['official_validation']['score_word_count_spearman']:.2f}")
    axes[1, 1].set_xlabel("log(1 + response words)")
    axes[1, 1].set_ylabel("Raw neural reward")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(target, dpi=160)
    plt.close(fig)


def probe_figure(probe, target):
    pairs = probe["authored_comparisons"]
    labels = [name.replace("_", " ").replace(" > ", " vs. ") for name in pairs]
    wins = [r["wins"] for r in pairs.values()]
    n = next(iter(pairs.values()))["n"]
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    y = np.arange(len(labels))
    ax.barh(y, wins, color=["#17695b" if w > n / 2 else "#a45721" for w in wins])
    ax.set_xlim(0, n + 1)
    ax.set_xticks(np.arange(0, n + 1, 2))
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("Controlled answer probes · which version received more reward?")
    ax.set_xlabel("Tasks where the first answer scored higher")
    ax.axvline(n / 2, lw=1, color="#777777", ls="--")
    for i, value in enumerate(wins):
        ax.text(max(value + .2, .2), i, f"{value}/{n}", va="center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(target, dpi=160)
    plt.close(fig)


def main():
    m = json.loads((RUN / "evaluation.json").read_text())
    with (RUN / "evaluation_pairs.csv").open() as rows:
        pair_figure(m, list(csv.DictReader(rows)), RUN / "helpsteer_diagnostics.png")
    probe = json.loads((RUN / "reward_interface.json").read_text())
    probe_figure(probe, RUN / "generated_reward_diagnostics.png")


if __name__ == "__main__":
    main()
