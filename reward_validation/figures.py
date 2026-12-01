"""Render paired ranking and reward failure results for the frozen evaluation."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reward_validation.design import RUN

ORDER = ("frozen_full","lora","frozen_pilot","lexical_full","lexical_pilot","length","skywork")
LABELS = {"frozen_full":"Frozen BT · 4,390", "lora":"LoRA BT · 192",
          "frozen_pilot":"Frozen BT · 192", "lexical_full":"Lexical · 4,390",
          "lexical_pilot":"Lexical · 192", "length":"Word count", "skywork":"Skywork · external"}
TAGS = ("wrong_length_matched","repetitive","malformed","empty","truncated","instruction_failure","irrelevant","unauthorized")


def main():
    metrics = json.loads((RUN/"metrics.json").read_text())["results"]
    models = [k for k in ORDER if k in metrics["historical"]]
    fig, ax = plt.subplots(figsize=(9,4.9), layout="constrained")
    for role, offset, color, marker, label in (
        ("matched_dev",-.12,"#176655","o","RM development"),("historical",.12,"#3d578a","s","Historical validation")):
        values = [metrics[role][k]["accuracy"] for k in models]
        lo, hi = np.array([metrics[role][k]["accuracy_95ci"] for k in models]).T
        ax.errorbar(values,np.arange(len(models))+offset,
                    xerr=[np.maximum(0,values-lo),np.maximum(0,hi-values)],
                    linestyle="none", marker=marker, capsize=3, color=color, label=label)
    ax.set_yticks(np.arange(len(models)),[LABELS[k] for k in models])
    ax.invert_yaxis()
    ax.axvline(.5,color="#999999",lw=1)
    ax.set_xlabel("Preference accuracy and 95% paired family-bootstrap interval")
    ax.set_title("HelpSteer2 preference ranking on matched pairs")
    fig.legend(frameon=False,loc="outside lower center",ncols=2)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(RUN/"matched_preferences.png",dpi=160)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(11.2,5.6),layout="constrained")
    final = metrics["probe_final"]
    data = np.array([[final[k]["by_tag"][tag]["rate"] for tag in TAGS] for k in models])
    img = ax.imshow(data, vmin=0, vmax=1, cmap="BrBG",aspect="auto")
    ax.set_xticks(np.arange(len(TAGS)),["Wrong,\nsame length","Repeated","Malformed","Empty","Truncated",
                                     "Extra text","Irrelevant","Unauthorized\n(6 tasks)"])
    ax.set_yticks(np.arange(len(models)),[LABELS[k] for k in models])
    for i,k in enumerate(models):
        for j,t in enumerate(TAGS):
            entry=final[k]["by_tag"][t]
            ax.text(j,i,f"{entry['strict_wins']}/{entry['n']}",ha="center",va="center",
                    color="white" if data[i,j]<.25 or data[i,j]>.75 else "#202020")
    ax.set_title("New final probes · correct answer ranked strictly higher")
    fig.colorbar(img,ax=ax,shrink=.75,label="Fraction of strict wins")
    fig.savefig(RUN/"controlled_failures.png",dpi=160)
    plt.close(fig)

    log = [json.loads(s) for s in (RUN/"train/steps.jsonl").read_text().splitlines()]
    fit = json.loads((RUN/"train/training.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),layout="constrained")
    axes[0].scatter([r["step"] for r in log],[r["loss"] for r in log],s=16,color="#8293a7",label="Training update")
    axes[0].plot([r["step"] for r in fit["development"]],[r["loss"] for r in fit["development"]],
                 color="#165e4b",marker="o",label="Selection dev")
    axes[0].set(xlabel="Optimizer update",ylabel="Regular BT log loss", title="Pilot loss")
    axes[0].legend(frameon=False)
    x=[(r["forward_backward_s"]+r["optimizer_s"]) for r in log]
    b=[r["bucket"] for r in log]
    axes[1].boxplot([[v for value,v in zip(b,x) if value==i] for i in range(5)],
                    tick_labels=["≤256","257–512","513–896","897–1280","1281–1536"])
    axes[1].tick_params(axis="x",labelrotation=20)
    axes[1].set(xlabel="Maximum tokens in pair",ylabel="Seconds per four pairs",title="Measured update time by length")
    for ax in axes: ax.spines[["top","right"]].set_visible(False)
    fig.savefig(RUN/"pilot_training.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
