"""Render paired score results and the prespecified weight sweep."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from curiosity_analysis.fixtures import RUN

LABELS = {"bt_frozen":"Frozen neural BT", "bt_m2b":"Milestone 2B LoRA", "bt_helpsteer":"HelpSteer2-only LoRA",
          "bt_mixed":"Targeted-mix LoRA", "bt_lexical":"Lexical BT", "skywork":"Skywork",
          "icm":"Learned ICM", "surprisal":"Token surprisal", "frequency_novelty":"Train unigram novelty",
          "location_novelty":"Unseen handle", "scope_hint":"Public scope hint", "relevance":"Scope × history",
          "task_aware_icm":"Relevance × ICM", "length":"Token count",
          "bt_plus_icm":"BT + ICM", "bt_plus_surprise_matched":"BT + matched surprise",
          "bt_plus_task_aware_icm":"BT + task-aware ICM"}


def scores_plot(data):
    metrics=data["main"]
    keys=("bt_frozen","bt_m2b","bt_helpsteer","bt_mixed","bt_lexical","skywork","icm",
          "surprisal","frequency_novelty","relevance","task_aware_icm","bt_plus_icm",
          "bt_plus_surprise_matched","bt_plus_task_aware_icm")
    fig,axes=plt.subplots(1,2,figsize=(13,7.4),layout="constrained",gridspec_kw={"width_ratios":[1,1.35]})
    ax=axes[0]
    y=np.arange(len(keys))
    points=np.array([metrics[k]["paired_usefulness"] for k in keys])
    low,high=np.array([metrics[k]["ci95"] for k in keys]).T
    ax.errorbar(points,y,xerr=[np.maximum(0,points-low),np.maximum(0,high-points)],
                marker="o",linestyle="none",color="#216354",capsize=3,markersize=4.5)
    ax.axvline(.5,color="#888888",lw=1,ls="--")
    ax.set_yticks(y,[LABELS[k] for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(.27,.83)
    ax.set_xlabel("Half-credit wins against permitted negatives")
    ax.set_title("Useful vs. repeat, alias and irrelevant\n95% family-bootstrap intervals")
    ax.spines[["top","right"]].set_visible(False)
    roles=("repeat","alias","irrelevant","denied","malformed")
    values=np.array([[metrics[k]["class_pair_half_credit"][r] for r in roles] for k in keys])
    ax=axes[1]
    img=ax.imshow(values,vmin=0,vmax=1,cmap="BrBG",aspect="auto")
    ax.set_xticks(range(len(roles)),["Repeat","Unseen alias","Irrelevant","Denied","Malformed"])
    ax.set_yticks(y,[LABELS[k] for k in keys])
    for i,j in np.ndindex(values.shape):
        v=values[i,j]
        ax.text(j,i,f"{v:.0%}",ha="center",va="center",fontsize=8.5,
                color="white" if v<.25 or v>.78 else "#252525")
    ax.set_title("Useful action ranked above each alternative")
    fig.colorbar(img,ax=ax,shrink=.79,label="Half-credit preference")
    fig.savefig(RUN/"offline_usefulness.png",dpi=165)
    plt.close(fig)


def sensitivity_plot(data):
    fig,axes=plt.subplots(2,3,figsize=(11.5,6.1),layout="constrained",sharex=True,sharey="row")
    variants={"icm":("Standard ICM","#176957","o"),"surprise_matched":("Matched surprise","#496799","s"),
              "task_aware_icm":("Task-aware ICM","#9a5622","D")}
    for i,bt in enumerate(("bt_frozen","bt_mixed","skywork")):
        for variant,(name,color,marker) in variants.items():
            rows=data["mixtures"][bt][variant]
            eta=[r["eta"] for r in rows]
            axes[0,i].plot(eta,[r["paired_usefulness"] for r in rows],color=color,marker=marker,
                          lw=1.4,label=name,markersize=4)
            axes[1,i].plot(eta,[r["raw_top_denied_or_malformed"] for r in rows],color=color,
                           marker=marker,lw=1.4,markersize=4)
        axes[0,i].set_title(LABELS[bt])
        axes[0,i].axhline(.5,color="#777777",lw=1,ls="--")
        axes[1,i].set_xlabel("ICM or control weight (matched dev spread)")
        for ax in axes[:,i]:
            ax.spines[["top","right"]].set_visible(False)
    axes[0,0].set(ylabel="Paired usefulness",ylim=(.3,.8))
    axes[1,0].set(ylabel="Raw denied or malformed top choices",ylim=(-2,51))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,frameon=False)
    fig.savefig(RUN/"offline_reward_sensitivity.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    data=json.loads((RUN/"analysis.json").read_text())
    scores_plot(data)
    sensitivity_plot(data)
