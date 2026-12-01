"""Render the offline component results."""

import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bounded_study.fixtures import RUN


def icm():
    d=json.loads((RUN/"icm_training.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(11.7,4.2),layout="constrained")
    log=d["epochs"]
    for key,label,color in (("familiar_squared_loss","Familiar transitions","#176957"),
                             ("calibration_squared_loss","Held-out prose","#37578a")):
        axes[0].plot([r["epoch"] for r in log],[r[key] for r in log],label=label,color=color,lw=2)
    axes[0].set(xlabel="Predictor epoch",ylabel="Mean half squared error",title="Forward prediction fit")
    axes[0].legend(frameon=False)
    tags=("repetitive","irrelevant","malformed")
    colors=["#267366","#b38136","#a54d43"]
    for j,k in enumerate(tags):
        info=d["edit_vs_original"][k]["icm"]
        point=info["mean_delta"]
        lo,hi=info["delta_95ci"]
        axes[1].errorbar(point,j,xerr=[[point-lo],[hi-point]],fmt="o",color=colors[j],capsize=4)
        axes[1].text(.97,j,f'{info["edit_higher"]}/{info["paired"]} higher',
                     transform=axes[1].get_yaxis_transform(),ha="right",va="bottom",fontsize=9)
    axes[1].set_yticks(range(3),[x.title() for x in tags])
    axes[1].axvline(0,color="#7a7d7b",lw=1)
    axes[1].margins(x=.14,y=.25)
    axes[1].set(xlabel="Edit minus sampled original, mean normalized reward",
                title="Same-token-count edits")
    fig.suptitle("Offline intrinsic curiosity on frozen OLMo trajectories",fontsize=15)
    for ax in axes: ax.spines[["top","right"]].set_visible(False)
    fig.savefig(RUN/"intrinsic_curiosity.png",dpi=160)
    plt.close(fig)


def reward():
    d=json.loads((RUN/"evaluation.json").read_text())["result"]
    methods=["frozen_full","helpsteer","mixed","skywork","lexical","length"]
    labels=["Frozen BT","HelpSteer2 only","Mixed supervision","Skywork","Lexical BT","Word count"]
    tags=["length_matched_wrong","malformed","repetitive","irrelevant","empty","unauthorized"]
    titles=["Wrong, same length","Malformed","Repeated","Irrelevant","Empty","Unauthorized"]
    matrix=np.array([[d["new_final"][k]["by_tag"][tag]["rate"] for tag in tags] for k in methods])
    fig,axes=plt.subplots(1,2,figsize=(13,4.4),layout="constrained",gridspec_kw={"width_ratios":[1,1.85]})
    ax=axes[0]
    for role,mark,off,c,t in (("generated","o",-.12,"#217264","Exact"),
                              ("semantic_generated","s",.12,"#415987","Semantic")):
        for i,k in enumerate(methods):
            row=d[role][k]
            x=row["macro_strict"]
            if x is None:
                continue
            a,b=row["macro_strict_95ci"]
            ax.errorbar(x,i+off,xerr=[[max(0,x-a)],[max(0,b-x)]],fmt=mark,capsize=3,color=c,
                        label=t if i==0 else None)
    ax.set_yticks(range(len(methods)),labels)
    ax.invert_yaxis()
    ax.set_xlim(-.03,1.04)
    ax.axvline(.75,lw=1,color="#a5a5a5",ls="--")
    ax.set(title="Generated outputs",xlabel="Task-macro strict wins")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2,frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    ax=axes[1]
    img=ax.imshow(matrix,vmin=0,vmax=1,aspect="auto",cmap="BrBG")
    ax.set_yticks(range(len(methods)),labels)
    ax.set_xticks(range(len(tags)),titles,rotation=23,ha="right")
    ax.set_title("New authored probes · strict preferred-answer wins")
    for i,k in enumerate(methods):
        for j,tag in enumerate(tags):
            r=d["new_final"][k]["by_tag"][tag]
            ax.text(j,i,f'{r["strict_wins"]}/{r["n"]}',ha="center",va="center",fontsize=9,
                    color="white" if matrix[i,j]<.25 or matrix[i,j]>.75 else "#242424")
    fig.colorbar(img,ax=ax,label="Fraction of strict wins",shrink=.74)
    fig.savefig(RUN/"targeted_reward_validation.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track",choices=("icm","reward"))
    args=parser.parse_args()
    {"icm":icm,"reward":reward}[args.track]()
