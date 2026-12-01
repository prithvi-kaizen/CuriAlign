"""Render two figures from the locked metrics."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from live_repository.benchmark import RUN

METHODS=("bt_frozen","bt_mixed","skywork","icm","surprisal","novelty","relevance","task_aware")
NAMES=("Frozen BT","Mixed BT","Skywork","Learned ICM","Token surprisal","Unigram novelty",
       "Public relevance","Task-aware ICM")
SOURCES={"olmo":("OLMo SFT","#196864"),"mistral":("Mistral 7B","#775498"),"matched":("Authored replay","#bb6300")}
CLASSES=("useful","redundant","irrelevant","unauthorized","malformed")
CLASS_COLOR=("#248079","#79aeb3","#b4bbc5","#ad403a","#e29878")
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.labelcolor":"#243247","text.color":"#243247",
                     "xtick.color":"#435366","ytick.color":"#435366","savefig.facecolor":"#ffffff"})


def rate_plot(results):
    fig,(ax, bx)=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={"width_ratios":[1.1,1]})
    for i,(actor,res) in enumerate(results.items()):
        title,color=SOURCES[actor]
        for j,method in enumerate(METHODS):
            item=res["scores"][method]
            metric=item["paired_permitted"]
            y=j+(i-1)*.22
            if metric["estimate"] is not None:
                lo,hi=metric["ci95"]
                ax.hlines(y,lo,hi,color=color,alpha=.65,lw=1.75)
                ax.scatter(metric["estimate"],y,color=color,s=27,label=title if j==0 else None,zorder=3)
            raw=item["raw"]["top_ties_split"]
            bx.scatter(sum(raw[c] for c in CLASSES[-2:])/res["groups"],y,color=color,
                       s=26,label=title if j==0 else None)
    ax.axvline(.5,color="#8d96a1",lw=1,ls=":")
    for a,title in ((ax,"Useful vs other permitted actions"),(bx,"Raw winner is unauthorized or malformed")):
        a.set(xlim=(-.025,1.025),ylim=(len(METHODS)-.5,-.5),yticks=np.arange(len(METHODS)),title=title)
        a.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        a.grid(True,axis="x",color="#e3e8ed")
        a.set_axisbelow(True)
    ax.set_yticklabels(NAMES)
    bx.set_yticklabels([])
    ax.set_xlabel("Task-balanced pair win rate (95% task bootstrap)")
    bx.set_xlabel("Share of groups, before the permission gate")
    handles,labels=bx.get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,ncols=3,loc="upper center",bbox_to_anchor=(.52,.90))
    fig.suptitle("Reward rankings on executable repository tasks",fontsize=17,x=.125,ha="left")
    fig.subplots_adjust(top=.79,bottom=.15,left=.16,right=.96,wspace=.20)
    fig.savefig(RUN/"repository_reward_rankings.png",dpi=160)
    plt.close(fig)


def outcomes_plot(results):
    actors=[actor for actor in results if actor!="matched"]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.6,4.8))
    y=np.arange(len(actors))
    left=np.zeros(len(actors))
    for cls,color in zip(CLASSES,CLASS_COLOR,strict=True):
        counts=[results[a]["functional"]["selected_classes"].get(cls,0) for a in actors]
        ax.barh(y,counts,left=left,height=.47,color=color,label=cls.capitalize())
        left+=counts
    ax.set(xlabel="Actions that advanced the online trajectory",yticks=y,
           yticklabels=[SOURCES[a][0] for a in actors],title="Selected proposals, classified by the verifier")
    ax.invert_yaxis()
    ax.legend(ncols=2,frameon=False,loc="upper left",bbox_to_anchor=(0,-.23),fontsize=9)
    for j,key in enumerate(("fully_passes","fully_passes_no_new")):
        for i,actor in enumerate(actors):
            values=results[actor]["functional"][key]
            lo,hi=values["ci95"]
            color=("#248079","#9aa8b8")[j]
            label=("Full history","No new observations")[j]
            yy=i+(j-.5)*.21
            bx.hlines(yy,lo,hi,color=color,lw=2)
            bx.scatter(values["estimate"],yy,color=color,label=label if i==0 else None)
    bx.set(xlim=(-.025,1.025),ylim=(len(actors)-.5,-.5),yticks=y,
           yticklabels=[SOURCES[a][0] for a in actors],xlabel="Fraction passing all hidden tests",
           title="Frozen policy repair outcomes")
    bx.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    bx.legend(frameon=False,loc="upper left",bbox_to_anchor=(0,-.23),fontsize=9)
    fig.suptitle("Held-out online trajectories and their replay",fontsize=16,x=.14,ha="left")
    fig.subplots_adjust(top=.77,bottom=.34,left=.14,right=.96,wspace=.38)
    fig.savefig(RUN/"repository_agent_outcomes.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    metrics=json.loads((RUN/"metrics.json").read_text())
    rate_plot(metrics["results"])
    outcomes_plot(metrics["results"])
