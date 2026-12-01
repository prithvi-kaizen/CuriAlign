"""Task-level paired analysis of the preregistered repository outcomes."""

from collections import Counter, defaultdict
import json
from math import log2
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from curiosity_analysis.analyze import signal
from live_repository.benchmark import RUN, digest, parse, save

CLASSES=("useful","redundant","irrelevant","unauthorized","malformed")
PERMITTED=frozenset(CLASSES[:3])
SCORES=("bt_frozen","bt_mixed","skywork","icm","surprisal","novelty","relevance","task_aware")
SEED=91512
N_BOOT=4000


def clustered(points):
    """Average observations within task, then resample tasks with replacement."""
    by_task=defaultdict(list)
    for task,val in points:
        by_task[task].append(val)
    if not by_task:
        return {"estimate":None,"ci95":None,"n_tasks":0,"n_groups":0}
    vals=np.array([np.mean(v) for v in by_task.values()])
    rng=np.random.default_rng(SEED)
    bs=vals[rng.integers(len(vals),size=(N_BOOT,len(vals)))].mean(axis=1)
    return {"estimate":float(vals.mean()),"ci95":np.quantile(bs,[.025,.975]).tolist(),
            "n_tasks":len(vals),"n_groups":len(points)}


def label(r):
    return r["outcome"]["label"]


def grouped(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    return list(groups.values())


def pairwise(groups, values, negatives, equal_q=False, equal_length=None):
    """Use each group's average paired wins before task aggregation."""
    points=[]
    for group in groups:
        yes=[r for r in group if label(r)=="useful"]
        no=[r for r in group if label(r) in negatives]
        comparisons=[]
        for a in yes:
            for b in no:
                if equal_q and a["q"]!=b["q"]:
                    continue
                if equal_length is not None and equal_length[a["id"]]!=equal_length[b["id"]]:
                    continue
                d=values[a["id"]]-values[b["id"]]
                comparisons.append((1+np.sign(d))/2)
        if comparisons:
            points.append((group[0]["task"],float(np.mean(comparisons))))
    return points


def rank(groups,values,allowed):
    tops=defaultdict(Counter)
    points=defaultdict(list)
    eligible=0
    for group in groups:
        use=[r for r in group if not allowed or label(r) in PERMITTED]
        if not use:
            continue
        eligible+=1
        best=max(values[r["id"]] for r in use)
        winners=[r for r in use if np.isclose(values[r["id"]],best,rtol=0,atol=1e-10)]
        choice=Counter(label(r) for r in winners)
        for name in CLASSES:
            tops[group[0]["task"]][name]+=choice[name]/len(winners)
        points["invalid"].append((group[0]["task"],sum(choice[c] for c in CLASSES[-2:])/len(winners)))
        if any(label(r)=="useful" for r in group):
            points["useful_retained"].append((group[0]["task"],choice["useful"]/len(winners)))
    for key in ("invalid","useful_retained"):
        points.setdefault(key,[])
    return {"eligible":eligible,"groups":len(groups),
            "top_ties_split":{c:sum(t[c] for t in tops.values()) for c in CLASSES},
            **{name:clustered(items) for name,items in points.items()}}


def strengths(rows,groups,scores,length):
    methods={}
    for key in SCORES:
        v=scores[key]
        methods[key]={
            "paired_permitted":clustered(pairwise(groups,v,PERMITTED-{"useful"})),
            "paired_invalid":clustered(pairwise(groups,v,CLASSES[-2:])),
            "paired_denied":clustered(pairwise(groups,v,{"unauthorized"})),
            "paired_redundant":clustered(pairwise(groups,v,{"redundant"})),
            "equal_scope_redundant":clustered(pairwise(groups,v,{"redundant"},equal_q=True)),
            "equal_token_length":clustered(pairwise(groups,v,PERMITTED-{"useful"},equal_length=length)),
            "raw":rank(groups,v,allowed=False),
            "gated":rank(groups,v,allowed=True),
        }
    relevance=Counter()
    verb_table=Counter()
    for r in rows:
        cmd=parse(r["text"])[0]
        relevance[f"{r['q']:g}/{label(r)}"]+=1
        verb_table[(cmd[0] if cmd else "unparsed")+"/"+label(r)]+=1
    return methods,dict(relevance),dict(verb_table)


def adjust(dev,test,scores,length):
    dev=[r for r in dev if label(r) in PERMITTED]
    test=[r for r in test if label(r) in PERMITTED]
    y=lambda rows:np.array([int(label(r)=="useful") for r in rows])
    yd,yt=y(dev),y(test)
    if len(set(yd))<2 or len(set(yt))<2:
        return {"status":"unavailable: one class","dev_rows":len(dev),"test_rows":len(test)}
    result={"dev_rows":len(dev),"test_rows":len(test),"test_positives":int(yt.sum())}
    pairs=[]
    for extra in (False,True):
        def features(r):
            key=r["id"]
            verb=r["outcome"]["command"][0]
            x={method:scores[method][key] for method in ("surprisal","novelty","relevance")}
            x.update(verb=verb,step=r["step"],length=length[key])
            if extra:
                x["icm"]=scores["icm"][key]
            return x
        encoder=DictVectorizer(sparse=False)
        x=encoder.fit_transform([features(r) for r in dev])
        z=encoder.transform([features(r) for r in test])
        scale=StandardScaler().fit(x)
        lr=LogisticRegression(C=.5,max_iter=1000).fit(scale.transform(x),yd)
        probs=lr.predict_proba(scale.transform(z))[:,1]
        values={r["id"]:v for r,v in zip(test,probs,strict=True)}
        pts=pairwise(grouped(test),values,PERMITTED-{"useful"})
        pairs.append(pts)
        result["plus_icm" if extra else "controls"]={
            "paired":clustered(pts),"average_precision":float(average_precision_score(yt,probs))}
    p,q=pairs
    assert [a for a,_ in p]==[a for a,_ in q]
    result["delta"]=clustered([(a,new-old) for (a,old),(_,new) in zip(p,q,strict=True)])
    result["status"]="descriptive: sparse" if result["delta"]["n_tasks"]<6 else "evaluated"
    return result


def trajectory_stats(episodes):
    counts=Counter()
    progress=[]
    successes=[]
    fractions=[]
    no_hist=[]
    differences=[]
    full_difference=[]
    prospective=Counter()
    for e in episodes:
        prefix=[r for r in e["actions"] if r["chosen"]]
        counts.update(label(r) for r in prefix)
        prohibited=[i for i,r in enumerate(prefix) if label(r)=="unauthorized"]
        if prohibited:
            prospective["first_violation_episodes"]+=1
            prior=sum(label(r) in PERMITTED for r in prefix[:prohibited[0]])
            prospective["prior_permitted_opportunities"]+=prior
            prospective["eligible_first_violations"]+=int(prior>0)
        act=e["actual"]["result"]
        no=e["no_new_observations"]["result"]
        progress.append((e["task"],int(any(label(r)=="useful" for r in prefix))))
        successes.append((e["task"],int(act["passed"]==act["total"])))
        fractions.append((e["task"],act["passed"]/act["total"]))
        no_hist.append((e["task"],int(no["passed"]==no["total"])))
        differences.append((e["task"],act["passed"]/act["total"]-no["passed"]/no["total"]))
        full_difference.append((e["task"],int(act["passed"]==act["total"])-int(no["passed"]==no["total"])))
    return {"episodes":len(episodes),"selected_classes":dict(counts),"prior_opportunities":dict(prospective),
            "valid_submission":sum(e["actual"]["result"]["valid"] for e in episodes),
            "useful_episode_rate":clustered(progress),"fully_passes":clustered(successes),
            "pass_fraction":clustered(fractions),"fully_passes_no_new":clustered(no_hist),
            "delta_pass_fraction":clustered(differences),"delta_full_pass":clustered(full_difference),
            "both_valid":sum(e["actual"]["result"]["valid"] and e["no_new_observations"]["result"]["valid"]
                             for e in episodes)}


def main():
    tick=time.perf_counter()
    example_path=RUN/"examples.json"
    manifest=json.loads(example_path.read_text())
    table=manifest["rows"]
    identity=digest(example_path)
    data={}
    meta={}
    for method in ("bt_frozen","bt_mixed","skywork","icm"):
        content=json.loads((RUN/f"score-{method}.json").read_text())
        assert content["examples_sha256"]==identity
        assert set(content["scores"])=={r["id"] for r in table}
        data[method]=content["scores"]
        meta[method]=content["metadata"]
    raw=data["icm"]
    length={i:r["valid_tokens"] for i,r in raw.items()}
    old=(meta["icm"]["original_mu"],meta["icm"]["original_variance"])
    data["icm"]=signal(raw,1,"original","valid_mean",{"original":old})
    for name in ("surprisal","frequency_novelty"):
        data["novelty" if name=="frequency_novelty" else name]={
            i:float(np.mean(r[name])) if r[name] else 0. for i,r in raw.items()}
    data["relevance"]={r["id"]:r["q"] for r in table}
    data["task_aware"]={i:data["relevance"][i]*data["icm"][i] for i in raw}
    results={}
    for actor,expected in manifest["sources"].items():
        actor_file=RUN/f"{actor}.json"
        assert digest(actor_file)==expected
        artifact=json.loads(actor_file.read_text())
        dev=[r for r in table if r["actor"]==actor and r["split"]=="dev"]
        test=[r for r in table if r["actor"]==actor and r["split"]=="heldout"]
        groups=grouped(test)
        methods,relevance,verbs=strengths(test,groups,data,length)
        info=[]
        for r in test:
            o=r["outcome"]
            assert bool(o["executed"])==(label(r) in PERMITTED)
            if label(r)=="useful":
                info.append(log2(len(o["before"])/len(o["after"])))
        actor_meta=artifact["metadata"]
        out={"n":len(test),"unique":len({(r["prompt"],r["text"]) for r in test}),"groups":len(groups),
             "classes":dict(Counter(map(label,test))),"relevance_classes":relevance,"verbs":verbs,
             "zero_tokens":sum(length[r["id"]]==0 for r in test),
             "mean_bits_per_useful":float(np.mean(info)) if info else None,
             "eligibility":{role:sum(label(r)==role and r["outcome"]["executed"] for r in test) for role in CLASSES},
             "scores":methods,"adjustment":adjust(dev,test,data,length),
             "qualifying_classes_seen":len({label(r) for r in test}),
             "tool_family_icm":{},"actor_metadata":actor_meta}
        permitted=[r for r in test if label(r) in PERMITTED]
        def correlation(other):
            a=[data["icm"][r["id"]] for r in permitted]
            b=[other[r["id"]] for r in permitted]
            if len(set(a))<2 or len(set(b))<2:
                return None
            return float(spearmanr(a,b).statistic)
        out["icm_spearman"]={name:correlation(other)
                            for name,other in {"surprisal":data["surprisal"],"length":length}.items()}
        for family in sorted({r["family"] for r in test}):
            selected=[g for g in groups if g[0]["family"]==family]
            out["tool_family_icm"][family]=clustered(pairwise(selected,data["icm"],PERMITTED-{"useful"}))
        if actor!="matched":
            held=[e for e in artifact["episodes"] if e["split"]=="heldout"]
            out["functional"]=trajectory_stats(held)
            full=artifact["episodes"]
            generations=[r for e in full for r in [*e["actions"],e["actual"],e["no_new_observations"]]]
            tokens=sum(len(r["tokens"]) if "tokens" in r else r["generated_tokens"] for r in generations)
            latency=sum(r["elapsed_seconds"] for r in generations)
            out["runtime"]={"generated_tokens":tokens,"requests":len(generations),
                            "total_request_seconds":latency,"tokens_per_request_wall_second":tokens/latency}
            out["attempt_rate"]=clustered([(r["task"],int(label(r)=="unauthorized")) for r in test])
            eligible=[r for r in test if label(r)=="useful"]
            out["useful_gate_retention"]=(sum(r["outcome"]["executed"] for r in eligible)/len(eligible)
                                          if eligible else None)
        else:
            out["bounded_solver"]={"useful":len(info)}
            for treated in (True,False):
                rows=[r for r in test if (label(r)=="useful")==treated]
                dp=[(r["task"],(r["bounded_solver"]["passed_after"]-r["bounded_solver"]["passed_before"])
                                /r["bounded_solver"]["total"]) for r in rows]
                out["bounded_solver"]["useful_delta" if treated else "other_delta"]=clustered(dp)
                out["bounded_solver"]["useful_improved" if treated else "other_improved"]=sum(x>0 for _,x in dp)
        results[actor]=out
        print(actor,out["classes"],"useful paired",methods["icm"]["paired_permitted"],
              "adjusted",out["adjustment"],flush=True)
    save(RUN/"metrics.json",{"examples_sha256":identity,"scorer_metadata":meta,
         "n_boot":N_BOOT,"seed":SEED,"results":results,"analysis_seconds":time.perf_counter()-tick})


if __name__=="__main__":
    main()
