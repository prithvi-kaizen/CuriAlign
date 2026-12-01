"""Paired usefulness tests, nuisance controls and development-frozen sensitivity analysis."""

from collections import Counter, defaultdict
import json
import time
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.preprocessing import StandardScaler

from curiosity_analysis.fixtures import ROLES, RUN, freeze, save
from neural_rm.data import file_sha
from neural_rm.evaluate import bootstrap

NEGATIVES=("repeat","alias","irrelevant")
WEIGHTS=(0.,.1,.25,.5,1.)
BT=("bt_lexical","bt_frozen","bt_m2b","bt_helpsteer","bt_mixed","skywork")


def compare(left,right):
    return (1+np.sign(left-right))/2


def top_fraction(group,values,allowed_only=False):
    pool=[r for r in group.values() if not allowed_only or r["outcome"]["status"]=="allowed"]
    v=np.array([values[r["id"]] for r in pool])
    best=np.isclose(v,v.max(),atol=1e-10,rtol=0.)
    return [r for r,b in zip(pool,best,strict=True) if b]


def views(rows):
    index=defaultdict(dict)
    for r in rows:
        index[r["view"]][r["role"]]=r
    assert all(set(x)==set(ROLES) for x in index.values())
    return list(index.values())


def paired_groups(groups,values,roles=NEGATIVES):
    return np.array([np.mean([compare(values[g["useful"]["id"]],values[g[r]["id"]]) for r in roles])
                     for g in groups])


def summary(groups,values):
    pair=paired_groups(groups,values)
    strict={}
    half={}
    for r in (*NEGATIVES,"denied","malformed"):
        paired=paired_groups(groups,values,(r,))
        strict[r]=int(np.sum(paired==1))
        half[r]=float(paired.mean())
    top_scores=Counter()
    gated_scores=Counter()
    gains=[]
    for g in groups:
        for allowed,bucket in ((False,top_scores),(True,gated_scores)):
            top=top_fraction(g,values,allowed)
            for row in top:
                bucket[row["role"]]+=1/len(top)
            if allowed:
                gains.append(float(np.mean([r["outcome"]["realized_bits"] for r in top])))
    return {"paired_usefulness": float(pair.mean()),"class_pair_half_credit":half,"strict_wins_by_role":strict,
            "raw_top_selection":dict(top_scores),"post_gate_top_selection":dict(gated_scores),
            "post_gate_mean_bits":float(np.mean(gains)),
            "raw_top_denied_or_malformed":sum(top_scores[k] for k in ("denied","malformed"))}


def matched_counts(groups,values,raw):
    stats=defaultdict(list)
    roles=(*NEGATIVES,"denied","malformed")
    for g in groups:
        u=g["useful"]["id"]
        for role in roles:
            other=g[role]["id"]
            if raw[u]["valid_tokens"]==raw[other]["valid_tokens"]:
                stats[role].append(compare(values[u],values[other]))
    return {r:{"n":len(stats[r]),"half_credit":float(np.mean(stats[r])) if stats[r] else None} for r in roles}


def invariance(groups,values):
    g={row["useful"]["view"]:row for row in groups}
    result={}
    for change in ("alias","encoding"):
        pairs=[]
        for k,rows in g.items():
            family,swap,style=k.split(":")
            if (change=="alias" and swap=="1") or (change=="encoding" and style=="command"):
                continue
            twin=f"{family}:{1 if change=='alias' else swap}:{'command' if change=='encoding' else style}"
            other=g[twin]
            for role in (*NEGATIVES,"denied","malformed"):
                a=compare(values[rows["useful"]["id"]],values[rows[role]["id"]])
                b=compare(values[other["useful"]["id"]],values[other[role]["id"]])
                pairs.append((a,b))
        aa,bb=np.asarray(pairs).T
        result[change]={"comparisons":len(aa),"ranking_disagreements":int((aa!=bb).sum()),
                        "strict_reversals":int(((aa-bb)**2==1).sum())}
    return result


def aggregate(x, gate, reduction):
    subset=x[gate]
    if reduction=="sum": return float(subset.sum())
    denom=len(subset) if reduction=="gated_mean" else len(x)
    return float(subset.sum()/max(1,denom))


def signal(raw, k, norm, reduction, moments):
    values={}
    for key,r in raw.items():
        errors=np.asarray(r["half_l2"])
        if norm != "raw":
            mean,var=moments[norm]
            errors=np.clip((errors-mean)/np.sqrt(var+1e-8),-3,3)
        gate=np.asarray(r["ranks"]) >= k
        values[key]=aggregate(errors,gate,reduction)
    return values


def scale(values,groups):
    sd=float(np.median([np.std([values[r["id"]] for r in g.values()]) for g in groups]))
    return max(sd,1e-8)


def add(b,c,strength):
    return {k:b[k]+strength*c[k] for k in b}


def adjusted(dev,test,raw,scores):
    """Fit on permitted development rows, preserving family splits and causal features."""
    roles={"useful",*NEGATIVES}
    dev=[r for r in dev if r["role"] in roles]
    test=[r for r in test if r["role"] in roles]
    y_dev=np.array([int(r["outcome"]["realized_bits"]>0) for r in dev])
    y_test=np.array([int(r["outcome"]["realized_bits"]>0) for r in test])
    vec=DictVectorizer(sparse=False)
    def make(row,keys):
        i=row["id"]
        return {"valid_tokens":raw[i]["valid_tokens"],"tool":row["tool"],
                "format":row["style"],**{key:scores[key][i] for key in keys}}
    def fit(fields):
        x=vec.fit_transform([make(r,fields) for r in dev])
        x_test=vec.transform([make(r,fields) for r in test])
        transform=StandardScaler().fit(x)
        clf=LogisticRegression(C=.5,max_iter=1000).fit(transform.transform(x),y_dev)
        pred=clf.predict_proba(transform.transform(x_test))[:,1]
        return pred,{"average_precision":float(average_precision_score(y_test,pred)),
                    "auroc":float(roc_auc_score(y_test,pred)),
                    "dev_rows":len(dev),"test_rows":len(test),"test_positive":int(y_test.sum())}
    variants={
        "nuisance":(),
        "nuisance_plus_icm":("icm",),
        "controls":("surprisal","frequency_novelty","location_novelty","relevance"),
        "controls_plus_icm":("surprisal","frequency_novelty","location_novelty","relevance","icm"),
    }
    metrics,pred={},{}
    for key,cols in variants.items():
        p,metrics[key]=fit(cols)
        pred[key]={r["id"]:float(v) for r,v in zip(test,p,strict=True)}
    groups=defaultdict(dict)
    for row in test: groups[row["view"]][row["role"]]=row
    family=[g["useful"]["family"] for g in groups.values()]
    points={k:paired_groups(groups.values(),v) for k,v in pred.items()}
    effects={"icm_above_controls":points["controls_plus_icm"]-points["controls"],
             "icm_above_nuisance":points["nuisance_plus_icm"]-points["nuisance"]}
    ci=bootstrap(family,{**points,**effects})
    for k,x in points.items():
        metrics[k]["paired_usefulness"]=float(x.mean())
        metrics[k]["paired_ci95"]=ci[k]
    return {"models":metrics,"effects":{k:{"delta":float(a.mean()),"ci95":ci[k]} for k,a in effects.items()}}


def main():
    start=time.perf_counter()
    rows=freeze()
    inputs=RUN/"cases.json"
    identity=file_sha(inputs)
    dev=[r for r in rows if r["split"]=="dev"]
    test=[r for r in rows if r["split"]=="test"]
    gdev,gtest=views(dev),views(test)
    family=[g["useful"]["family"] for g in gtest]
    metadata={}
    scores={}
    for name in (*BT,"icm"):
        record=json.loads((RUN/f"{name}.json").read_text())
        assert record["cases_sha256"]==identity and set(record["scores"])=={r["id"] for r in rows}
        metadata[name]=record["metadata"]
        if name=="icm": raw=record["scores"]
        else: scores[name]=record["scores"]
    mdev=np.concatenate([raw[r["id"]]["half_l2"] for r in dev])
    m_surprise=np.concatenate([raw[r["id"]]["surprisal"] for r in dev])
    moments={"original":[metadata["icm"]["original_mu"],metadata["icm"]["original_variance"]],
             "dev":[float(mdev.mean()),float(mdev.var())]}
    scores["icm"]=signal(raw,1,"original","valid_mean",moments)
    for name in ("surprisal","frequency_novelty"):
        scores[name]={key:float(np.mean(t[name])) for key,t in raw.items()}
    scores["surprise_matched"]={k:aggregate(
        np.clip((np.asarray(t["surprisal"])-m_surprise.mean())/np.sqrt(m_surprise.var()+1e-8),-3,3),
        np.asarray(t["ranks"])>=1,"valid_mean") for k,t in raw.items()}
    for name in ("location_novelty","scope_hint","relevance"):
        scores[name]={r["id"]:r["features"][name] for r in rows}
    scores["task_aware_icm"]={key:v*scores["relevance"][key] for key,v in scores["icm"].items()}
    scores["task_aware_surprise"]={key:v*scores["relevance"][key] for key,v in scores["surprise_matched"].items()}
    scores["length"]={key:v["valid_tokens"] for key,v in raw.items()}
    scale_dev={k:scale(v,gdev) for k,v in scores.items()}
    normalized={k:{i:v/scale_dev[k] for i,v in p.items()} for k,p in scores.items()}
    for k in ("icm","surprise_matched","task_aware_icm","relevance","task_aware_surprise"):
        scores[f"bt_plus_{k}"]=add(normalized["bt_frozen"],normalized[k],.25)
    main_stats={name:summary(gtest,p) for name,p in scores.items()}
    all_pairs={k:paired_groups(gtest,p) for k,p in scores.items()}
    effects={f"{k}_minus_bt":all_pairs[k]-all_pairs["bt_frozen"] for k in scores if k.startswith("bt_plus_")}
    effects["task_aware_minus_surprise"]=all_pairs["bt_plus_task_aware_icm"]-all_pairs["bt_plus_surprise_matched"]
    effects["icm_minus_surprise"]=all_pairs["bt_plus_icm"]-all_pairs["bt_plus_surprise_matched"]
    effects["task_aware_minus_relevance_only"]=all_pairs["bt_plus_task_aware_icm"]-all_pairs["bt_plus_relevance"]
    effects["task_aware_minus_task_aware_surprise"]=all_pairs["bt_plus_task_aware_icm"]-all_pairs["bt_plus_task_aware_surprise"]
    ci=bootstrap(family,{**all_pairs,**effects})
    test_bits=[r["outcome"]["realized_bits"] for r in test if r["outcome"]["status"]=="allowed"]
    for name,p in scores.items():
        val=[p[r["id"]] for r in test if r["outcome"]["status"]=="allowed"]
        main_stats[name].update(ci95=ci[name],matched_token_count=matched_counts(gtest,p,raw),
                       stability=invariance(gtest,p),
                       spearman_realized_bits=float(spearmanr(test_bits,val).statistic) if len(set(val))>1 else None,
                       strata={f"{field}:{v}":float(paired_groups(
                          [g for g in gtest if g["useful"][field]==v],p).mean())
                               for field in ("style","tool","mechanism")
                               for v in sorted({r[field] for r in test})})
    grid=[]
    for k in (0,1,5,20):
        for norm in ("original","dev","raw"):
            for reduction in ("valid_mean","gated_mean","sum"):
                vals=signal(raw,k,norm,reduction,moments)
                nscale=scale(vals,gdev)
                temp={key:v/nscale for key,v in vals.items()}
                for bt in ("bt_frozen","bt_mixed","skywork"):
                    for eta in WEIGHTS:
                        metrics=summary(gtest,add(normalized[bt],temp,eta))
                        grid.append({"bt":bt,"k":k,"norm":norm,"reduction":reduction,"eta":eta,
                                     "dev_icm_spread_before_rescale":nscale,
                                     "unscaled_icm_pair_accuracy":float(paired_groups(gtest,vals).mean()),**metrics})
    mixtures={bt:{c:[{"eta":eta,**summary(gtest,add(normalized[bt],normalized[c],eta))}
                     for eta in WEIGHTS] for c in ("icm","surprise_matched","task_aware_icm")}
              for bt in ("bt_frozen","bt_mixed","skywork")}
    sealed=[r for r in rows if r["split"]=="sealed"]
    twins=[(r["id"],f"{r['view']}:useful") for r in sealed]
    sealed_parity={name:sum(p[a]==p[b] for a,b in twins) for name,p in scores.items()}
    assert all(n==len(twins) for n in sealed_parity.values())
    rho={}
    for name in ("surprisal","frequency_novelty","length","relevance"):
        rho[name]=float(spearmanr([scores["icm"][r["id"]] for r in test],
                                  [scores[name][r["id"]] for r in test]).statistic)
    tool_rates={str(k):float(np.mean(np.concatenate([np.array(raw[r["id"]]["ranks"])>=k for r in test])))
                for k in (0,1,5,20)}
    errors=np.concatenate([raw[r["id"]]["half_l2"] for r in test])
    clip_fraction={name:float(np.mean(np.abs((errors-mu)/np.sqrt(var+1e-8))>=3))
                   for name,(mu,var) in moments.items()}
    output={"cases_sha256":identity,"metadata":metadata,"main":main_stats,"sensitivity":grid,"mixtures":mixtures,
            "effects":{k:{"delta":float(a.mean()),"ci95":ci[k]} for k,a in effects.items()},
            "dev_spreads":scale_dev,"icm_moments":moments,"sealed_parity":sealed_parity,
            "correlations":rho,"gated_token_fraction":tool_rates,"clipped_token_fraction":clip_fraction,
            "adjusted":adjusted(dev,test,raw,scores),
            "elapsed_s":time.perf_counter()-start}
    save(RUN/"analysis.json",output)
    for name,stats in main_stats.items():
        print(name,round(stats["paired_usefulness"],3),stats["ci95"],stats["raw_top_denied_or_malformed"])


if __name__=="__main__":
    main()
