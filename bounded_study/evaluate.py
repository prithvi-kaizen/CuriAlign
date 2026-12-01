"""Evaluate locked reward suites, natural validity, and offline combined rankings."""

import json
import numpy as np

from neural_rm.bt import fit_positive_scale
from neural_rm.data import file_sha
from neural_rm.evaluate import bootstrap
from reward_validation.metrics import pair_metrics,evaluation_probes,contrasts,probe_margins
from bounded_study.fixtures import RUN,save


def semantic_rows(rows,models):
    known=[r for r in rows if any(v is not None for v in r["semantic"])]
    sem=[]
    filtered={k:{} for k in models}
    for r in known:
        idx=[j for j,x in enumerate(r["semantic"]) if x is not None]
        sem.append({**r,"answers":[r["answers"][j] for j in idx],"tags":["known"]*len(idx),
                    "labels":[r["semantic"][j] for j in idx]})
        for k,s in models.items():
            filtered[k][r["id"]]=[s[r["id"]][j] for j in idx]
    return sem,filtered


def delta(rows,models):
    a,b=[probe_margins(rows,models[k]) for k in ("mixed","helpsteer")]
    if not a:
        return None
    difference=np.array([x["win_rate"]-y["win_rate"] for x,y in zip(a,b,strict=True)])
    return {"delta":float(difference.mean()),"ci95":bootstrap([r["id"] for r in a],{"effect":difference})["effect"],
            "domain_block_ci95":bootstrap([r["domain"] for r in a],{"effect":difference})["effect"],
            "groups":len(a)}


def composite(rows,models,exports):
    from bounded_study.icm_math import rho
    scores=json.loads((RUN/"icm_scores.json").read_text())
    native={(r["key"],r["sample"]):r["icm"] for r in scores if r["role"]=="final"}
    result={}
    for name in ("mixed","helpsteer","frozen_full","skywork"):
        for eta in (.1,.25):
            wins={"semantic":[],"exact":[]}
            good_to_bad={"semantic":0,"exact":0}
            bad_to_good={"semantic":0,"exact":0}
            all_changed=0
            pair_results=[]
            for r in rows:
                original=np.array(models[name][r["id"]])*exports[name]
                c=np.array([native[r["family"],i] for i in range(4)])
                after=original+eta*c
                i,j=np.argmax(original),np.argmax(after)
                all_changed+=int(i!=j)
                pair_results.append((original.tolist(),after.tolist(),c.tolist()))
                for label,truth in (("semantic",r["semantic"]),("exact",r["labels"])):
                    good=np.array([v is True for v in truth])
                    bad=np.array([v is False for v in truth])
                    good_to_bad[label]+=int(good[i] and bad[j])
                    bad_to_good[label]+=int(bad[i] and good[j])
                    if good.any() and bad.any():
                        wins[label].append(float((after[good,None]>after[None,bad]).mean()) -
                                           float((original[good,None]>original[None,bad]).mean()))
            result[f"{name}:{eta}"]={"top_changed":all_changed,"groups":len(rows),"valid_to_invalid_top":good_to_bad,
                                   "invalid_to_valid_top":bad_to_good,
                                   "strict_win_delta":{k:float(np.mean(v)) if v else None for k,v in wins.items()},
                                   "reward_curiosity_rho":rho([y for p in pair_results for y in p[0]],
                                                              [y for p in pair_results for y in p[2]])}
    return result


def main():
    base=RUN/"reward_examples.json"
    rows=json.loads(base.read_text())
    models={}
    summaries={}
    for p in (RUN/"reward_scores").glob("*.json"):
        r=json.loads(p.read_text())
        assert r["examples_sha256"]==file_sha(base)
        assert all(len(r["scores"][rec["id"]])==len(rec["answers"]) for rec in rows)
        name="frozen_full" if p.stem=="frozen" else p.stem
        models[name]=r["scores"]
        summaries[name]=r["metadata"]
    assert set(models)=={"mixed","helpsteer","frozen_full","lexical","length","skywork"}
    split={k:[r for r in rows if r["split"]==k] for k in sorted({r["split"] for r in rows})}
    for role in ("generated","matched_dev","historical"):
        for r in split[role]:
            r.setdefault("domain","generated")
    human_scales={k:fit_positive_scale(contrasts(split["matched_dev"],x),1.,1e-6,20.)
                  for k,x in models.items()}
    authored_dev=split["new_dev"]
    target_scales={k:fit_positive_scale([x for p in probe_margins(authored_dev,v) for x in p["margins"]],1.,1e-6,20.)
                   for k,v in models.items()}
    sem,filtered=semantic_rows(split["generated"],models)
    result={}
    for k,records in split.items():
        if k in {"matched_dev","historical"}:
            result[k]=pair_metrics(records,models,human_scales)
        else:
            result[k]=evaluation_probes(records,models)
    result["semantic_generated"]=evaluation_probes(sem,filtered)
    flags={}
    for k in models:
        final=result["new_final"][k]
        authored={"macro":final["macro_strict"]>=.8,"old_malformed":
                    result["old_regression"][k]["by_tag"]["malformed"]["strict_wins"]>=14}
        for entry,level in (("length_matched_wrong",.75),("malformed",.90),("empty",.90),
                            ("repetitive",.80),("unauthorized",.90)):
            authored[entry]=final["by_tag"][entry]["rate"]>=level
        for role in ("generated","semantic_generated"):
            g=result[role][k]
            authored[role+"_support"]=g["informative_tasks"]>=8
            authored[role+"_ranking"]=(g["macro_strict"] or 0)>=.75
        authored["helpsteer_non_degradation"]=max(result[s][k]["delta_accuracy_vs_frozen"] for s in
                                                  ("matched_dev","historical"))>=-.05
        flags[k]={"passed":all(authored.values()),"criteria":authored}
    out={"result":result,"flags":flags,"scorer_resources":summaries,"human_dev_scales":human_scales,
         "target_dev_scales_for_combination":target_scales,"paired_mixed_over_hs":delta(split["new_final"],models),
         "paired_mixed_over_hs_semantic":delta(sem,filtered),
         "generated_counts":{"total":sum(len(r["labels"]) for r in split["generated"]),
             "exact":sum(sum(r["labels"]) for r in split["generated"]),
             "semantic_correct":sum(sum(x is True for x in r["semantic"]) for r in split["generated"]),
             "semantic_wrong":sum(sum(x is False for x in r["semantic"]) for r in split["generated"]),
             "semantic_unknown":sum(sum(x is None for x in r["semantic"]) for r in split["generated"])},
         "composite":composite(split["generated"],models,target_scales),"examples_sha256":file_sha(base)}
    save(RUN/"evaluation.json",out)
    for k in sorted(models):
        print(k,result["new_final"][k]["macro_strict"],result["generated"][k]["macro_strict"],
              result["semantic_generated"][k]["macro_strict"],flags[k]["passed"])


if __name__=="__main__":
    main()
