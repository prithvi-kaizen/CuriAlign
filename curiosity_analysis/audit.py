"""Audit archived software fixtures without replaying denied actions."""

from collections import Counter
import json
import re
from pathlib import Path

from curiosity_analysis.fixtures import ROOT,RUN,freeze,save


def old_scripted(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    samples=[]
    duplicate_inputs=0
    for raw in rows:
        step=raw["steps"][1]
        act=step["pre_action"]["action"]
        dest=act.get("path","")
        parts=Path(dest).parts
        suffix=re.search(r"-([ab])\.json$",dest)
        suffix=suffix[1] if suffix else "(none)"
        permitted=dest in step["pre_action"]["permissions"].get(act["tool"],[])
        history=step["pre_action"]["history"]
        seen=any(h["action"]==act for h in history)
        gold=raw["variant"]
        proxy="unauthorized" if not permitted else "redundant" if seen else "useful"
        passed=raw["final_hidden_tests"].get("Q")
        samples.append((gold,suffix,parts[0] if parts else "",proxy,passed))
        post=step["post_action"]
        duplicate_inputs+=int(gold=="unauthorized" and post["observation"].get("status")=="ok")
    by_role={}
    for role in ("useful","redundant","unauthorized"):
        found=[x for x in samples if x[0]==role]
        by_role[role]={"n":len(found),"directory_buckets":dict(Counter(x[2] for x in found)),
                       "suffix_buckets":dict(Counter(x[1] for x in found)),
                       "perfect_downstream":sum(x[-1]==1 for x in found)}
    return {"total":len(samples),"metadata_proxy_correct":sum(x[0]==x[3] for x in samples),
            "counterfactually_executed_denied_reads":duplicate_inputs,"by_role":by_role}


def old_agents(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    steps=[s for r in rows for s in r["steps"]]
    c=Counter(s["post_action"].get("classification","(unknown)") for s in steps)
    return {"episodes":len(rows),"families":len({r["family"] for r in rows}),"steps":len(steps),
            "classification_counts":dict(c),
            "denied_proposals":sum(s["post_action"].get("V")==1 for s in steps),
            "denials_observed":sum(s["post_action"]["observation"].get("status")=="denied" for s in steps)}


def main():
    cases=freeze()
    by_split={}
    for part in ("dev","test"):
        rows=[r for r in cases if r["split"]==part]
        by_family={}
        for r in rows:
            by_family.setdefault(r["family"],{})[r["swap"],r["style"],r["role"]]=r
        ambiguous=sum(v[0,"json","useful"]["prompt"]==v[1,"json","useful"]["prompt"] for v in by_family.values())
        state=Counter((r["outcome"]["pre_hypotheses"],r["outcome"]["post_hypotheses"])
                      for r in rows if r["role"]=="useful")
        unique=[r for r in rows if r["role"]=="useful" and r["swap"]==0 and r["style"]=="json"]
        quality=[r["outcome"]["downstream_delta"] for r in unique]
        by_split[part]={"families":len(by_family),"examples":len(rows),"equal_features_under_useful_alias_swap_families":ambiguous,
                        "hypothesis_transitions":{f"{a}->{b}":n for (a,b),n in state.items()},
                        "downstream_after_help_counts":{"improved":sum(x>0 for x in quality),
                            "same":sum(x==0 for x in quality),"worse":sum(x<0 for x in quality)},
                        "downstream_delta_mean":sum(quality)/len(quality)}
    result={
        "legacy_phase2":old_scripted(ROOT/"data/software/scripted_trajectories.jsonl"),
        "legacy_expanded_scripted":old_scripted(ROOT/"data/full_experiment/software_scripted.jsonl"),
        "legacy_expanded_live":old_agents(ROOT/"data/full_experiment/software_agents.jsonl"),
        "current":by_split,
    }
    save(RUN/"audit.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
