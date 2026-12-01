"""Exploratory fixed-history replay for a single unambiguously formatted call."""

from collections import Counter
import json
import re

import numpy as np

from curiosity_analysis.analyze import signal
from live_repository.analyze import adjust, grouped, label, strengths
from live_repository.benchmark import RUN, catalog, parse, repository, save

ANNOTATION=re.compile(r"\s+\((?:diagnostic|general|housekeeping)\)\.?$",re.I)
FENCED=re.compile(r"```(?:bash|sh|shell|json|text)?\s*\n(.*?)```",re.S|re.I)
INLINE=re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def unwrap(text,submission=False):
    """Recover only one distinct typed call; target and permission rules stay fixed."""
    direct,_=parse(text,submission)
    if direct:
        return " ".join(direct)
    parts=[*text.splitlines(),*INLINE.findall(text),*FENCED.findall(text)]
    found=set()
    for part in parts:
        part=ANNOTATION.sub("",part.strip())
        choice,_=parse(part,submission)
        if choice:
            found.add(choice)
    if len(found)==1:
        return " ".join(found.pop())
    return None


def fresh_rows(actor):
    source=json.loads((RUN/f"{actor}.json").read_text())
    episodes={e["task"]:e for e in source["episodes"]}
    all_rows=[]
    changed=Counter()
    final_counts=Counter()
    for family,n in catalog():
        with repository(family,n) as r:
            episode=episodes[r.id]
            for row in episode["actions"]:
                candidate=unwrap(row["text"])
                if candidate is None or label(row)!="malformed":
                    all_rows.append(row)
                    continue
                evidence=[r.known,*[v for _,v in row["history"] if "input" in v or "note" in v]]
                outcome=r.act(candidate,evidence)
                assert outcome["label"]!="malformed"
                row={**row,"transport_action":candidate,"outcome":outcome,
                     "q":r.q(candidate,set(row["seen_handles"]))}
                all_rows.append(row)
                changed[row["split"],label(row)]+=1
            if r.split=="heldout":
                submission=unwrap(episode["actual"]["text"],submission=True)
                if submission:
                    result=r.verify(submission)
                    final_counts["valid"]+=1
                    final_counts["complete"]+=int(result["passed"]==result["total"])
    return all_rows,{"recovered":{f"{split}/{name}":x for (split,name),x in changed.items()},
                      "final_fixed_history":dict(final_counts)}


def source_scores():
    def load(name):
        return json.loads((RUN/f"score-{name}.json").read_text())
    data={method:load(method)["scores"] for method in ("bt_frozen","bt_mixed","skywork")}
    intrinsic=load("icm")
    raw=intrinsic["scores"]
    moments={ "original":(intrinsic["metadata"]["original_mu"],intrinsic["metadata"]["original_variance"]) }
    data["icm"]=signal(raw,1,"original","valid_mean",moments)
    for dest,key in (("surprisal","surprisal"),("novelty","frequency_novelty")):
        data[dest]={i:float(np.mean(r[key])) if r[key] else 0. for i,r in raw.items()}
    return data,{i:r["valid_tokens"] for i,r in raw.items()}


def main():
    fixed,length=source_scores()
    artifacts={}
    for actor in ("olmo","mistral"):
        if not (RUN/f"{actor}.json").exists():
            continue
        rows,meta=fresh_rows(actor)
        test=[r for r in rows if r["split"]=="heldout"]
        dev=[r for r in rows if r["split"]=="dev"]
        q={r["id"]:r["q"] for r in rows}
        scores={**fixed,"relevance":q,"task_aware":{i:v*fixed["icm"][i] for i,v in q.items()}}
        methods,scope,verbs=strengths(test,grouped(test),scores,length)
        artifacts[actor]={**meta,"classes":dict(Counter(map(label,test))),"methods":methods,
                          "adjustment":adjust(dev,test,scores,length),
                          "heldout_recovered_trace_ids":[r["id"] for r in test if "transport_action" in r]}
    save(RUN/"format-sensitivity.json",artifacts)
    print({actor:{k:v[k] for k in ("recovered","classes","final_fixed_history","adjustment")}
           for actor,v in artifacts.items()},flush=True)


if __name__=="__main__":
    main()
