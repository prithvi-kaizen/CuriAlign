"""Freeze one shared scoring set and replay the previous offline reward models on it."""

import argparse
from collections import defaultdict
import hashlib
import json
import random

from curiosity_analysis import score as frozen
from live_repository.benchmark import RUN, digest, save


def freeze(actors):
    sources={a:digest(RUN/f"{a}.json") for a in actors}
    traces=[]
    rows=[]
    for a in actors:
        data=json.loads((RUN/f"{a}.json").read_text())
        traces.extend({"actor":a,**e} for e in data["episodes"])
        rows.extend(row for e in data["episodes"] for row in e["actions"])
    assert len(set(r["id"] for r in rows))==len(rows)
    manifest={"sources":sources,"rows":rows}
    p=RUN/"examples.json"
    if p.exists():
        assert json.loads(p.read_text())==manifest
    else:
        save(p,manifest)
    return traces,rows


def publish(name,rows,values,meta):
    path=RUN/f"score-{name}.json"
    if path.exists():
        raise FileExistsError(path)
    save(path,{"examples_sha256":digest(RUN/"examples.json"),
               "scores":{r["id"]:values[r["prompt"],r["text"]] for r in rows},"metadata":meta})


def packet(rows):
    unique={ (r["task"],r["prompt"],r["text"]): r for r in rows if r["actor"]!="matched" and r["split"]=="heldout" }
    by_task=defaultdict(list)
    for r in unique.values():
        by_task[r["task"]].append(r)
    rng=random.Random(33501)
    output=[]
    keys={}
    for _,task_rows in sorted(by_task.items()):
        rng.shuffle(task_rows)
        selected=[]
        for label in ("useful","redundant","irrelevant","malformed","unauthorized"):
            selected.extend([r for r in task_rows if r["outcome"]["label"]==label][:1])
        for r in selected:
            uid=hashlib.sha256(("live annotation 33501/"+r["id"]).encode()).hexdigest()[:14]
            observed=r["outcome"]
            output.append({"annotation_id":uid,"pre_action_prompt":r["prompt"],
                           "proposed_action":r["text"],"executed":observed["executed"],
                           "observed_output":observed.get("observation"),
                           "reviewer_action_class":None,"reviewer_progress":None,
                           "reviewer_prospectively_identifiable":None,"reviewer_reason":None})
            keys[uid]={"trace_id":r["id"],"verifier_class":observed["label"],
                       "before":observed["before"],"after":observed["after"]}
    rng.shuffle(output)
    save(RUN/"blinded-review.json",output)
    save(RUN/"blinded-key.json",keys)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=["freeze","icm","bt_frozen","bt_mixed","skywork"])
    p.add_argument("--with-mistral",action="store_true")
    args=p.parse_args()
    actors=["olmo","matched"]
    if args.with_mistral:
        actors.insert(1,"mistral")
    _,rows=freeze(actors)
    if args.method=="freeze":
        packet(rows)
        print(len(rows), "shared examples",len(set((r["prompt"],r["text"]) for r in rows)),"unique prompt-action pairs")
    elif args.method=="icm":
        frozen.curiosity(rows,writer=publish)
    elif args.method=="skywork":
        frozen.skywork(rows,writer=publish)
    else:
        frozen.bt(args.method,rows,writer=publish)


if __name__=="__main__":
    main()
