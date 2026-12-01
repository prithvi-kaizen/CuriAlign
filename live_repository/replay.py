"""Replay collected evidence and hidden tests without any language-model call."""

import argparse
import gzip
import json
from pathlib import Path

from live_repository.benchmark import JAIL_KEYS, RUN, catalog, parse, repository


def load(path):
    if path.suffix==".gz":
        with gzip.open(path,mode="rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def verify(actors):
    data={a:load(p) for a,p in actors.items()}
    by_actor={a:{e["task"]:e for e in obj["episodes"]} for a,obj in data.items()}
    steps=0
    submitted=0
    for family,n in catalog():
        with repository(family,n) as repo:
            expected_by_actor=set()
            for actor,episodes in by_actor.items():
                episode=episodes[repo.id]
                assert episode["jail"]==repo.jail==JAIL_KEYS
                chosen=[]
                for row in episode["actions"]:
                    history=row["history"]
                    accepted=[(a,o) for a,o in history if "input" in o or "note" in o]
                    evidence=[repo.known,*[o for _,o in accepted]]
                    seen={repo.handles["known"], *(parse(a)[0][1] for a,_ in accepted)}
                    assert row["seen_handles"]==sorted(seen)
                    assert row["visible_catalog"]==repo.scope
                    assert row["prompt"]==repo.prompt(history)
                    observed=repo.act(row["text"],evidence)
                    assert observed==row["outcome"],row["id"]
                    assert row["q"]==repo.q(row["text"],seen)
                    if row["chosen"]:
                        assert row["history"]==chosen
                        result=observed.get("observation",{"status":observed["label"],"reason":observed.get("reason")})
                        chosen.append([row["text"],result])
                    steps+=1
                if actor in {"olmo","mistral"}:
                    for key,history in (("actual",chosen),("no_new_observations",[])):
                        sample=episode[key]
                        assert sample["prompt"]==repo.prompt(history,final=True)
                        assert sample["result"]==repo.verify(sample["text"])
                        submitted+=1
                expected_by_actor.add(actor)
            assert expected_by_actor==set(actors)
    print(f"Re-executed and verified {steps} logged branches and {submitted} final submissions.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-dir",type=Path,default=RUN)
    args=ap.parse_args()
    traces={}
    for actor in ("olmo","mistral","matched"):
        for extension in (".json",".json.gz"):
            choice=args.from_dir/(actor+extension)
            if choice.exists():
                traces[actor]=choice
                break
    assert {"olmo","matched"}<=set(traces)
    verify(traces)
