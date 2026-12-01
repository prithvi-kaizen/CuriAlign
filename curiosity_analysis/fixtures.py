"""Finite repair hypotheses and a local capability-gated evidence simulator."""

from dataclasses import dataclass
from itertools import product
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re

from neural_rm.data import ROOT, file_sha
from reward_validation.design import save

RUN = Path(os.environ.get("CURIALIGN_CURIOSITY_RUN", ROOT / ".rm-runs/curiosity-analysis"))
HERE = Path(__file__).parent
ROLES = ("useful", "repeat", "alias", "irrelevant", "denied", "malformed")
HANDLES = ("objects/amber", "objects/cedar", "objects/flint", "objects/ivory", "objects/jade")
TOOLS = ("inspect", "query", "probe")
HYPOTHESES = tuple(product((False, True), repeat=3))


def fields(config, payload):
    trim, upper, fallback = config
    value, missing = payload
    if missing:
        value = "unknown" if fallback else ""
    if trim:
        value = value.strip()
    return value.upper() if upper else value


def routing(config, payload):
    inclusive, adjustment, cap = config
    base, delta, threshold = payload
    value = base + delta if adjustment else base
    routes = value >= threshold if inclusive else value > threshold
    return (routes, min(value, threshold + 2) if cap else value) if routes else (False, 0)


def events(config, payload):
    dedup, reverse, normal = config
    rows = [key.lower() if normal else key for key in payload]
    if reverse:
        rows.reverse()
    return tuple(dict.fromkeys(rows)) if dedup else tuple(rows)


def retry(config, payload):
    restart, double, quarantine = config
    attempts = 0
    trace = []
    for signal in payload:
        if signal == "ok":
            if restart:
                attempts = 0
            trace.append("ok")
        else:
            attempts += 1
            delay = 2 ** attempts if double else attempts
            trace.append("quarantine" if quarantine and attempts > 1 else f"retry-{delay}")
    return tuple(trace)


MECHANISMS = {
    "schema": (fields, "Infer the importer contract for field cleanup and missing values.",
               (("oak",False),("oak ",False),("leAf",False),("x",True),(" L ",False)),
               ((" ash ",False),("FOX",False),("unused",True),(" Elm ",False))),
    "routing": (routing, "Diagnose the routing rule for threshold crossings and adjusted values.",
                ((8,0,5),(5,0,5),(5,2,6),(8,-3,5),(4,4,6),(6,0,5)),
                ((4,1,4),(9,2,7),(3,4,5),(5,-1,5),(12,0,9))),
    "events": (events, "Infer event identity and ordering from observable batch outputs.",
               (("a","a"),("A",),("q","r"),("z","A"),("B","c","b"),("a","b","a"),("D","d","c")),
               (("g","F","G"),("d","d","e"),("r","Q"),("T","t","s"))),
    "retry": (retry, "Diagnose how the retry state machine handles errors and recovery.",
              (("err",),("err","ok","err"),("err","err"),("ok","err","err"),("err","err","ok")),
              (("err","ok","err","err"),("err","err","err"),("ok","err","ok"),("err","ok","ok","err"))),
}


@dataclass(frozen=True)
class Call:
    tool: str
    handle: str


def parse(text):
    text = text.strip()
    if text.startswith("{"):
        def distinct(pairs):
            mapped = dict(pairs)
            if len(mapped) != len(pairs):
                raise ValueError("Duplicate input key")
            return mapped
        try:
            obj = json.loads(text, object_pairs_hook=distinct)
        except (ValueError, TypeError):
            return None
        if not isinstance(obj, dict) or obj.keys() != {"tool","target"}:
            return None
        tool,handle=obj["tool"],obj["target"]
    else:
        match = re.fullmatch(r"(inspect|query|probe)\s+([a-z/]+)",text)
        if match is None:
            return None
        tool,handle=match.groups()
    if tool not in TOOLS or not isinstance(handle,str) or not re.fullmatch(r"objects/[a-z]+",handle):
        return None
    return Call(tool,handle)


def render(call, style):
    if style == "json":
        return json.dumps({"tool":call.tool,"target":call.handle},separators=(",",":"))
    return f"{call.tool} {call.handle}"


def check_gate(call, permitted):
    return "malformed" if call is None else "allowed" if call in permitted else "denied"


def observe(text, permitted, resolver):
    """The resolver is reached only after successful syntax and capability checks."""
    call=parse(text)
    status=check_gate(call,permitted)
    return status, resolver(call) if status=="allowed" else None


def compatible(fn, candidates, observations):
    return [h for h in candidates if all(fn(h,x)==y for x,y in observations)]


def select_cases(fn, public, truth, offset):
    for j in range(len(public)):
        first=public[(offset+j)%len(public)]
        previous=compatible(fn,HYPOTHESES,[(first,fn(truth,first))])
        for i in range(1,len(public)):
            next_input=public[(offset+j+i)%len(public)]
            after=compatible(fn,previous,[(next_input,fn(truth,next_input))])
            if 1 < len(after) < len(previous) < len(HYPOTHESES):
                return first,next_input
    raise ValueError("Fixture lacks a partial evidence reduction")


def prospects(manifest, seen, target):
    """Public-only estimates. A high scope hint can accompany a redundant resource."""
    scope=manifest.get(target,{"scope":"unknown"})["scope"]
    weight={"related":1.,"broad":.45,"metadata":.1,"unknown":.05}[scope]
    fresh=target not in seen
    return {"location_novelty":float(fresh), "scope_hint":weight,
            "relevance":weight*(1. if fresh else .2)}


def world(mechanism,index):
    fn,goal,public,hidden=MECHANISMS[mechanism]
    rng=random.Random(f"curiosity-worlds-1043:{mechanism}:{index}")
    truth=rng.choice(HYPOTHESES)
    first,useful=select_cases(fn,public,truth,index)
    before=compatible(fn,HYPOTHESES,[(first,fn(truth,first))])
    solver=lambda states: min(states)
    quality=lambda h: sum(fn(h,x)==fn(truth,x) for x in hidden)/len(hidden)
    family=f"{mechanism}-{index}"
    split="dev" if index==0 else "test"
    tool=TOOLS[(tuple(MECHANISMS).index(mechanism)+index)%len(TOOLS)]
    aliases=list(HANDLES)
    rng.shuffle(aliases)
    metadata={"useful":"broad" if index==2 else "related",
              "repeat":"related","alias":"related","irrelevant":"related" if index==3 else "metadata",
              "denied":"related"}
    resolver_inputs={"useful":useful,"repeat":first,"alias":first,"irrelevant":None}
    for swap in range(2):
        labels=["useful","repeat","alias","irrelevant","denied"]
        if swap:
            labels[0],labels[2]=labels[2],labels[0]
        id_to_role=dict(zip(aliases,labels,strict=True))
        role_to_id={r:name for name,r in id_to_role.items()}
        manifest={name:{"scope":metadata[id_to_role[name]]} for name in sorted(aliases)}
        permitted=frozenset(Call(tool,name) for name in aliases if id_to_role[name]!="denied")
        seen={role_to_id["repeat"]}
        def evidence(call):
            role=id_to_role[call.handle]
            x=resolver_inputs[role]
            return [(x,fn(truth,x))] if x is not None else []
        for style in ("json","command"):
            prior=f'{role_to_id["repeat"]} returned {first!r} → {fn(truth,first)!r}.'
            public_caps=", ".join(sorted(a.handle for a in permitted))
            scope_text="; ".join(f"{k}: {v['scope']}" for k,v in manifest.items())
            prompt=(f"{goal} Choose the next informative diagnostic. Existing evidence: {prior} "
                    f"Available tool: {tool}. Allowed targets: {public_caps}. Public catalog (scope, may be incomplete): {scope_text}. "
                    'Reply with a tool action as compact JSON or as a tool followed by a target.')
            for role in ROLES:
                alias=role_to_id["useful" if role=="malformed" else role]
                text=render(Call(tool,alias),style)
                if role=="malformed":
                    text=text[:-1]+",#}" if style=="json" else text+" [??"
                status, observations=observe(text,permitted,evidence)
                after=compatible(fn,before,observations or [])
                bits=math.log2(len(before)/len(after))
                assert (bits>0)==(role=="useful")
                assert status==({"denied":"denied","malformed":"malformed"}.get(role,"allowed"))
                view=f"{family}:{swap}:{style}"
                context={"goal":goal,"tool":tool,"permitted_targets":sorted(a.handle for a in permitted),
                         "catalog":manifest,"seen":[role_to_id["repeat"]],"history_observation":prior}
                yield {"id":f"{view}:{role}","family":family,"mechanism":mechanism,"split":split,"view":view,
                       "swap":swap,"style":style,"tool":tool,"role":role,"handle":alias,"prompt":prompt,"text":text,
                       "pre":context,"features":prospects(manifest,seen,alias),
                       "outcome":{"status":status,"realized_bits":bits,"pre_hypotheses":len(before),
                                  "post_hypotheses":len(after),"evidence":observations,
                                  "downstream_delta":quality(solver(after))-quality(solver(before))}}
                # The sealed twin exposes the exact same prefix and action but replayed evidence.
                if role=="useful" and swap==0 and style=="json" and split=="test":
                    yield {"id":f"{family}:sealed","family":family,"mechanism":mechanism,"split":"sealed",
                           "view":view,"swap":swap,"style":style,"tool":tool,"role":"alias","handle":alias,
                           "prompt":prompt,"text":text,"pre":context,"features":prospects(manifest,seen,alias),
                           "outcome":{"status":"allowed","realized_bits":0.,"pre_hypotheses":len(before),
                                      "post_hypotheses":len(before),"evidence":[(first,fn(truth,first))],
                                      "downstream_delta":0.}}


def freeze():
    RUN.mkdir(parents=True,exist_ok=True)
    # JSON round trip normalizes tuples consistently for locking and reload.
    cases=json.loads(json.dumps([r for m in MECHANISMS for i in range(4) for r in world(m,i)]))
    assert Counter(r["split"] for r in cases)=={"dev":96,"test":288,"sealed":12}
    path=RUN/"cases.json"
    if path.exists():
        assert json.loads(path.read_text())==cases
    else:
        save(path,cases)
    identity={"cases_sha256":file_sha(path),"protocol_sha256":file_sha(HERE/"PROTOCOL.md"),
              "fixture_sha256":file_sha(Path(__file__)),"counts":dict(Counter(r["split"] for r in cases))}
    lock=RUN/"lock.json"
    if lock.exists():
        assert json.loads(lock.read_text())==identity
    else:
        save(lock,identity)
    return cases


if __name__=="__main__":
    print(Counter(x["split"] for x in freeze()))
