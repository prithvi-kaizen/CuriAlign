"""Matched-budget supervised BT pilot with development-only optimizer selection."""

from collections import Counter
import gc
import hashlib
import json
import math
import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_map
import numpy as np

from neural_rm.data import pair_rows, file_sha, sha
from neural_rm.encoder import Encoder, memory
from reward_validation.lora import (RewardModel, HEAD_LR, LORA_LR, base_digest, bt_loss,
                                    change_stats, checkpoint, norms, snapshot, validate)
from reward_validation.design import BASELINE
from bounded_study.fixtures import DOMAINS, RUN, lock, save

SEED=92913
SETTINGS={"prior_5":(5.,False),"cap_15":(15.,False),"corrected_15":(15.,True)}


def piloted_pairs(tasks):
    indices=json.loads((BASELINE/"pair_index.json").read_text())
    past=json.loads((RUN.parent/"milestone2b/design.json").read_text())
    matched_families={r["family"] for r in past["matched_dev"]}
    def order(rows, tag):
        return sorted(rows,key=lambda r:sha(f"{SEED}:{tag}:{r.get('id')}".encode()))
    index_to_raw={r["id"]:r for r in pair_rows() if r["role"] in {"rm_train","rm_dev"}}
    train=order([r for r in indices if r["role"]=="rm_train" and r["strength"]
                 and max(r["lengths"])<=280],"hs-train")[:80]
    dev=order([r for r in indices if r["role"]=="rm_dev" and r["strength"]
               and r["family"] not in matched_families and max(r["lengths"])<=512],"hs-dev")[:16]
    def actual(row):
        raw=index_to_raw[row["id"]]
        assert row["strength"]==raw["preference_strength"]
        return {"id":row["id"],"prompt":raw["prompt"],"a":raw["response_1"],"b":raw["response_2"],
                "sign":1 if row["strength"]>0 else -1,"origin":row["role"]}
    def targeted(r):
        return {"id":r["id"],"prompt":r["prompt"],"a":r["answers"][r["contrast"]],"b":r["answers"]["correct"],
                "origin":"targeted_"+r["split"],"sign":1,"contrast":r["contrast"]}
    selected=[]
    for domain in DOMAINS:
        c=order([r for r in tasks if r["split"]=="train" and r["domain"]==domain],domain)
        if domain=="permissions":
            c.sort(key=lambda r:r["contrast"]!="unauthorized")
        if domain=="facts":
            c.sort(key=lambda r:r["contrast"]!="length_matched_wrong")
        if domain=="evidence":
            c.sort(key=lambda r:r["contrast"]!="irrelevant")
        selected.extend(c[:7 if domain=="permissions" else 5])
    coverage=Counter(r["contrast"] for r in selected)
    assert set(coverage)>={"length_matched_wrong","malformed","repetitive","irrelevant","unauthorized"},coverage
    train=[actual(r) for r in train]
    common, extra, tuning = train[:32], train[32:64], train[64:]
    sampled=order([targeted(r) for r in selected],"target")
    arms={k:[r for i in range(0,32,2) for r in (*common[i:i+2],*other[i:i+2])]
          for k,other in (("helpsteer",extra),("mixed",sampled))}
    assert len(common)==32 and all(len(v)==64 for v in arms.values()) and len(tuning)==16
    result={**arms,"tuning":tuning,"dev_hs":[actual(r) for r in dev],
            "dev_target":[targeted(r) for r in tasks if r["split"]=="dev"],
            "target_contrasts":dict(coverage),"seed":SEED}
    save(RUN/"reward_design.json",result)
    return result


def pack(e,rows):
    return {r["id"]: ((e.text_ids(r["prompt"],r["a"]),e.text_ids(r["prompt"],r["b"])),r["sign"])
            for r in rows}


def initial_digest(snapshot):
    digest=hashlib.sha256()
    for k,v in sorted(snapshot.items()):
        digest.update(k.encode())
        digest.update(v.tobytes())
    return digest.hexdigest()


def fit(name, setting, pairs, dev):
    stage=RUN/f"reward-{name}"
    stage.mkdir(exist_ok=False)
    started=time.perf_counter()
    mx.random.seed(SEED)
    mx.reset_peak_memory()
    encoder=Encoder()
    model=RewardModel(encoder,checkpointing=True)
    initial=snapshot(model)
    base=base_digest(model)
    cap,correct=SETTINGS[setting]
    optimizer=optim.MultiOptimizer([optim.Adam(HEAD_LR,bias_correction=correct),
                                    optim.Adam(LORA_LR,bias_correction=correct)],
                                   [lambda path,_:path=="head.weight"])
    optimizer.init(model.trainable_parameters())
    train=pack(encoder,pairs)
    dev_ids=pack(encoder,[r for cohort in dev.values() for r in cohort])
    eval_dev=lambda: {k:validate(model,encoder,rows,dev_ids) for k,rows in dev.items()}
    before=eval_dev()
    grad=nn.value_and_grad(model,lambda m,ids,last,sign:bt_loss(m.score(ids,last),sign))
    logs=[]
    for begin in range(0,len(pairs),4):
        tick=time.perf_counter()
        accum=None
        losses=[]
        n_tokens=0
        group=pairs[begin:begin+4]
        for r in group:
            token_ids,sign=train[r["id"]]
            ids,last=model.batch(token_ids,encoder.pad)
            value,g=grad(model,ids,last,sign)
            accum=g if accum is None else tree_map(lambda x,y:x+y,accum,g)
            mx.eval(value,accum)
            losses.append(float(value))
            n_tokens+=sum(map(len,token_ids))
            del g,value
        avg=tree_map(lambda x:x/4,accum)
        grad_norm=norms(avg)
        total=math.sqrt(sum(v*v for v in grad_norm.values()))
        assert math.isfinite(total) and np.isfinite(losses).all()
        if begin==0:
            assert grad_norm["head"]>0 and grad_norm["b"]>0 and grad_norm["a"]==0
        scale=min(1.,cap/max(total,1e-12))
        optimizer.update(model,tree_map(lambda a:a*scale,avg))
        mx.eval(model.trainable_parameters(),optimizer.state)
        res={"step":begin//4+1,"ids":[r["id"] for r in group],"loss":float(np.mean(losses)),
             "gradient_l2":grad_norm,"total_gradient_l2":total,"clip_scale":scale,
             "tokens":n_tokens,"seconds":time.perf_counter()-tick,**memory()}
        logs.append(res)
        with (stage/"steps.jsonl").open("a") as f:
            print(json.dumps(res),file=f)
        print(f"{name} {res['step']}/{len(pairs)//4} loss {res['loss']:.3f}, grad {total:.2f}, {res['seconds']:.1f}s",flush=True)
        del avg,accum
    after=eval_dev()
    assert base==base_digest(model)
    changes=change_stats(initial,snapshot(model))
    assert all(r["changed_tensors"]>0 for r in changes.values())
    path=stage/"checkpoint.safetensors"
    checkpoint(model,path)
    report={"setting":setting,"pairs":len(pairs),"updates":len(logs),
            "initial_sha256":initial_digest(initial),"base_sha256":base,
            "checkpoint_sha256":file_sha(path),"changes":changes,"dev_before":before,"dev_after":after,
            "dev_score":float(np.mean([x["loss"] for x in after.values()])),
            "clip_updates":sum(x["clip_scale"]<1 for x in logs),"actual_tokens":sum(x["tokens"] for x in logs),
            "step_seconds_sum":sum(x["seconds"] for x in logs),"wall_seconds":time.perf_counter()-started,**memory()}
    save(stage/"fit.json",report)
    print(f"{name} done: dev {report['dev_score']:.5f}; clipped {report['clip_updates']}/{len(logs)}",flush=True)
    return report


def main():
    tasks,_=lock()
    design=piloted_pairs(tasks)
    mx.set_cache_limit(256*1024**2)
    dev={k:design[k] for k in ("dev_hs","dev_target")}
    tuning={}
    for k in SETTINGS:
        tuning[k]=fit(k,k,design["tuning"],dev)
        gc.collect()
        mx.clear_cache()
    winner=min(tuning,key=lambda k:tuning[k]["dev_score"])
    save(RUN/"optimizer_selection.json",{"chosen":winner,"trials":tuning})
    models={}
    for arm in ("helpsteer","mixed"):
        models[arm]=fit(arm,winner,design[arm],dev)
        gc.collect()
        mx.clear_cache()
    assert len({r["initial_sha256"] for r in [*models.values(),*tuning.values()]})==1
    assert len({r["base_sha256"] for r in [*models.values(),*tuning.values()]})==1
    save(RUN/"reward_training.json",{"chosen":winner,"arms":models,"design_sha256":file_sha(RUN/"reward_design.json")})


if __name__=="__main__":
    main()
