"""Score the same locked probes with the two pilots, baselines and a native Skywork port."""

import argparse
import json
import time
import numpy as np

from neural_rm.data import file_sha
from reward_validation.design import BASELINE
from bounded_study.fixtures import RUN,lock,save


def examples():
    tasks,_=lock()
    version=RUN/"reward_examples.json"
    prior=json.loads((RUN.parent/"milestone2b/examples.json").read_text())
    old=[r for r in prior if r["split"] in {"matched_dev","historical","old_regression","probe_final"}]
    for r in old:
        if r["split"]=="probe_final":
            r["split"]="prior_final_regression"
    current=[]
    for r in tasks:
        if r["split"]=="train":
            continue
        values=r["answers"]
        current.append({"id":"new-"+r["id"],"split":f'new_{r["split"]}',"family":r["family"],
                        "prompt":r["prompt"],"tags":list(values),"answers":list(values.values()),
                        "labels":[key=="correct" for key in values],"domain":r["domain"]})
    raw=json.loads((RUN/"transitions.json").read_text())["episodes"]
    domains={r["id"]:r["domain"] for r in tasks}
    groups={}
    for row in raw:
        if row["role"]=="final":
            groups.setdefault(row["key"],[]).append(row)
    for key,members in groups.items():
        assert len(members)==4
        current.append({"id":key+"-natural","split":"generated","family":key,"prompt":members[0]["prompt"],
                        "domain":domains[key],
                        "answers":[m["text"] for m in members],"labels":[m["exact"] for m in members],
                        "semantic":[m["semantic"] for m in members],"tags":["sampled"]*4})
    rows=old+current
    assert len({r["id"] for r in rows})==len(rows)
    if version.exists():
        assert json.loads(version.read_text())==rows
    else:
        save(version,rows)
    return rows


def result(name,rows,score,meta):
    out=RUN/"reward_scores"
    out.mkdir(exist_ok=True)
    p=out/f"{name}.json"
    assert not p.exists()
    save(p,{"scores":{r["id"]:[float(score[r["prompt"],a]) for a in r["answers"]] for r in rows},
            "metadata":meta,"examples_sha256":file_sha(RUN/"reward_examples.json")})


def olmo(name,rows):
    import mlx.core as mx
    from neural_rm.encoder import Encoder,memory
    from neural_rm.train import Head,load_cache
    from reward_validation.lora import RewardModel,restore
    from reward_validation.scorers import olmo_batches

    tick=time.perf_counter()
    mx.set_cache_limit(256*1024**2)
    mx.reset_peak_memory()
    e=Encoder()
    if name=="frozen":
        h=Head.load(BASELINE/"reward_head.npz")
        def convert(seq):
            return h.score(e.features(seq))
        relevant=[r for r in rows if "cached_features" not in r]
        scores,n,t=olmo_batches(relevant,convert,e)
        features,_,_=load_cache(BASELINE)
        for row in rows:
            if "cached_features" in row:
                scores.update({(row["prompt"],a):v for a,v in zip(row["answers"],h.score(features[row["cached_features"]]),strict=True)})
        digest=file_sha(BASELINE/"reward_head.npz")
    else:
        path=RUN/f"reward-{name}/checkpoint.safetensors"
        report=json.loads((path.parent/"fit.json").read_text())
        digest=file_sha(path)
        assert digest==report["checkpoint_sha256"]
        m=restore(RewardModel(e),path)
        m.freeze()
        def convert(seq):
            return np.asarray(m.score(*m.batch(seq,e.pad)))
        scores,n,t=olmo_batches(rows,convert,e)
    result(name,rows,scores,{"seconds":time.perf_counter()-tick,"unique_sequences_encoded":n,
                             "encoded_tokens":t,"checkpoint_sha256":digest,**memory()})


def native_skywork(rows):
    import mlx.core as mx
    from mlx_lm.models.qwen3 import Model,ModelArgs
    from transformers import AutoTokenizer
    from neural_rm.encoder import batch_plan,memory
    from neural_rm.tokens import padded
    from reward_validation.design import SKYWORK
    from reward_validation.skywork import check_files,encode

    mx.set_cache_limit(256*1024**2)
    mx.reset_peak_memory()
    start=time.perf_counter()
    repo=check_files()
    tokenizer=AutoTokenizer.from_pretrained(SKYWORK,local_files_only=True,trust_remote_code=False)
    q=Model(ModelArgs.from_dict(json.loads((SKYWORK/"config.json").read_text())))
    weights=mx.load(str(SKYWORK/"model.safetensors"))
    projection=weights.pop("score.weight").astype(mx.float32)
    assert projection.shape==(1,1024)
    q.load_weights(list(weights.items()),strict=True)
    del weights
    q.freeze()
    q.set_dtype(mx.float32)
    q.eval()
    mx.eval(q.parameters(),projection)
    by_ids={}
    for row in rows:
        for response in row["answers"]:
            key=row["prompt"],response
            ids=encode(tokenizer,*key)
            assert len(ids)<=16384
            by_ids.setdefault(ids,set()).add(key)
    ordered=sorted(by_ids,key=lambda s:(len(s),s))
    values={}
    tick=time.perf_counter()
    pad=tokenizer.pad_token_id
    for lo,hi in batch_plan(ordered):
        batch=ordered[lo:hi]
        x,l,_=padded(batch,pad)
        # Match Transformers last non-pad index, including the template final newline.
        last=np.where(x!=pad,np.arange(x.shape[1]),-1).max(axis=1)
        assert np.all(last>=0)
        z=q.model(mx.array(x))[mx.arange(len(x)),mx.array(last)]
        score=np.asarray((z @ projection.T).reshape(-1))
        for ids,v in zip(batch,score,strict=True):
            values.update({k:v for k in by_ids[ids]})
    timer=time.perf_counter()-tick
    return values, {"seconds":time.perf_counter()-start,"scoring_seconds":timer,
            "checkpoint_sha256":repo["files"]["model.safetensors"]["sha256"],"revision":repo["revision"],
            "strict_parameter_mapping":True,"unique_sequences_encoded":len(ordered),
            "encoded_tokens":sum(map(len,ordered)),**memory()}


def skywork(rows):
    values, meta = native_skywork(rows)
    standard=json.loads((RUN.parent/"milestone2b/scores/skywork.json").read_text())
    pairs=[r for r in rows if r["split"] in {"matched_dev","historical"}]
    diffs=[]
    disagreements=0
    for row in pairs:
        previous=np.array(standard["scores"][row["id"]])
        now=np.array([values[row["prompt"],a] for a in row["answers"]])
        diffs.extend(abs(previous-now))
        disagreements+=int(np.sign(previous[0]-previous[1])!=np.sign(now[0]-now[1]))
    assert np.max(diffs)<.06 and disagreements<=1,(max(diffs),disagreements)
    result("skywork",rows,values,{**meta,"parity_pairs":len(pairs),
            "parity_max_abs_error":float(np.max(diffs)),"parity_pair_sign_disagreements":disagreements})


def lexical(rows):
    import joblib
    from pilot.reward_baselines import features
    start=time.perf_counter()
    bundle=joblib.load(BASELINE/"matched_lexical_head.joblib")
    keys=list(dict.fromkeys((r["prompt"],text) for r in rows for text in r["answers"]))
    prompt,text=zip(*keys)
    values=features(bundle["vectorizer"],prompt,text)@bundle["regular_bt"]
    result("lexical",rows,dict(zip(keys,values)),{"seconds":time.perf_counter()-start})
    result("length",rows,{k:np.log1p(len(k[1].split())) for k in keys},{})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=("helpsteer","mixed","frozen","skywork","lexical"))
    args=parser.parse_args()
    data=examples()
    if args.name=="skywork":
        skywork(data)
    elif args.name=="lexical":
        lexical(data)
    else:
        olmo(args.name,data)
