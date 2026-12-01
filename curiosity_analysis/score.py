"""Score literal candidate actions with frozen checkpoints; no model training."""

import argparse
from collections import Counter, defaultdict
import json
import time

import numpy as np

from bounded_study.fixtures import RUN as PRIOR
from curiosity_analysis.fixtures import RUN, freeze, save
from neural_rm.data import file_sha
from reward_validation.design import BASELINE

BT_PATHS = {
    "bt_frozen": BASELINE / "reward_head.npz",
    "bt_m2b": BASELINE.parent / "milestone2b/train/reward_lora.safetensors",
    "bt_helpsteer": PRIOR / "reward-helpsteer/checkpoint.safetensors",
    "bt_mixed": PRIOR / "reward-mixed/checkpoint.safetensors",
}


def publish(name, rows, values, meta):
    path = RUN / f"{name}.json"
    if path.exists():
        raise FileExistsError(path)
    save(path, {"cases_sha256": file_sha(RUN/"cases.json"),
                "scores": {r["id"]: values[r["prompt"],r["text"]] for r in rows}, "metadata": meta})


def curiosity(rows, writer=publish):
    import mlx.core as mx
    from safetensors.numpy import load_file
    from neural_rm.encoder import Encoder, memory, FILES
    from neural_rm.tokens import padded
    from bounded_study.icm import VOCABULARY
    from bounded_study.icm_math import valid_actions

    start=time.perf_counter()
    mx.set_cache_limit(256*1024**2)
    mx.reset_peak_memory()
    e=Encoder()
    e.model.set_dtype(mx.float32)
    frozen=np.load(PRIOR/"transitions.npz", allow_pickle=False)
    fit=json.loads((PRIOR/"icm_training.json").read_text())
    transitions=json.loads((PRIOR/"transitions.json").read_text())
    assert file_sha(PRIOR/"transitions.npz")==transitions["feature_cache_sha256"]
    assert transitions["weights_sha256"]==FILES["model.safetensors"]
    saved=PRIOR/"icm_predictor.safetensors"
    assert file_sha(saved)==fit["checkpoint_sha256"]
    weights=load_file(saved)
    roles=np.repeat([r["role"] for r in transitions["episodes"]],np.diff(frozen["offsets"]))
    train=frozen["tokens"][(roles=="train") & frozen["valid"]]
    counts=Counter(train.tolist())
    state_proj=mx.array(frozen["state_projection"])
    action_proj=mx.array(frozen["action_projection"])
    banned=set(e.tokenizer.all_special_ids)|{e.eos,e.pad}
    groups=defaultdict(dict)
    for r in rows:
        groups[r["prompt"]][r["text"]]=tuple(e.tokenizer.encode(r["text"],add_special_tokens=False))
    scores={}
    actual_tokens=0
    layer=e.model.model
    head=layer.embed_tokens.as_linear if e.model.args.tie_word_embeddings else e.model.lm_head
    for g,(prompt,actions) in enumerate(groups.items(),1):
        prefix=e.prefix(prompt)
        sequences=[(*prefix,*a) for a in actions.values()]
        ids,_,_=padded(sequences,e.pad)
        lengths=[len(a) for a in actions.values()]
        width=max(lengths)
        if not width:
            scores.update({(prompt,text):{"half_l2":[],"ranks":[],"surprisal":[],"frequency_novelty":[],
                                          "completion_tokens":0,"valid_tokens":0} for text in actions})
            actual_tokens+=sum(map(len,sequences))
            continue
        action_ids=np.full((len(actions),width),e.pad,dtype=np.int32)
        for j,tokens in enumerate(actions.values()):
            action_ids[j,:len(tokens)]=tokens
        action_array=mx.array(action_ids)
        actual_tokens+=sum(map(len,sequences))
        h=layer(mx.array(ids)).astype(mx.float32)
        positions=len(prefix)-1
        current=h[:,positions:positions+width]
        following=h[:,positions+1:positions+1+width]
        logits=head(current).astype(mx.float32)
        chosen=mx.take_along_axis(logits,action_array[:,:,None],axis=2)
        logp=chosen.squeeze(-1)-mx.logsumexp(logits,axis=2)
        vocab=mx.arange(logits.shape[-1])
        rank=mx.sum(logits>chosen,axis=-1)+mx.sum((logits==chosen)&(vocab<action_array[:,:,None]),axis=-1)
        assert logits.shape[-1]==VOCABULARY
        x=mx.concatenate([current@state_proj,layer.embed_tokens(action_array).astype(mx.float32)@action_proj],axis=-1)
        targets=np.asarray(following@state_proj)
        x=np.asarray(x)
        for i in (0,2,4):
            x=x@weights[f"{i}.weight"].T+weights[f"{i}.bias"]
            if i!=4:
                x=np.maximum(x,0.)
        distances=np.linalg.norm(x-targets,axis=-1)
        ranks=np.asarray(rank)
        logprobs=np.asarray(logp)
        for j,((text,tokens),n) in enumerate(zip(actions.items(),lengths,strict=True)):
            mask=valid_actions(tokens,banned,e.eos)
            raw=distances[j,:n][mask]/2
            ranks_row=ranks[j,:n][mask]
            surprise=-logprobs[j,:n][mask]
            novelty=-np.log([(1+counts[t])/(len(train)+VOCABULARY) for t in np.asarray(tokens)[mask]])
            assert np.isfinite(raw).all() and np.isfinite(surprise).all()
            scores[prompt,text]={"half_l2":raw.tolist(),"ranks":ranks_row.tolist(),
                                 "surprisal":surprise.tolist(),"frequency_novelty":novelty.tolist(),
                                 "completion_tokens":int(n),"valid_tokens":int(mask.sum())}
        if g%8==0:
            print(f"ICM and frozen likelihoods: {g}/{len(groups)} prefixes",flush=True)
    writer("icm",rows,scores,{"checkpoint_sha256":file_sha(saved),"projection_sha256":file_sha(PRIOR/"transitions.npz"),
              "original_mu":fit["half_l2_mean"],"original_variance":fit["half_l2_variance"],
              "action_sequence_count":len(scores),"actual_encoded_tokens":actual_tokens,
              "execution_seconds":time.perf_counter()-start,**memory()})


def bt(name,rows,writer=publish):
    import mlx.core as mx
    from neural_rm.encoder import Encoder,memory
    from neural_rm.train import Head
    from reward_validation.lora import RewardModel,restore
    from reward_validation.scorers import olmo_batches

    mx.set_cache_limit(256*1024**2)
    mx.reset_peak_memory()
    tick=time.perf_counter()
    e=Encoder()
    artifact=BT_PATHS[name]
    meta=artifact.parent/("training.json" if name in {"bt_frozen","bt_m2b"} else "fit.json")
    digest=file_sha(artifact)
    assert digest==json.loads(meta.read_text())["checkpoint_sha256"]
    if name=="bt_frozen":
        head=Head.load(artifact)
        def score(ids):
            return head.score(e.features(ids))
    else:
        model=restore(RewardModel(e),artifact)
        model.freeze()
        def score(ids):
            return np.asarray(model.score(*model.batch(ids,e.pad)))
    inputs=[{"prompt":r["prompt"],"answers":[r["text"]]} for r in rows]
    out,n,t=olmo_batches(inputs,score,e)
    writer(name,rows,{k:float(v) for k,v in out.items()}, {"checkpoint_sha256":digest,"unique_sequences":n,
            "encoded_tokens":t,"seconds":time.perf_counter()-tick,**memory()})


def skywork(rows,writer=publish):
    from bounded_study.score_reward import native_skywork
    inputs=[{"prompt":r["prompt"],"answers":[r["text"]]} for r in rows]
    out, meta=native_skywork(inputs)
    writer("skywork",rows,{k:float(v) for k,v in out.items()},meta)


def lexical(rows):
    import joblib
    from pilot.reward_baselines import features
    artifact=BASELINE/"matched_lexical_head.joblib"
    state=joblib.load(artifact)
    keys=list(dict.fromkeys((r["prompt"],r["text"]) for r in rows))
    p,t=zip(*keys)
    scores=features(state["vectorizer"],p,t)@state["regular_bt"]
    publish("bt_lexical",rows,dict(zip(keys,map(float,scores))),{"checkpoint_sha256":file_sha(artifact)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorer",choices=["icm","skywork","bt_lexical",*BT_PATHS])
    name=parser.parse_args().scorer
    rows=freeze()
    if name=="icm":
        curiosity(rows)
    elif name=="skywork":
        skywork(rows)
    elif name=="bt_lexical":
        lexical(rows)
    else:
        bt(name,rows)
