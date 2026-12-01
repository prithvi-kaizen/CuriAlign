"""Cache exact frozen states and behavior statistics from OLMo rollouts."""

import time
import mlx.core as mx
import numpy as np
from mlxrl.rollout.naive import SamplingConfig, generate_completion

from grpo.smoke import FloatLogitPolicy
from neural_rm.data import file_sha, normalized
from neural_rm.encoder import Encoder, FEATURE_DIM, memory, FILES
from bounded_study.fixtures import RUN, lock, exact, semantic, save
from bounded_study.icm_math import indexed, valid_actions

DIM, ACTION_DIM, FEATURE_SEED = 64, 32, 139021
ICM_PROMPTS = {
    "train": (
        "Write one sentence about finding a lost umbrella.",
        "Describe an empty station before the first train arrives.",
        "Explain briefly why a library sorts books.",
        "Name one object used for measuring a liquid and say why.",
        "Give two possible uses for a clean paper bag.",
        "Write a short description of a kite on a windy day.",
        "Explain how you would organize a small drawer.",
        "Describe a quiet cafe in a single short sentence.",
        "Give a brief reminder to water a balcony plant.",
        "Write a sentence about a bus arriving late in the rain.",
        "Name two things you would pack for a short walk.",
        "Describe a workshop bench before the shop opens.",
        "Give one reason people label boxes before moving.",
        "Write a brief message saying a meeting moved to Tuesday.",
        "Describe a footpath in a city park.",
        "Describe what a clean desk looks like in one sentence.",
        "Suggest a title for a photo showing three folded towels.",
        "Describe why people keep calendars.",
        "Give a short description of steam rising from tea.",
        "Give an example of a useful sign at a train station.",
    ),
    "calibration": (
        "Write a one-sentence instruction for folding a road map.",
        "Describe an open window facing a quiet street.",
        "Say briefly why a theatre marks aisle numbers.",
        "Give a single-sentence description of a pencil case.",
        "State one reason a cook dates leftovers.",
        "Make up a title for a photograph of empty stadium seats.",
        "Give one ordinary use for a cardboard tube.",
        "Write a concise description of waiting at a bakery.",
    ),
}


def matrices():
    rng=np.random.default_rng(FEATURE_SEED)
    return tuple(np.linalg.qr(rng.standard_normal((FEATURE_DIM,d)),mode="reduced")[0].astype(np.float32)
                 for d in (DIM,ACTION_DIM))


def reference_arrays(e,prefix,tokens,p,a,excluded):
    hidden=e.model.model(mx.array([(*prefix,*tokens)]))[0].astype(mx.float32)
    current,target=indexed(hidden,len(prefix),len(tokens))
    actions=mx.array(tokens)
    head=e.model.model.embed_tokens.as_linear if e.model.args.tie_word_embeddings else e.model.lm_head
    logits=head(current).astype(mx.float32)
    lp=logits[mx.arange(len(tokens)),actions]-mx.logsumexp(logits,axis=1)
    state=mx.stop_gradient(current@p)
    next_state=mx.stop_gradient(target@p)
    embedding=mx.stop_gradient(e.model.model.embed_tokens(actions).astype(mx.float32)@a)
    return tuple(np.asarray(x) for x in (state,next_state,embedding,lp,mx.argmax(logits,axis=1))) + (
        valid_actions(tokens,excluded,e.eos),)


def edit_variants(tokens,valid,e):
    body=np.asarray(tokens)[valid].tolist()
    size=len(body)
    if size<5:
        return {}
    seeds={"repetitive":body[:min(2,size)],
           "irrelevant":e.tokenizer.encode(" A watercolor palette contains turquoise and lilac.",add_special_tokens=False),
           "malformed":e.tokenizer.encode(" <Q@{# unfinished ))",add_special_tokens=False)+body[:3]}
    return {k:tuple((s*((size+len(s)-1)//len(s)))[:size]) for k,s in seeds.items()}


def main():
    rows, locked=lock()
    if (RUN/"transitions.json").exists():
        raise FileExistsError("Offline trajectories already cached")
    mx.set_cache_limit(256*1024**2)
    mx.reset_peak_memory()
    start=time.perf_counter()
    e=Encoder()
    e.model.set_dtype(mx.float32)
    policy=FloatLogitPolicy(e.model)
    excluded=set(e.tokenizer.all_special_ids)|{e.eos,e.pad}
    matrix,action_matrix=matrices()
    p,a=map(mx.array,(matrix,action_matrix))
    work=[(f"icm-{role}-{j}",role,pr,None) for role,texts in ICM_PROMPTS.items() for j,pr in enumerate(texts)]
    work.extend((r["id"],"final",r["prompt"],r) for r in rows if r["split"]=="final")
    assert len({normalized(pr) for _,_,pr,_ in work})==len(work)
    cfg=SamplingConfig(max_tokens=locked["rollout"]["cap"],temperature=1.,top_p=1.,top_k=0,min_p=0.,record_sampler_top_k=1)
    fields={k:[] for k in ("states","targets","embeds","tokens","valid","top1","logp")}
    meta=[]
    offsets=[0]
    max_lp, top_diffs, n_valid=0.,0,0
    pad_error=None
    expected=None
    def put(tokens,tag,j,behavior,tops,key,role,pr,row):
        nonlocal max_lp,top_diffs,n_valid,pad_error,expected
        prefix=e.prefix(pr)
        state,target,embed,lp,top,valid=reference_arrays(e,prefix,tokens,p,a,excluded)
        if tops is not None:
            max_lp=max(max_lp,float(np.max(np.abs(np.asarray(behavior)-lp))))
            top_diffs+=int(np.sum((np.asarray(tops)!=top)&valid))
            n_valid+=int(valid.sum())
        else:
            tops,behavior=top,lp
        if expected is None and valid.sum()>=3:
            padded=reference_arrays(e,prefix,(*tokens,e.pad,e.pad),p,a,excluded)
            pad_error=float(np.max(np.abs(state-padded[0][:len(state)])))
            assert pad_error<.035 and not any(padded[-1][-2:])
            expected=(prefix,tokens,state.copy(),embed.copy())
        txt=e.tokenizer.decode(list(tokens),skip_special_tokens=True)
        meta.append({"key":key,"role":role,"prompt":pr,"tag":tag,"sample":j,"text":txt,
                     "semantic":semantic(row,txt) if row and tag=="native" else None,
                     "exact":exact(row["gold"],txt) if row and tag=="native" else None,
                     "stopped_eos":tokens[-1]==e.eos})
        for name,val in zip(fields,(state,target,embed,tokens,valid,tops,behavior),strict=True):
            fields[name].append(np.asarray(val))
        offsets.append(offsets[-1]+len(tokens))
        return valid
    for i,(key,role,pr,row) in enumerate(work):
        prefix=e.prefix(pr)
        mx.random.seed(locked["rollout"]["seed"]+i)
        control=None
        for j in range(locked["rollout"]["size"]):
            trace=[]
            tokens,old,_=generate_completion(policy,e.tokenizer,prefix,cfg,frozenset({e.eos}),trace)
            tops=[t.topk_ids[0] for t in trace]
            behavior=[t.logprob for t in trace]
            assert np.max(np.abs(np.asarray(old)-behavior))<3e-5
            valid=put(tokens,"native",j,behavior,tops,key,role,pr,row)
            if control is None and role=="final" and valid.sum()>=5:
                control=tokens,valid,j
        if control:
            tokens,valid,j=control
            for tag,edited in edit_variants(tokens,valid,e).items():
                put(edited,tag,j,None,None,key,"edit",pr,None)
        if (i+1)%8==0:
            print(f"Extracted {i+1}/{len(work)} prompt groups",flush=True)
    assert max_lp<.04
    prefix,tokens,state,embed=expected
    replay=reference_arrays(e,prefix,tokens,p,a,excluded)
    np.testing.assert_array_equal(replay[0],state)
    np.testing.assert_array_equal(replay[2],embed)
    np.savez(RUN/"transitions.npz",offsets=np.asarray(offsets),state_projection=matrix,
             action_projection=action_matrix,**{k:np.concatenate(v) for k,v in fields.items()})
    save(RUN/"transitions.json",{"episodes":meta,"excluded_token_ids":sorted(excluded),
                                 "weights_sha256":FILES["model.safetensors"],"projection_seed":FEATURE_SEED,
                                 "elapsed_seconds":time.perf_counter()-start,
                                 "max_behavior_teacher_logprob_error":max_lp,"teacher_top1_disagreements":top_diffs,
                                 "valid_natural_tokens":n_valid,"pad_projection_error":pad_error,
                                 "reference_and_action_probes_bit_identical":True,
                                 "feature_cache_sha256":file_sha(RUN/"transitions.npz"),
                                 "lock_sha256":file_sha(RUN/"lock.json"),**memory()})


if __name__=="__main__":
    main()
