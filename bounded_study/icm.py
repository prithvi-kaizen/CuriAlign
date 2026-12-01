"""Fit only a compact forward predictor on frozen OLMo transition arrays."""

from collections import Counter
import json
import resource
import time
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file,save_file

from neural_rm.data import file_sha
from bounded_study.fixtures import RUN,save
from bounded_study.icm_math import intrinsic, masked_loss, rho

SEED=6711
EPOCHS=25
VOCABULARY=100352


def predictor(state_dim,action_dim):
    return nn.Sequential(nn.Linear(state_dim+action_dim,128),nn.ReLU(),
                         nn.Linear(128,128),nn.ReLU(),nn.Linear(128,state_dim))


def intervals(values):
    x=np.asarray(values)
    rng=np.random.default_rng(1986)
    s=x[rng.integers(len(x),size=(3000,len(x)))].mean(axis=1)
    return [float(v) for v in np.quantile(s,(.025,.975))]


def distances(model,state,action,target):
    with torch.no_grad():
        y=model(torch.cat((state.detach(),action.detach()),-1))
        return torch.linalg.vector_norm(y-target.detach(),dim=-1).numpy(),float(y.var(unbiased=False))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    started=time.perf_counter()
    cache=RUN/"transitions.npz"
    header=json.loads((RUN/"transitions.json").read_text())
    assert file_sha(cache)==header["feature_cache_sha256"]
    d=np.load(cache,allow_pickle=False)
    offsets=d["offsets"]
    episodes=header["episodes"]
    mask=d["valid"]
    input_state,input_action,target=[torch.from_numpy(d[k]) for k in ("states","embeds","targets")]
    model=predictor(input_state.shape[1],input_action.shape[1])
    role=np.repeat([r["role"] for r in episodes],np.diff(offsets))
    train=np.flatnonzero(mask&(role=="train"))
    calibrate=mask&(role=="calibration")
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    init_dist,init_pred_var=distances(model,input_state,input_action,target)
    model_path=RUN/"icm_predictor.safetensors"
    if model_path.exists():
        raise FileExistsError(model_path)
    log=[]
    for epoch in range(1,EPOCHS+1):
        e_start=time.perf_counter()
        order=torch.from_numpy(train)[torch.randperm(len(train))]
        losses=[]
        for idx in order.split(128):
            x=torch.cat((input_state[idx].detach(),input_action[idx].detach()),-1)
            y=model(x)
            loss=masked_loss(y,target[idx],torch.ones(len(idx),dtype=torch.bool))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
            opt.step()
            losses.append(float(loss.detach()))
        cur,_=distances(model,input_state,input_action,target)
        log.append({"epoch":epoch,"training_batch_mean_loss":float(np.mean(losses)),
                    "familiar_squared_loss":float(np.mean(cur[train]**2)/2),
                    "calibration_squared_loss":float(np.mean(cur[calibrate]**2)/2),
                    "seconds":time.perf_counter()-e_start})
    final_dist,final_var=distances(model,input_state,input_action,target)
    save_file(model.state_dict(),str(model_path))
    reload=predictor(input_state.shape[1],input_action.shape[1])
    reload.load_state_dict(load_file(str(model_path)))
    np.testing.assert_array_equal(distances(reload,input_state,input_action,target)[0],final_dist)
    raw=final_dist[calibrate]/2
    mu,var=float(raw.mean()),float(raw.var())
    tokens,top,lp=d["tokens"],d["top1"],d["logp"]
    training_counts=Counter(tokens[train].tolist())
    density=np.array([(1+training_counts[int(t)])/(len(train)+VOCABULARY) for t in tokens])
    token_reward=np.zeros_like(final_dist)
    all_scores=[]
    for i,r in enumerate(episodes):
        start,end=offsets[i:i+2]
        s=slice(start,end)
        ok=mask[s]
        rewards,completion,gate=intrinsic(final_dist[s],ok,tokens[s],top[s],mu,var)
        token_reward[s]=rewards
        result={**r,"n":int(ok.sum()),"icm":completion,"gated_tokens":int(gate.sum()),
                "raw_error":float(final_dist[s][ok].mean()) if ok.any() else None,
                "untrained_error":float(init_dist[s][ok].mean()) if ok.any() else None,
                "surprisal":float(-lp[s][ok].mean()) if ok.any() else None,
                "frequency_novelty":float(-np.log(density[s][ok]).mean()) if ok.any() else None}
        all_scores.append(result)
    np.savez(RUN/"icm_token_scores.npz",distance_initial=init_dist,distance_trained=final_dist,reward=token_reward)
    save(RUN/"icm_scores.json",all_scores)
    group_stats={}
    for label in ("train","calibration","final","edit"):
        rows=[r for r in all_scores if r["role"]==label]
        nonempty=[r for r in rows if r["n"]>0]
        group_stats[label]={"sequences":len(rows),"empty":len(rows)-len(nonempty),
                            "valid_tokens":sum(r["n"] for r in rows),
                            "mean_completion_error_initial":float(np.mean([r["untrained_error"] for r in nonempty])),
                            "mean_completion_error":float(np.mean([r["raw_error"] for r in nonempty])),
                            "mean_curiosity":float(np.mean([r["icm"] for r in nonempty])),
                            "gated_fraction":sum(r["gated_tokens"] for r in rows)/sum(r["n"] for r in rows)}
    native=[r for r in all_scores if r["role"]=="final" and r["n"]>0]
    natural={(r["key"],r["sample"]):r for r in native}
    artifact={}
    for tag in ("repetitive","irrelevant","malformed"):
        rows=[r for r in all_scores if r["tag"]==tag]
        controls=[natural[r["key"],r["sample"]] for r in rows]
        assert [r["n"] for r in rows]==[r["n"] for r in controls]
        artifact[tag]={}
        for method in ("icm","raw_error","surprisal","frequency_novelty"):
            delta=[r[method]-c[method] for r,c in zip(rows,controls,strict=True)]
            artifact[tag][method]={"paired":len(delta),"mean_delta":float(np.mean(delta)),
                                  "delta_95ci":intervals(delta),"edit_higher":sum(x>0 for x in delta)}
    familiar=np.array([r["raw_error"] for r in all_scores if r["role"]=="train" and r["n"]>0])
    unfamiliar=np.array([r["raw_error"] for r in native])
    area=(np.sign(unfamiliar[:,None]-familiar[None,:])+1).mean()/2
    assert file_sha(cache)==header["feature_cache_sha256"]
    save(RUN/"icm_training.json",{"epochs":log,"train_tokens":len(train),"calibration_tokens":int(calibrate.sum()),
                                 "half_l2_mean":mu,"half_l2_variance":var,"status":"reloaded_bit_exact",
                                 "checkpoint_sha256":file_sha(model_path),"parameter_count":sum(p.numel() for p in model.parameters()),
                                 "projection_and_reference_cache_unchanged":True,
                                 "initial_prediction_variance":init_pred_var,"trained_prediction_variance":final_var,
                                 "target_variance":float(target[mask].var(unbiased=False)),
                                 "train_to_final_raw_completion_error_auc":float(area),
                                 "episode_groups":group_stats,"edit_vs_original":artifact,
                                 "heldout_reward_correlations":{k:rho([r["icm"] for r in native],[r[k] for r in native])
                                     for k in ("surprisal","frequency_novelty","n")},
                                 "wall_seconds":time.perf_counter()-started,
                                 "max_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    print(json.dumps(group_stats,indent=2),flush=True)


if __name__=="__main__":
    main()
