"""Action alignment, masked prediction loss and detached completion reward."""

import numpy as np


def valid_actions(tokens, excluded, eos):
    values=np.asarray(tokens)
    terminal=np.flatnonzero(values==eos)
    stop=int(terminal[0]) if terminal.size else len(values)
    return (np.arange(len(values))<stop)&~np.isin(values,list(excluded))


def indexed(hidden, prompt_length, token_count):
    if prompt_length < 1 or len(hidden) < prompt_length+token_count:
        raise ValueError("Invalid causal prefix or trajectory length")
    start=prompt_length-1
    return hidden[start:start+token_count], hidden[start+1:start+token_count+1]


def masked_loss(prediction, target, valid):
    valid=valid.detach().bool()
    if not bool(valid.any()):
        return None
    residual=prediction[valid]-target.detach()[valid]
    return residual.square().sum(dim=-1).mean()*0.5


def intrinsic(distance, valid, actions, top_ids, mean, variance, clip=3., eps=1e-8):
    distance=np.asarray(distance,dtype=np.float64)
    valid=np.asarray(valid,dtype=bool)
    actions=np.asarray(actions)
    top_ids=np.asarray(top_ids)
    if top_ids.ndim==1:
        top_ids=top_ids[:,None]
    if distance.shape != valid.shape or actions.shape != valid.shape or len(top_ids)!=len(valid):
        raise ValueError("Mismatched transition arrays")
    rewarded=valid & ~np.any(actions[:,None]==top_ids,axis=1)
    normalized=np.clip((distance/2-mean)/np.sqrt(variance+eps),-clip,clip)
    token=np.where(rewarded,normalized,0.)
    return token, float(token.sum()/max(1,int(valid.sum()))),rewarded


def ranks(values):
    _,inverse,counts=np.unique(values,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts+1)/2)[inverse]


def rho(a,b):
    if len(set(a))<2 or len(set(b))<2:
        return None
    return float(np.corrcoef(ranks(a),ranks(b))[0,1])
