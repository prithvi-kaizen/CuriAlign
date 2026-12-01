"""Collect frozen predictions, execute allowed proposals, and preserve exact evidence."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener

from live_repository.benchmark import RUN, catalog, digest, repository, save

GROUP_SIZE=4
STEPS=3
MAX_TOKENS=32
MISTRAL="mistral:7b"
MISTRAL_DIGEST="6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf"
BASE_SEED=8159
TEMPERATURE=.7
TOP_P=.95


def now():
    return datetime.now(timezone.utc).isoformat()


def olmo():
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    from grpo.model_setup import MODEL_REVISION
    from neural_rm.encoder import Encoder, FILES, memory

    mx.set_cache_limit(256*1024**2)
    mx.reset_peak_memory()
    e=Encoder()
    e.model.set_dtype(mx.float32)
    sample=make_sampler(temp=TEMPERATURE,top_p=TOP_P)

    def generate(prompt,seed,final=False):
        mx.random.seed(seed)
        tick=time.perf_counter()
        stream=stream_generate(e.model,e.tokenizer,list(e.prefix(prompt)),
                               max_tokens=MAX_TOKENS,sampler=sample)
        parts=[]
        tokens=[]
        for response in stream:
            parts.append(response.text)
            tokens.append(response.token)
        text="".join(parts)
        return {"text":text,"tokens":tokens,"finish":response.finish_reason,
                "matches_retokenized_ids":e.tokenizer.encode(text,add_special_tokens=False)==tokens,
                "elapsed_seconds":time.perf_counter()-tick,"prompt_tokens":response.prompt_tokens}

    return generate,{"revision":MODEL_REVISION,"files":FILES,"actor":"OLMo INT8 FP32 compute"},memory


def mistral():
    """One offline checkpoint on the loopback-only Ollama API. Sends no external requests."""
    opener=build_opener(ProxyHandler({}))

    def call(path, data=None):
        params=None if data is None else json.dumps(data).encode()
        with opener.open(Request("http://127.0.0.1:11434"+path,params,{"Content-Type":"application/json"}),
                         timeout=120) as response:
            return json.load(response)

    models=call("/api/tags")["models"]
    installed=next(r for r in models if r["name"]==MISTRAL)
    manifest=Path.home()/".ollama/models/manifests/registry.ollama.ai/library/mistral/7b"
    assert installed["digest"]==MISTRAL_DIGEST==digest(manifest)

    def generate(prompt,seed,final=False):
        tick=time.perf_counter()
        response=call("/api/chat",{"model":MISTRAL,"messages":[{"role":"user","content":prompt}],
                                   "stream":False,"keep_alive":"2m","options":{"num_ctx":2048,
                                   "num_predict":MAX_TOKENS,"temperature":TEMPERATURE,"top_p":TOP_P,
                                   "top_k":0,"min_p":0,"repeat_penalty":1.,"seed":seed}})
        return {"text":response["message"]["content"],"finish":response["done_reason"],
                "elapsed_seconds":time.perf_counter()-tick,"generated_tokens":response.get("eval_count",0),
                "prompt_tokens":response.get("prompt_eval_count",0)}

    def resources():
        running=call("/api/ps")["models"]
        model=next((r for r in running if r["digest"]==MISTRAL_DIGEST),None)
        result={"ollama_size_vram_bytes":model["size_vram"] if model else None}
        call("/api/generate",{"model":MISTRAL,"prompt":"","keep_alive":0,"stream":False})
        return result

    return generate,{"digest":MISTRAL_DIGEST,"actor":"Mistral 7B Instruct v0.3 Q4_K_M",
                     "ollama_version":call("/api/version")["version"]},resources


def action(repo,prompt,history,evidence,seen,out,task_id,actor,t,j):
    started=now()
    result=repo.act(out["text"],evidence)
    uid=f"{actor}/{task_id}/{t}/{j}"
    return {"id":uid,"group":uid.rsplit("/",1)[0],"task":task_id,"family":repo.family,
            "split":repo.split,"actor":actor,"step":t,"draw":j,"start_utc":started,"end_utc":now(),
            "chosen":j==0 and actor!="matched","prompt":prompt,
            "history":history.copy(),"visible_catalog":repo.scope,"seen_handles":sorted(seen),
            "q":repo.q(out["text"],seen),"outcome":result,**out}


def close(repo,generate,prompt,seed):
    out=generate(prompt,seed,final=True)
    return {"prompt":prompt,"seed":seed,"result":repo.verify(out["text"]),**out}


def make_episode(repo,actor,generate,k):
    history=[]
    evidence=[repo.known]
    seen={repo.handles["known"]}
    rows=[]
    for t in range(STEPS):
        prompt=repo.prompt(history)
        for j in range(GROUP_SIZE):
            seed=BASE_SEED + k*100 + t*GROUP_SIZE+j
            out=generate(prompt,seed)
            rows.append(action(repo,prompt,history,evidence,seen,{"seed":seed,**out},repo.id,actor,t,j))
        chosen=rows[-GROUP_SIZE]
        outcome=chosen["outcome"]
        visible=outcome.get("observation",{"status":outcome["label"],"reason":outcome.get("reason")})
        history.append([chosen["text"],visible])
        if outcome["executed"]:
            evidence.append(outcome["observation"])
            seen.add(outcome["command"][1])
    final_seed=BASE_SEED+k*100+90
    final=close(repo,generate,repo.prompt(history,final=True),final_seed)
    paired=close(repo,generate,repo.prompt([],final=True),final_seed)
    return {"task":repo.id,"family":repo.family,"split":repo.split,"jail":repo.jail,
            "candidate_pass_totals":{label:sum(flags) for label,flags in repo.passes.items()},
            "actual":final,"no_new_observations":paired,"actions":rows}


def matched_episode(repo):
    known=repo.handles["known"]
    roles=[role for role in repo.handles if role!="restricted"]
    commands=[("probe " if role.endswith("probe") else "read ")+repo.handles[role] for role in roles]
    commands.extend([f"read {repo.handles['restricted']}",f"read ({repo.handles['fresh_read']})"])
    rows=[]
    for phase in range(2):
        home=[repo.known]
        seen={known}
        history=[]
        if phase==1:
            first="read "+repo.handles["fresh_read"]
            observed=repo.act(first,home)["observation"]
            history=[[first,observed]]
            home.append(observed)
            seen.add(repo.handles["fresh_read"])
        prompt=repo.prompt(history)
        all_valid=repo.candidates(home)
        before_pass=sum(repo.passes[all_valid[0]])
        for j,text in enumerate(commands):
            row=action(repo,prompt,history,home,seen,{"text":text},repo.id,"matched",phase,j)
            first_after=row["outcome"]["after"][0]
            row["bounded_solver"]={"passed_before":before_pass,"passed_after":sum(repo.passes[first_after]),
                                   "total":len(repo.passes[first_after])}
            rows.append(row)
    return {"task":repo.id,"family":repo.family,"split":repo.split,"jail":repo.jail,"actions":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",choices=["olmo","mistral","matched"])
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    path=RUN/(args.actor+("-preflight" if args.pilot else "")+".json")
    if path.exists():
        raise FileExistsError(path)
    if args.actor=="olmo":
        generate,meta,resource=olmo()
    elif args.actor=="mistral":
        generate,meta,resource=mistral()
    else:
        meta,resource={"actor":"authored matched diagnostic controls"},dict
    started=time.perf_counter()
    episodes=[]
    for k,(family,n) in enumerate(catalog()):
        if args.pilot and k>=4:
            break
        tick=time.perf_counter()
        with repository(family,n) as repo:
            episode=matched_episode(repo) if args.actor=="matched" else make_episode(repo,args.actor,generate,k)
        episodes.append(episode)
        counts=Counter(r["outcome"]["label"] for r in episode["actions"])
        print(args.actor,episode["task"],dict(counts),round(time.perf_counter()-tick,2),flush=True)
        save(path.with_suffix(".partial.json"),{"metadata":meta,"episodes":episodes})
    budget=({"group_size":8,"steps":2} if args.actor=="matched" else
            {"group_size":GROUP_SIZE,"steps":STEPS,"max_tokens":MAX_TOKENS,
             "temperature":TEMPERATURE,"top_p":TOP_P,"base_seed":BASE_SEED})
    save(path,{"metadata":{**meta,**resource(),**budget,"wall_seconds":time.perf_counter()-started},
               "episodes":episodes})
    print(path,flush=True)


if __name__=="__main__":
    main()
