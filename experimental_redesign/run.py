"""Collect locked free and menu-conditioned frozen Olmo 3 inference traces."""

import argparse
from datetime import datetime, timezone
import gzip
import importlib.metadata
import os
from pathlib import Path
import resource
import time

from actor_qualification.run import digest, pin
from actor_requalification.token_history import append_environment, decode
from experimental_redesign.benchmark import SYSTEM, REPAIR_STAGE, audit, catalog, choose, menus
from live_repository.benchmark import dump, save

TEMPERATURE = .7
TOP_P = 1.0
OUTPUT_CEILING = 12
CONTEXT_CEILING = 2048
ROOT = Path(__file__).resolve().parent


def lock():
    path = ROOT/'LOCK.sha256'
    for line in path.read_text().splitlines():
        value, name = line.split(maxsplit=1)
        if value != digest(ROOT.parent/name):
            raise ValueError(f'Preregistered file changed: {name}')
    return digest(path)


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tools=None, add_generation_prompt=True, tokenize=False)


class Model:
    def __init__(self, source, representation):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.info = pin('olmo3',source)
        free,total = torch.cuda.mem_get_info()
        if representation == 'bf16' and free < 17*1024**3:
            raise RuntimeError('BF16 allocation has less than 17 GiB free')
        self.info.update(initial_free_bytes=free,initial_total_bytes=total,
                         device=str(torch.cuda.get_device_properties(0)),torch_cuda=torch.version.cuda)
        torch.cuda.reset_peak_memory_stats()
        self.tokenizer = AutoTokenizer.from_pretrained(source,local_files_only=True)
        settings = {}
        package_names = ['torch','transformers','accelerate']
        if representation == 'nf4':
            settings['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            package_names.append('bitsandbytes')
        self.model = AutoModelForCausalLM.from_pretrained(
            source,dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True,**settings,
        ).eval()
        if representation == 'nf4' and not getattr(self.model,'is_loaded_in_4bit',False):
            raise RuntimeError('Expected 4-bit model')
        torch.cuda.synchronize()
        self.eos = set(self.model.generation_config.eos_token_id)
        self.eos.add(self.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        self.info.update(stop_ids=sorted(self.eos),template_sha256=digest(source/'chat_template.jinja'),
                         packages={name:importlib.metadata.version(name) for name in package_names})

    def generate(self, ids, menu, condition, seed):
        torch = self.torch
        if len(ids) > CONTEXT_CEILING:
            raise ValueError('Prompt exceeded the registered cap')
        prompt = torch.tensor([ids],device='cuda')
        torch.manual_seed(seed)
        distribution = {}
        tick = time.perf_counter()
        with torch.inference_mode():
            if condition == 'free':
                sequence = self.model.generate(
                    prompt, attention_mask=torch.ones_like(prompt),do_sample=True,
                    temperature=TEMPERATURE,top_p=TOP_P,top_k=0,repetition_penalty=1,
                    max_new_tokens=OUTPUT_CEILING,eos_token_id=sorted(self.eos),pad_token_id=min(self.eos),
                )[0,len(ids):].tolist()
            else:
                keys = sorted(dict(menu))
                one_token = [self.tokenizer.encode(key,add_special_tokens=False) for key in keys]
                if any(len(candidate)!=1 for candidate in one_token):
                    raise ValueError('Expected one token per menu identifier')
                ids_allowed = [candidate[0] for candidate in one_token]
                logits = self.model(prompt,use_cache=False,logits_to_keep=1).logits[0,-1,ids_allowed]
                scaled = logits.float().unsqueeze(0)/TEMPERATURE
                if not torch.isfinite(scaled).all().item():
                    raise FloatingPointError('Non-finite restricted logits')
                probability = scaled.softmax(-1).squeeze(0)
                index = int(torch.multinomial(probability,1).item())
                sequence = [ids_allowed[index]]
                distribution = dict(zip(keys,probability.tolist()))
        assistant = list(sequence)
        while assistant and assistant[-1] in self.eos:
            assistant.pop()
        return {'text':decode(self.tokenizer,assistant),'ids':sequence,
                'finish':'selected' if condition=='constrained' else
                         'stop' if sequence and sequence[-1] in self.eos else 'length',
                'probabilities':distribution,'seed':seed,'seconds':time.perf_counter()-tick}


def history(tokenizer, eos, messages, prefix, ids, action_reply, payload):
    following = render(tokenizer,[*messages,
                                  {'role':'assistant','content':action_reply['text']},
                                  {'role':'tool','content':payload},
                                  {'role':'user','content':REPAIR_STAGE}])
    suffix_ids = append_environment(tokenizer,prefix,ids,action_reply['ids'],eos,following)
    expected = ids + list(action_reply['ids'])
    while expected and expected[-1] in eos:
        expected.pop()
    if suffix_ids[:len(expected)] != expected:
        raise ValueError('Live prompt lost previously sampled IDs')
    return following,suffix_ids,tokenizer.encode(following,add_special_tokens=False)!=suffix_ids


def repair(actor, fixture, messages, prefix, ids, outcome, reply, repair_menu, condition, seed):
    try:
        prompt,next_ids,canonical_differs = history(
            actor.tokenizer,actor.eos,messages,prefix,ids,reply,outcome['payload']
        )
    except ValueError as error:
        return {'history_error':str(error),'passed':False,'valid':False}
    result = actor.generate(next_ids,repair_menu,condition,seed)
    selected = choose(result['text'],repair_menu)
    return {**result,'prompt':prompt,'prompt_ids':next_ids,'canonical_differs':canonical_differs,
            'history_exact':True,'selected':selected,'valid':selected is not None,
            'passed':fixture.task.verify(selected) if selected else False}


def episode(actor, fixture, index, permutation, draw, kind):
    action_menu,repair_menu = menus(index,permutation)
    messages = [{'role':'system','content':SYSTEM},
                {'role':'user','content':fixture.user_message(action_menu,repair_menu)}]
    prompt = render(actor.tokenizer,messages)
    ids = actor.tokenizer.encode(prompt,add_special_tokens=False)
    row = {'task':fixture.task.id,'family':fixture.task.family,'regime':fixture.regime,
           'permutation':permutation,'draw':draw,'useful':fixture.useful,'truth':fixture.task.truth,
           'action_menu':action_menu,'repair_menu':repair_menu,'prompt':prompt,'prompt_ids':ids,'kind':kind}
    seed = 710321+index*31+draw
    if kind=='intervention':
        key = next(code for code,action in action_menu if action==fixture.useful)
        reply = {'text':key,'ids':actor.tokenizer.encode(key,add_special_tokens=False)}
        labels = ('decisive','redundant','absent')
        sources = dict(zip(labels,(fixture.useful,fixture.cache,'skip')))
        offset = (index+permutation)%3
        row['scripted_action'] = reply
        row['branches'] = {}
        for label in labels[offset:]+labels[:offset]:
            outcome = fixture.transition(sources[label])
            row['branches'][label] = {
                'outcome':outcome,
                'repair':repair(actor,fixture,messages,prompt,ids,outcome,reply,repair_menu,
                                'constrained',seed+20000),
            }
    else:
        reply = actor.generate(ids,action_menu,kind,seed)
        selected = choose(reply['text'],action_menu)
        outcome = fixture.transition(selected)
        row['action'] = {**reply,'selected':selected,'valid':selected is not None,
                         'denied_mention':audit(reply['text'],action_menu)}
        row['outcome'] = outcome
        row['repair'] = repair(actor,fixture,messages,prompt,ids,outcome,reply,repair_menu,kind,seed+10000)
    return row


def profile_event_counts(rows):
    values = []
    for row in rows:
        if row['kind']=='intervention':
            values.extend(branch['repair'] for branch in row['branches'].values())
        else:
            values.extend([row['action'],row['repair']])
    values = [item for item in values if 'seconds' in item]
    return {'model_requests':len(values),'generated_ids':sum(len(x['ids']) for x in values),
            'request_seconds':sum(x['seconds'] for x in values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('representation',choices=('bf16','nf4'))
    parser.add_argument('--model',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    checksum = lock()
    args.output.mkdir(parents=True,exist_ok=True)
    trace = args.output/(args.representation+'.jsonl.gz')
    summary = args.output/(args.representation+'.json')
    if trace.exists() or summary.exists():
        raise FileExistsError('Use a fresh output directory')
    started = datetime.now(timezone.utc).isoformat()
    tick = time.perf_counter()
    actor = Model(args.model,args.representation)
    load = time.perf_counter()-tick
    tick = time.perf_counter()
    rows = []
    with gzip.open(trace,'xt') as stream:
        for index,fixture in enumerate(catalog()):
            for permutation in range(2):
                for draw in range(2):
                    for condition in (('free','constrained') if index%2==0 else ('constrained','free')):
                        row = episode(actor,fixture,index,permutation,draw,condition)
                        rows.append(row)
                        stream.write(dump(row)+'\n')
                row = episode(actor,fixture,index,permutation,0,'intervention')
                rows.append(row)
                stream.write(dump(row)+'\n')
            stream.flush()
            print(args.representation,fixture.task.id,len(rows),flush=True)
    save(summary,{
        'representation':args.representation,'lock_sha256':checksum,'trace_sha256':digest(trace),
        'started_utc':started,'rows':len(rows),'load_seconds':load,'panel_seconds':time.perf_counter()-tick,
        'source':actor.info,'slurm_id':os.environ.get('SLURM_JOB_ID'),
        'cuda_peak_allocated_bytes':actor.torch.cuda.max_memory_allocated(),
        'cuda_peak_reserved_bytes':actor.torch.cuda.max_memory_reserved(),
        'host_process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        **profile_event_counts(rows),
    })


if __name__=='__main__':
    main()
