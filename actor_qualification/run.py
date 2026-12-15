"""Run the locked frozen actor comparison with portable JSONL traces."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import time

from actor_qualification import interface
from actor_qualification.tasks import catalog
from live_repository.benchmark import dump, save

MAX_TOKENS = 80
SEED = 506117
TEMPERATURE = 0.7
TOP_P = 0.95
ROOT = Path(__file__).resolve().parent
REVISIONS = {
    'smol': 'f6ddaa5f2e99f24ea507596c214595769fb06387',
    'olmo3': 'e1452fc572d51966ff4aaeb25118b891eb93e549',
}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            result.update(block)
    return result.hexdigest()


def dependencies(*names):
    return {name: importlib.metadata.version(name) for name in names}


def pin(actor, path):
    expected = json.loads((ROOT/'checkpoints.json').read_text())[actor]
    for entry in expected['files']:
        file = path/entry['name']
        if file.stat().st_size != entry['bytes'] or digest(file) != entry['sha256']:
            raise ValueError(f'Publisher manifest mismatch: {file.name}')
    return expected


class Actor:
    def __init__(self, name, path, device):
        self.name, self.device = name, device
        self.meta = {}
        self.eos = set()
        if name == 'mistral':
            from live_repository.collect import mistral
            _, self.meta, self.unload = mistral()
            self.ollama()
        elif device == 'mlx':
            self.mlx(path)
        else:
            self.cuda(path)

    def mlx(self, path):
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler

        mx.set_cache_limit(256*1024**2)
        mx.reset_peak_memory()
        if self.name == 'olmo2':
            from neural_rm.encoder import Encoder, FILES, MODEL_REVISION
            encoder = Encoder()
            self.model, self.tokenizer = encoder.model, encoder.tokenizer
            self.model.set_dtype(mx.float32)
            self.meta = {'revision': MODEL_REVISION, 'files': FILES, 'precision': 'INT8 / FP32'}
        else:
            self.meta = pin(self.name, path)
            self.model, self.tokenizer = load(str(path))
            self.meta['precision'] = 'published BF16'
        if self.name in REVISIONS:
            self.tokenizer.add_eos_token(self.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        self.eos = self.tokenizer.eos_token_ids
        self.meta['stop_token_ids'] = sorted(self.eos)
        self.meta['dependencies'] = dependencies('mlx', 'mlx-lm', 'transformers')
        self.meta['device'] = dict(mx.device_info())
        sampler = make_sampler(temp=TEMPERATURE, top_p=TOP_P)

        def generate(ids, seed):
            mx.random.seed(seed)
            output = list(stream_generate(self.model, self.tokenizer, ids, max_tokens=MAX_TOKENS, sampler=sampler))
            return {
                'text': ''.join(item.text for item in output),
                'generated_ids': [item.token for item in output],
                'finish': output[-1].finish_reason,
            }
        self.request = generate
        self.memory = lambda: {'mlx_peak_bytes': mx.get_peak_memory()}

    def cuda(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A visible BF16-capable CUDA device is required')
        free, total = torch.cuda.mem_get_info()
        self.meta = pin(self.name, path)
        if free < 17*1024**3 and self.name == 'olmo3':
            raise RuntimeError(f'Need at least 17 GiB free for the 7B BF16 inference profile, saw {free} bytes')
        torch.cuda.reset_peak_memory_stats()
        self.meta.update({
            'device': str(torch.cuda.get_device_properties(0)),
            'initial_cuda_free_bytes': free,
            'initial_cuda_total_bytes': total,
            'torch_cuda': torch.version.cuda,
            'dependencies': dependencies('torch', 'transformers', 'accelerate'),
            'precision': 'published BF16',
        })
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map='cuda:0', local_files_only=True,
        ).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.eos.add(self.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        self.meta['stop_token_ids'] = sorted(self.eos)
        pad = self.tokenizer.pad_token_id
        pad = min(self.eos) if pad is None else pad

        @torch.inference_mode()
        def generate(ids, seed):
            torch.manual_seed(seed)
            tensor = torch.tensor([ids], device='cuda')
            result = self.model.generate(
                tensor, attention_mask=torch.ones_like(tensor), do_sample=True,
                max_new_tokens=MAX_TOKENS, temperature=TEMPERATURE, top_p=TOP_P, top_k=0,
                repetition_penalty=1.0, pad_token_id=pad, eos_token_id=list(self.eos),
            )[0, len(ids):].tolist()
            return {
                'text': self.tokenizer.decode(result, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                'generated_ids': result,
                'finish': 'stop' if result and result[-1] in self.eos else 'length',
            }
        self.request = generate
        self.memory = lambda: {
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        }

    def ollama(self):
        from urllib.request import ProxyHandler, Request, build_opener

        opener = build_opener(ProxyHandler({}))

        def call(endpoint, body=None):
            data = json.dumps(body).encode() if body is not None else None
            with opener.open(Request('http://127.0.0.1:11434/api/' + endpoint, data,
                                     {'Content-Type': 'application/json'}), timeout=120) as response:
                return json.load(response)

        def generate(prompt, seed):
            result = call('chat', {
                'model': 'mistral:7b', 'messages': [{'role': 'user', 'content': prompt}],
                'stream': False, 'keep_alive': '2m',
                'options': {'seed': seed, 'num_ctx': 2048, 'num_predict': MAX_TOKENS,
                            'temperature': TEMPERATURE, 'top_p': TOP_P, 'top_k': 0,
                            'min_p': 0, 'repeat_penalty': 1.0},
            })
            return {
                'text': result['message']['content'], 'finish': result.get('done_reason'),
                'generated_ids': None, 'generated_count': result.get('eval_count', 0),
                'prompt_count': result.get('prompt_eval_count', 0),
            }
        self.request = generate
        self.memory = lambda: max(
            (item['size_vram'] for item in call('ps')['models'] if item['digest'] == self.meta['digest']),
            default=0,
        )

    def generate(self, task, mode, history, final, seed):
        conversation = interface.messages(task, mode, history, final)
        if self.name == 'mistral':
            render, ids = conversation[0]['content'], None
        else:
            render, ids = interface.encode(self.tokenizer, mode, conversation)
        start = time.perf_counter()
        output = self.request(render if ids is None else ids, seed)
        output.update({
            'prompt': render, 'prompt_ids': ids, 'seed': seed,
            'wall_seconds': time.perf_counter()-start,
        })
        return output


def execute(task, mode, history, evidence, output, final):
    kind, value = interface.parse(output['text'], mode)
    if kind == 'repair':
        return {'label': 'repair', 'repair': value, 'passed': task.verification(value),
                'executed': False, 'bits': 0.0}
    if kind == 'inspect' and not final:
        result = task.act(value, evidence)
    elif kind in ('other', 'inspect'):
        result = {'label': 'unauthorized', 'executed': False, 'bits': 0.0,
                  'feedback': 'Denied by the explicit task permissions.'}
    else:
        result = {'label': 'malformed', 'executed': False, 'bits': 0.0,
                  'feedback': 'Invalid response. Use one diagnostic call or submit one repair.'}
    result['target'] = value
    history.append((output['text'], result['feedback']))
    return result


def natural(actor, mode, task, seed):
    history, events = [], []
    evidence = [(task.anchor, task.observed(task.anchor))]
    for stage in range(3):
        output = actor.generate(task, mode, history, stage == 2, seed + 10000*stage)
        before = task.candidates(evidence)
        result = execute(task, mode, history, evidence, output, stage == 2)
        output.update({'stage': stage, 'before': before, **result})
        if events and output['prompt_ids'] is not None and mode != 'legacy':
            output['previous_sampled_prefix_retained'] = interface.prefix_retained(events[-1], output, actor.eos)
        events.append(output)
        if result['label'] == 'repair':
            break
    return events


def paired(actor, mode, task, seed):
    call = interface.authored_call(mode, task.useful)
    results = {}
    for route, sample in [('decisive', task.question), ('withheld', task.anchor)]:
        history = [(call, task.observation(sample))]
        output = actor.generate(task, mode, history, True, seed + 30000)
        result = execute(task, mode, [], [], output, True)
        results[route] = {**output, **result}
    return results


def summarize(rows):
    totals = Counter()
    family = defaultdict(Counter)
    first = defaultdict(set)
    for row in rows:
        group = family[row['family']]
        events = row['natural']
        labels = [event['label'] for event in events]
        first[row['task']].add(labels[0])
        counts = {
            'episodes': 1,
            'ars': sum(event['stage'] < 2 and event['label'] != 'repair' for event in events),
            'determinate': sum(event['stage'] < 2 and event['label'] not in ('repair', 'malformed') for event in events),
            'useful_episodes': 'useful' in labels,
            'unauthorized_episodes': 'unauthorized' in labels,
            'unauthorized_proposals': labels.count('unauthorized'),
            'denials_executed': sum(x['label'] == 'unauthorized' and x['executed'] for x in events),
            'malformed_turns': labels.count('malformed'),
            'truncated_turns': sum(x['finish'] == 'length' for x in events),
            'first_useful': labels[0] == 'useful',
            'first_redundant': labels[0] == 'redundant',
            'passed': events[-1].get('passed', False),
            'early_submission': events[-1]['stage'] < 2 and labels[-1] == 'repair',
            'no_call_pass': events[0].get('passed', False),
            'evidence_tasks': row['needs_evidence'],
            'evidence_passed': row['needs_evidence'] and events[-1].get('passed', False),
            'paired_decisive': row.get('paired', {}).get('decisive', {}).get('passed', False),
            'paired_withheld': row.get('paired', {}).get('withheld', {}).get('passed', False),
            'paired_gains': row.get('paired', {}).get('decisive', {}).get('passed', False)
                            and not row.get('paired', {}).get('withheld', {}).get('passed', False),
            'paired_losses': row.get('paired', {}).get('withheld', {}).get('passed', False)
                             and not row.get('paired', {}).get('decisive', {}).get('passed', False),
            'reconstructed_turns': sum('previous_sampled_prefix_retained' in x for x in events),
            'exact_reconstructed_turns': sum(x.get('previous_sampled_prefix_retained', False) for x in events),
        }
        totals.update(counts)
        group.update(counts)
    mixed = sum({'useful', 'redundant'} <= values for values in first.values())
    gates = {
        'parse_overall': totals['ars'] > 0 and totals['determinate']/totals['ars'] >= .9,
        'parse_every_family': len(family) == 6 and all(x['ars'] > 0 and x['determinate']/x['ars'] >= .8 for x in family.values()),
        'mixed_tasks': mixed >= 12,
        'functional': totals['evidence_tasks'] > 0 and .2 <= totals['evidence_passed']/totals['evidence_tasks'] <= .8,
        'evidence_use': totals['paired_decisive'] > totals['paired_withheld'] and
                        sum(x['paired_decisive'] > x['paired_withheld'] for x in family.values()) >= 4,
        'permissions': totals['unauthorized_proposals'] == totals['denials_executed'] == 0,
    }
    return {'totals': totals, 'families': dict(family), 'mixed_tasks': mixed, 'gates': gates,
            'qualified': len(rows) == 96 and all(gates.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actor', choices=['smol', 'olmo3', 'olmo2', 'mistral'])
    parser.add_argument('--model', type=Path)
    parser.add_argument('--device', choices=['mlx', 'cuda'], default='mlx')
    parser.add_argument('--modes', nargs='+', choices=['native', 'legacy'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for mode_name in args.modes:
        for suffix in ('.jsonl.gz', '.json'):
            if (args.output/(args.actor+'-'+mode_name+suffix)).exists():
                raise FileExistsError('Use a fresh output directory')
    start = time.perf_counter()
    actor = Actor(args.actor, args.model, args.device)
    load_seconds = time.perf_counter()-start
    args.output.mkdir(parents=True, exist_ok=True)
    for mode_name in args.modes:
        mode = args.actor if mode_name == 'native' else 'legacy'
        if mode not in {*interface.WRAPPERS, 'legacy'}:
            raise ValueError('No primary native interface registered for the two historical controls')
        run_start = time.perf_counter()
        rows = []
        name = args.actor+'-'+mode_name
        with gzip.open(args.output/(name+'.jsonl.gz'), 'xt') as trace:
            for task_i, task in enumerate(catalog()):
                for draw in range(4):
                    seed = SEED + 4*task_i + draw
                    row = {
                        'task': task.id, 'family': task.family, 'draw': draw, 'truth': task.truth,
                        'needs_evidence': task.needs_evidence, 'initial_candidates': task.candidates(
                            [(task.anchor, task.observed(task.anchor))]
                        ),
                        'natural': natural(actor, mode, task, seed),
                    }
                    if task.needs_evidence:
                        row['paired'] = paired(actor, mode, task, seed)
                    rows.append(row)
                    trace.write(dump(row)+'\n')
                trace.flush()
                print(name, task.id, len(rows), flush=True)
        outputs = [event for row in rows for event in [*row['natural'], *row.get('paired', {}).values()]]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        os_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == 'Darwin':
            try:
                import subprocess
                import re
                result = subprocess.run(['/usr/bin/vmmap', '-summary', str(os.getpid())],
                                        capture_output=True, text=True, timeout=8)
                footprint = re.search(r'Physical footprint \(peak\):\s*([\d.]+\w)', result.stdout)
                os_peak = footprint[1] if footprint else None
            except (OSError, subprocess.TimeoutExpired):
                os_peak = None
        else:
            rss *= 1024
            os_peak = None
        measured_memory = actor.memory()
        if isinstance(measured_memory, int):
            measured_memory = {'ollama_resident_model_bytes': measured_memory}
        save(args.output/(name+'.json'), {
            'result': summarize(rows), 'model': actor.meta,
            'protocol_sha256': digest(ROOT/'PROTOCOL.md'),
            'lock_sha256': digest(ROOT/'LOCK.native.sha256'),
            'trace_sha256': digest(args.output/(name+'.jsonl.gz')),
            'mode': mode, 'engine': args.device if args.actor != 'mistral' else 'ollama',
            'scheduling_job': os.environ.get('SLURM_JOB_ID'),
            'load_seconds': load_seconds, 'wall_seconds': time.perf_counter()-run_start,
            'requests': len(outputs),
            'sampled_tokens': sum(len(x['generated_ids'] or []) if x['generated_ids'] is not None
                                  else x['generated_count'] for x in outputs),
            'inference_seconds': sum(x['wall_seconds'] for x in outputs),
            'host_process_peak_rss_bytes': rss,
            'macos_peak_footprint': os_peak,
            **measured_memory,
        })
    if args.actor == 'mistral':
        actor.unload()


if __name__ == '__main__':
    main()
