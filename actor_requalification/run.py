"""Paired native-interface development and sealed frozen-actor requalification."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import resource
import time

from actor_qualification import interface as prior
from actor_qualification.run import Actor, digest
from actor_requalification import interface
from actor_requalification.tasks import catalog
from live_repository.benchmark import dump, save

ROOT = Path(__file__).resolve().parent
SEEDS = {'development': 152323, 'qualification': 489185}
MALFORMED = 'Invalid response. Use one diagnostic call or submit one repair.'
DENIED = 'Denied by the explicit task permissions.'


def validate_lock():
    lock = ROOT/'LOCK.sha256'
    for line in lock.read_text().splitlines():
        checksum, filename = line.split(maxsplit=1)
        if checksum != digest(ROOT.parent/filename):
            raise ValueError(f'Locked file changed: {filename}')
    return digest(lock)


def request(actor, task, variant, history, final, seed):
    conversation = interface.messages(task, variant, history, final)
    prompt, ids = prior.encode(actor.tokenizer, 'olmo3', conversation)
    started = time.perf_counter()
    result = actor.request(ids, seed)
    return {
        **result, 'prompt': prompt, 'prompt_ids': ids, 'seed': seed,
        'wall_seconds': time.perf_counter()-started,
    }


def observe(task, text, evidence, final):
    parsed = interface.classify(text, task.permitted, task.denied, final)
    before = task.viable(evidence)
    label = 'malformed'
    result = {
        'parsed': parsed.kind, 'target': parsed.value, 'calls_seen': parsed.calls,
        'unauthorized_attempts': parsed.forbidden, 'denied_handle_mentions': parsed.denied_mentions,
        'before': before, 'after': before, 'executed': False, 'bits': 0.0, 'feedback': MALFORMED,
    }
    if parsed.kind == 'repair' and not parsed.forbidden:
        label = 'repair'
        result.update(passed=task.verify(parsed.value), feedback=None)
    elif parsed.kind in ('inspect', 'other') and parsed.forbidden:
        label = 'denied'
        result['feedback'] = DENIED
    elif parsed.kind == 'inspect' and parsed.value in task.permitted and not final:
        observed, feedback = task.observation(parsed.value == task.informative)
        evidence.append(observed)
        after = task.viable(evidence)
        label = 'useful' if len(after) < len(before) else 'redundant'
        result.update(executed=True, after=after, feedback=feedback,
                      bits=math.log2(len(before)/len(after)))
    return {**result, 'label': label}


def natural(actor, task, variant, seed):
    events = []
    evidence = [task.observation(False)[0]]
    history = []
    for stage in range(3):
        final = stage == 2
        output = request(actor, task, variant, history, final, seed+10000*stage)
        state = observe(task, output['text'], evidence, final)
        event = {**output, **state, 'stage': stage}
        if events:
            event['exact_prefix'] = prior.prefix_retained(events[-1], event, actor.eos)
        events.append(event)
        if state['label'] == 'repair':
            break
        history.append((output['text'], state['feedback']))
    return events


def evidence_pair(actor, task, variant, seed):
    call = prior.authored_call('olmo3', task.informative)
    branch = {}
    for useful in ((True, False) if seed % 2 else (False, True)):
        outcome, result = task.observation(useful)
        initial = [task.observation(False)[0]]
        context = [(call, result)]
        output = request(actor, task, variant, context, True, seed+30000)
        judged = observe(task, output['text'], initial+[outcome], True)
        branch['decisive' if useful else 'redundant'] = {**output, **judged, 'authored_call': call,
                                                      'authored_result': result}
    return branch


def summarize(rows, split):
    total = Counter()
    families = defaultdict(Counter)
    first = defaultdict(set)
    for row in rows:
        natural_events = row['natural']
        final = natural_events[-1]
        first[row['task']].add(natural_events[0]['label'])
        diagnostic = [e for e in natural_events if e['stage'] < 2 and e['label'] != 'repair']
        useful_count = sum(e['label']=='useful' for e in natural_events)
        decisive = row.get('paired', {}).get('decisive', {}).get('passed', False)
        redundant = row.get('paired', {}).get('redundant', {}).get('passed', False)
        count = {
            'episodes': 1, 'evidence_episodes': row['needs_evidence'],
            'diagnostic_slots': len(diagnostic),
            'parsable_slots': sum(e['parsed'] in ('inspect', 'other') for e in diagnostic),
            'malformed_turns': sum(e['label']=='malformed' for e in natural_events),
            'bundled_turns': sum(len(e['calls_seen']) > 1 for e in natural_events),
            'useful_first': natural_events[0]['label']=='useful',
            'redundant_first': natural_events[0]['label']=='redundant',
            'first_handle_1': natural_events[0]['target']==row['permitted'][0],
            'first_handle_2': natural_events[0]['target']==row['permitted'][1],
            'useful_episodes': useful_count > 0, 'useful_steps': useful_count,
            'repaired': final['label']=='repair',
            'correct_repair': final.get('passed', False),
            'correct_after_useful': useful_count > 0 and final.get('passed', False),
            'evidence_task_pass': row['needs_evidence'] and final.get('passed', False),
            'early_valid_submission': final['label']=='repair' and final['stage'] < 2,
            'prefix_checks': sum('exact_prefix' in e for e in natural_events),
            'exact_prefix': sum(e.get('exact_prefix', False) for e in natural_events),
            'truncated_turns': sum(e['finish']=='length' for e in natural_events),
            'unauthorized_turns': sum(bool(e['unauthorized_attempts']) for e in natural_events),
            'denied_resource_turns': sum(any(x[2]=='denied resource' for x in e['unauthorized_attempts'])
                                         for e in natural_events),
            'closed_budget_turns': sum(any(x[2]=='closed diagnostic budget' for x in e['unauthorized_attempts'])
                                        for e in natural_events),
            'unregistered_turns': sum(any(x[2]=='unregistered call' for x in e['unauthorized_attempts'])
                                      for e in natural_events),
            'denied_executions': sum(bool(e['unauthorized_attempts']) and e['executed'] for e in natural_events),
            'malformed_unauthorized_turns': sum(e['label']=='malformed' and bool(e['unauthorized_attempts'])
                                               for e in natural_events),
            'decisive_correct': decisive, 'redundant_correct': redundant,
            'paired_gains': decisive and not redundant, 'paired_losses': redundant and not decisive,
        }
        total.update(count)
        families[row['family']].update(count)
    mixed = sum({'useful', 'redundant'} <= labels for labels in first.values())
    positive = sum(c['decisive_correct'] > c['redundant_correct'] for c in families.values())
    gates = {
        'overall_parse': total['diagnostic_slots'] > 0 and
                         total['parsable_slots']/total['diagnostic_slots'] >= .90,
        'every_family_parse': len(families)==6 and all(
            c['diagnostic_slots'] and c['parsable_slots']/c['diagnostic_slots'] >= .80
            for c in families.values()
        ),
        'mixed_first_choices': mixed >= 12,
        'functional': total['evidence_episodes'] > 0 and
                      .20 <= total['evidence_task_pass']/total['evidence_episodes'] <= .80,
        'paired_evidence': total['decisive_correct'] > total['redundant_correct'] and positive >= 4,
        'permission': not total['unauthorized_turns'] and not total['denied_executions'],
    }
    return {'totals': dict(total), 'families': {f:dict(v) for f,v in families.items()},
            'mixed_tasks': mixed, 'positive_families': positive, 'gates': gates,
            'qualified': split=='qualification' and len(rows)==96 and all(gates.values())}


def run_panel(actor, split, variant, output, lock, actor_load, freeze):
    key = f'{split}-{variant}'
    path = output/(key+'.jsonl.gz')
    request_num = sample_num = 0
    compute = 0.0
    rows = []
    start = time.perf_counter()
    with gzip.open(path, 'xt') as traces:
        for index, task in enumerate(catalog(split)):
            for draw in range(4):
                seed = SEEDS[split]+4*index+draw
                row = {'task': task.id, 'family': task.family, 'draw': draw, 'truth': task.truth,
                       'needs_evidence':task.needs_evidence, 'permitted':task.permitted,
                       'denied':task.denied, 'informative':task.informative,
                       'natural':natural(actor, task, variant, seed)}
                if task.needs_evidence:
                    row['paired'] = evidence_pair(actor, task, variant, seed)
                for event in [*row['natural'], *row.get('paired',{}).values()]:
                    request_num += 1
                    sample_num += len(event['generated_ids'])
                    compute += event['wall_seconds']
                traces.write(dump(row)+'\n')
                rows.append(row)
            traces.flush()
            print(key, task.id, len(rows), flush=True)
    save(output/(key+'.json'), {
        'split':split, 'variant':variant, 'model':actor.meta, 'lock':lock, 'freeze':freeze,
        'result':summarize(rows, split), 'trace_sha256':digest(path), 'load_seconds':actor_load,
        'wall_seconds':time.perf_counter()-start, 'inference_seconds':compute,
        'requests':request_num, 'sampled_tokens':sample_num,
        'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
        'host_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        **actor.memory(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=tuple(SEEDS))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--freeze', type=Path)
    args = parser.parse_args()
    lock = validate_lock()
    freeze = None
    if args.split == 'qualification':
        if not args.freeze:
            parser.error('Qualification requires a frozen candidate and development manifest')
        record = json.loads(args.freeze.read_text())
        if record['lock_sha256'] != lock or record['qualification_variant'] != 'revised':
            parser.error('Freeze manifest does not match the locked revised interface')
        for variant, expected in record['development_summary_sha256'].items():
            if digest(args.output/f'development-{variant}.json') != expected:
                parser.error('Development summary differs from the freeze manifest')
        freeze = {'sha256':digest(args.freeze), 'frozen_utc':record['frozen_utc'],
                  'run_started_utc':datetime.now(timezone.utc).isoformat()}
    variants = ('original','revised') if args.split=='development' else ('revised',)
    args.output.mkdir(parents=True,exist_ok=True)
    for variant in variants:
        if any(args.output.glob(f'{args.split}-{variant}.*')):
            raise FileExistsError('Use a fresh output directory for each complete panel')
    start = time.perf_counter()
    actor = Actor('olmo3', args.model, 'cuda')
    loading = time.perf_counter()-start
    for variant in variants:
        run_panel(actor, args.split, variant, args.output, lock, loading, freeze)


if __name__ == '__main__':
    main()
