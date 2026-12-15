"""Verify saved panels and calculate task-paired descriptive comparisons."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import statistics

from actor_qualification.run import digest
from actor_requalification.run import summarize
from live_repository.benchmark import save

KEYS = ('development-original','development-revised','qualification-revised')


def verified_panel(output, key):
    summary = json.loads((output/(key+'.json')).read_text())
    trace = output/(key+'.jsonl.gz')
    assert digest(trace)==summary['trace_sha256'], key
    with gzip.open(trace,'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows)==(48 if summary['split']=='development' else 96), key
    assert summary['result']==summarize(rows,summary['split']), key
    return summary, rows


def interval(task_values):
    rng = random.Random(4113)
    n = len(task_values)
    boot = sorted(statistics.mean(rng.choices(task_values,k=n)) for _ in range(5000))
    return {'mean_change':statistics.mean(task_values),'percentile_95':[boot[125],boot[4874]],'tasks':n}


def task_values(rows, score):
    grouped = defaultdict(list)
    for row in rows:
        value = score(row)
        if value is not None:
            grouped[row['task']].append(value)
    return {task:statistics.mean(values) for task,values in grouped.items()}


def paired(rows):
    def evidence_delta(row):
        if 'paired' in row:
            p = row['paired']
            return int(p['decisive'].get('passed',False))-int(p['redundant'].get('passed',False))
        return None
    return interval(list(task_values(rows,evidence_delta).values()))


def development_contrasts(original,revised):
    def natural_pass(row):
        return int(row['natural'][-1].get('passed',False))

    def useful(row):
        return int(any(e['label']=='useful' for e in row['natural']))

    def bundle(row):
        return int(any(len(e['calls_seen'])>1 for e in row['natural']))

    def diagnostic(row):
        candidates = [e for e in row['natural'] if e['stage']<2 and e['label']!='repair']
        return (
            sum(e['parsed'] in ('inspect','other') for e in candidates)/len(candidates)
            if candidates else None
        )

    assert [(r['task'],r['draw'],r['natural'][0]['seed']) for r in original] == [
        (r['task'],r['draw'],r['natural'][0]['seed']) for r in revised
    ]
    result = {}
    for score in (natural_pass,useful,bundle,diagnostic):
        baseline = task_values(original,score)
        other = task_values(revised,score)
        result[score.__name__] = interval([other[k]-baseline[k] for k in baseline if k in other])
    return result



def failure_audit(rows):
    failures = Counter()
    attempts = Counter()
    positions = [0, 0]
    for row in rows:
        for event in row['natural']:
            if event['label'] == 'malformed':
                if len(event['calls_seen']) > 1:
                    failures['bundle'] += 1
                elif len(event['calls_seen']) == 1 and '<function_calls>' not in event['text']:
                    failures['single_call_without_opening_wrapper'] += 1
                else:
                    failures['other_invalid'] += 1
            for _, _, reason in event['unauthorized_attempts']:
                attempts['natural:'+reason] += 1
        for result in row.get('paired', {}).values():
            for _, _, reason in result['unauthorized_attempts']:
                attempts['paired:'+reason] += 1
        first = row['natural'][0]
        if row['needs_evidence'] and first['executed']:
            positions[row['permitted'].index(first['target'])] += 1
    return {'malformed_types':dict(failures),'recognizable_invocations':dict(attempts),
            'permitted_first_choices_by_position_on_evidence_tasks':positions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args()
    panels = {key:verified_panel(args.evidence,key)[1] for key in KEYS}
    result = {key:paired(rows) for key,rows in panels.items()}
    result['failure_audit'] = {key:failure_audit(rows) for key,rows in panels.items()}
    result['development_revised_minus_original'] = development_contrasts(
        panels['development-original'],panels['development-revised']
    )
    save(args.evidence/'paired-analysis.json',result)


if __name__=='__main__':
    main()
