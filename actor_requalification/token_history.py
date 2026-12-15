"""Preserve sampled assistant IDs while appending the native environment suffix."""

import argparse
from pathlib import Path

from actor_requalification.analyze import KEYS, verified_panel
from live_repository.benchmark import save

ENVIRONMENT_PREFIX = '<|im_end|>\n<|im_start|>environment\n'


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def append_environment(tokenizer, previous_prompt, previous_ids, sampled, stop_ids, rendered_next):
    assistant = list(sampled)
    while assistant and assistant[-1] in stop_ids:
        assistant.pop()
    prefix_text = previous_prompt + decode(tokenizer, assistant)
    if not rendered_next.startswith(prefix_text):
        raise ValueError('Literal generated assistant text differs from the publisher rendering')
    suffix = rendered_next[len(prefix_text):]
    if not suffix.startswith(ENVIRONMENT_PREFIX):
        raise ValueError('Expected the publisher Olmo 3 assistant boundary and environment role')
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    reconstructed = [*previous_ids, *assistant, *suffix_ids]
    if decode(tokenizer, reconstructed) != rendered_next:
        raise ValueError('Token-preserving reconstruction changed the rendered text')
    return reconstructed


def verify(tokenizer, summary, rows):
    transitions = 0
    repaired = []
    eos = set(summary['model']['stop_token_ids'])
    for row in rows:
        events = row['natural']
        previous = events[0]
        ids = previous['prompt_ids']
        for current in events[1:]:
            rebuilt = append_environment(tokenizer, previous['prompt'], ids,
                                         previous['generated_ids'], eos, current['prompt'])
            fixed_prefix = ids + previous['generated_ids']
            while fixed_prefix and fixed_prefix[-1] in eos:
                fixed_prefix.pop()
            assert rebuilt[:len(fixed_prefix)] == fixed_prefix
            if not current['exact_prefix']:
                split = next(i for i,(a,b) in enumerate(zip(rebuilt,current['prompt_ids'])) if a!=b)
                repaired.append({'task':row['task'],'draw':row['draw'],'stage':current['stage'],
                                 'differing_index':split,'sample_preserving_ids':rebuilt[split:split+4],
                                 'rerendered_ids':current['prompt_ids'][split:split+4]})
            ids = rebuilt
            previous = current
            transitions += 1
    return {'verified_exact_reconstruction':transitions,'original_mismatches':repaired}


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--tokenizer', required=True, type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    results = {}
    for key in KEYS:
        summary, rows = verified_panel(args.evidence,key)
        results[key] = verify(tokenizer,summary,rows)
    save(args.evidence/'token-history-replay.json',results)


if __name__ == '__main__':
    main()
