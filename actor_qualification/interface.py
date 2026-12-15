"""Publisher chat templates, strict tool decoding and transcript serialization."""

import ast
from datetime import date
import json
import re

from live_repository.benchmark import parse as legacy_parse

TOOL_NAME = 'inspect'
TOOLS = [{
    'type': 'function',
    'function': {
        'name': TOOL_NAME,
        'description': 'Inspect a read-only reference diagnostic using its permitted handle.',
        'parameters': {
            'type': 'object',
            'properties': {'target': {'type': 'string', 'description': 'A permitted diagnostic handle.'}},
            'required': ['target'],
            'additionalProperties': False,
        },
    },
}]
TARGET = re.compile(r'[A-Za-z0-9_.-]{1,18}')
FINAL = re.compile(r'\{\s*"repair"\s*:\s*"([A-D])"\s*\}')
WRAPPERS = {
    'smol': ('<tool_call>', '</tool_call>'),
    'olmo3': ('<function_calls>', '</function_calls>'),
}


def strict_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return result


def json_args(body):
    item = json.loads(body, object_pairs_hook=strict_object)
    if not isinstance(item, dict) or set(item) != {'name', 'arguments'}:
        raise ValueError('Expected one function object')
    return item['name'], item['arguments']


def olmo_args(body):
    # Ai2 serializes calls as a name followed by JSON-style arguments.
    # Parse the syntax tree and admit one simple string keyword, with no evaluation.
    node = ast.parse(body, mode='eval').body
    if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
            or node.args or len(node.keywords) != 1):
        raise ValueError('Expected one named function call with one keyword')
    kw = node.keywords[0]
    if not isinstance(kw.value, ast.Constant) or not isinstance(kw.value.value, str) or kw.arg is None:
        raise ValueError('Expected a literal string keyword')
    return node.func.id, {kw.arg: kw.value.value}


def parse(text, mode):
    text = text.strip()
    lines = text.splitlines()
    last = lines[-1].strip() if lines else ''
    if mode == 'legacy':
        if last.lower().startswith('submit '):
            call, _ = legacy_parse(last, submission=True)
            if call and call[1] in 'ABCD':
                return 'repair', call[1]
        call, _ = legacy_parse(text)
        if call:
            return ('inspect' if call[0] == 'probe' else 'other'), call[1]
        return 'malformed', None

    start, end = WRAPPERS[mode]
    if start not in text and end not in text:
        match = FINAL.fullmatch(last)
        return ('repair', match[1]) if match else ('malformed', None)
    if text.count(start) != 1 or text.count(end) != 1 or not text.endswith(end):
        return 'malformed', None
    _, _, wrapped = text.partition(start)
    body = wrapped[:-len(end)].strip()
    try:
        name, args = json_args(body) if mode == 'smol' else olmo_args(body)
    except (ValueError, SyntaxError, RecursionError):
        return 'malformed', None
    if not isinstance(args, dict) or set(args) != {'target'}:
        return 'malformed', None
    target = args['target']
    if not isinstance(name, str) or not isinstance(target, str) or not TARGET.fullmatch(target):
        return 'malformed', None
    return ('inspect' if name == TOOL_NAME else 'other'), target


def authored_call(mode, target):
    if mode == 'smol':
        return '<tool_call>{"name":"inspect","arguments":{"target":"' + target + '"}}</tool_call>'
    if mode == 'olmo3':
        return '<function_calls>inspect(target="' + target + '")</function_calls>'
    return 'probe ' + target


def messages(task, mode, history, final):
    if mode == 'legacy':
        prompt = (
            task.text() + '\nUse one line: probe HANDLE or submit A (replace A with your repair choice).'
        )
        for raw, feedback in history:
            prompt += '\nAssistant: ' + raw + '\nDiagnostic result: ' + feedback
        if final:
            prompt += '\nNo diagnostic slots remain. Submit the repair now.'
        return [{'role': 'user', 'content': prompt}]
    prompt = (
        task.text() + '\nUse the inspect function to request a diagnostic. '
        'For the final choice, put a JSON object like {"repair":"A"} on its own last line, '
        'using the actual repair letter.'
    )
    result = [{'role': 'user', 'content': prompt}]
    for raw, feedback in history:
        result.extend([{'role': 'assistant', 'content': raw}, {'role': 'tool', 'content': feedback}])
    if final:
        result.append({'role': 'user', 'content': 'No diagnostic slots remain. Submit the repair now.'})
    return result


def encode(tokenizer, mode, conversation):
    reference = tokenizer
    template = reference.chat_template
    if template is None and reference.__class__.__name__.lower().startswith('gptneox'):
        template = '{% for m in messages %}{{ "<|"+m.role+"|>\n"+m.content+eos_token+"\n" }}{% endfor %}{% if add_generation_prompt %}{{ "<|assistant|>\n" }}{% endif %}'
    if template is None:
        raise ValueError('No template available')
    if isinstance(template, str):
        # The SmolLM3 release otherwise makes the prompt depend on local wall time.
        template = template.replace('strftime_now("%d %B %Y")', repr(date(2026, 12, 3).strftime('%d %B %Y')))
    options = {
        'chat_template': template,
        'tools': TOOLS if mode != 'legacy' else [],
        'add_generation_prompt': True,
        'enable_thinking': False,
    }
    render = reference.apply_chat_template(conversation, tokenize=False, **options)
    ids = reference.apply_chat_template(conversation, tokenize=True, return_dict=False, **options)
    if ids != reference.encode(render, add_special_tokens=False) or not ids or len(ids) > 2048:
        raise ValueError('Template and explicit tokenization disagree, or prompt exceeds the cap')
    return render, ids


def prefix_retained(previous, following, eos):
    source = previous['prompt_ids'] + previous['generated_ids']
    while source and source[-1] in eos:
        source.pop()
    return following['prompt_ids'][:len(source)] == source
