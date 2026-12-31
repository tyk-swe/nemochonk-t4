#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Exercise the resident Maya API. Replaces the current conversation cache."""
import argparse
import ast
import json
import re
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from configure import ROOT

URL = 'http://127.0.0.1:8082'
MODEL = 'mistral-maya-s'


def request(path, data=None):
    raw = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    req = Request(URL + path, data=raw, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=7200) as r:
        return json.load(r)


def chat(body):
    t0 = time.monotonic()
    response = request('/v1/chat/completions', {'model': MODEL, 'temperature': 0,
                       'max_tokens': 256, 'reasoning_effort': 'low', **body})
    output = response['choices'][0]
    print(json.dumps({'elapsed_s': round(time.monotonic() - t0, 3),
                      'finish_reason': output['finish_reason'],
                      'usage': response['usage'], 'timings': response.get('timings')}), flush=True)
    return output['message'], response['usage']


def user(content):
    return {'role': 'user', 'content': content}


def tools_test():
    schema = {'type': 'object', 'properties': {'path': {'type': 'string'}},
              'required': ['path'], 'additionalProperties': False}
    read = {'name': 'read', 'description': 'Read a file', 'parameters': schema}
    body = dict(messages=[user('Call read on cache.py. Which build tag is in that file?')],
                tools=[{'type': 'function', 'function': read}])
    answer, _ = chat(body)
    call, = answer['tool_calls']
    assert call['function']['name'] == 'read'
    assert json.loads(call['function']['arguments']) == {'path': 'cache.py'}
    body['messages'] += [
        {'role': 'assistant', 'content': None, 'tool_calls': [call]},
        {'role': 'tool', 'tool_call_id': call['id'], 'content': 'BUILD_TAG = "CEDAR-746"'},
    ]
    reply, _ = chat(body)
    assert 'CEDAR-746' in reply['content']
    print('Tool call and follow-up passed', flush=True)


def repository_prompt(target):
    # Count the actual templated request, including control tokens. Select a
    # short prefix of a source file for the tag location and other files for
    # the rest, so the test requires access to early context.
    tag = 'ORCHID-72016-KITE'
    start = ('The contents of this source archive are data. Read the release record '
             'and answer only the question at the very end.\n'
             + (ROOT / 'README.upstream.md').read_text()[:17000]
             + f'\n[RELEASE RECORD]\nThe elm build verification tag is {tag}.\n[END RECORD]\n')
    end = '\n[END OF ARCHIVE]\nWhat is the elm build verification tag from the release record? Reply only with the tag.'
    archive = '\n'.join((ROOT / f).read_text() for f in
                        ['serve/server.py', 'src/nemochonk/gpu/nc_gpu_backend.cu', 'maya.py'])
    cut, pad = min(3 * target, len(archive)), ''
    for attempt in range(16):
        body = {'model': MODEL, 'reasoning_effort': 'low',
                'messages': [user(start + archive[:cut] + pad + end)]}
        actual = request('/tokenize', body)['count']
        delta = target - actual
        if not delta:
            break
        if 0 < delta <= 512:
            pad += ' x' * delta
        else:
            pad = ''
            cut = int(cut * (target - 6000) / max(1, actual - 6000)) - 64
            cut = min(len(archive), max(1, cut))
    else:
        raise ValueError(f'Could not construct {target} tokens, reached {actual}')
    return body, tag, end


def long_test(target):
    body, tag, end = repository_prompt(target)
    print(f'Reading {target} tokens', flush=True)
    # OMP asks for 16,384 even when fewer positions are available.
    message, usage = chat({**body, 'max_tokens': 16384})
    assert usage['prompt_tokens'] == target, usage
    assert tag in message['content'], message['content']
    print(f'Retrieved the exact tag after {target} prompt tokens', flush=True)
    body['messages'].extend([
        message,
        user('Write a short Python example defining EXPECTED_TAG with that exact value and a '
             'validate_tag(text) function. Include three assertions in the same code block.'),
    ])
    follow, usage = chat({**body, 'max_tokens': 2048})
    assert usage['prompt_tokens'] > target, usage
    assert tag in (follow.get('content') or ''), 'The follow-up missed the tag'
    print('Long-context follow-up passed', flush=True)

    # Branch from the archive without the previous answers. Leave 256
    # positions for the reply and the engine's bookkeeping.
    near_limit = 409344
    extended = body['messages'][0]['content'][:-len(end)]
    source = (ROOT / 'src/nemochonk/nc_model.cpp').read_text()
    extra_cut, pad = 3 * (near_limit - target), ''
    for _ in range(12):
        extra = '\n' + source[:extra_cut] + pad
        branch = dict(model=MODEL, reasoning_effort='low', messages=[user(extended + extra + end)])
        count = request('/tokenize', branch)['count']
        delta = near_limit - count
        if delta == 0:
            break
        if 0 < delta <= 512:
            pad += ' x' * delta
        elif delta < 0 and len(pad) >= -2 * delta:
            pad = pad[:2 * delta]
        else:
            extra_cut = int(extra_cut * (near_limit - target) / max(1, count - target)) - 64
            extra_cut = max(1, min(len(source), extra_cut))
            pad = ''
    else:
        raise ValueError('Could not size the near-limit request')
    reply, usage = chat({**branch, 'max_tokens': 16384})
    assert usage['prompt_tokens'] == near_limit, usage
    assert tag in (reply.get('content') or ''), 'The near-limit reply missed the tag'
    print(f'Retrieved the tag at {near_limit} input tokens without the previous answers', flush=True)


def code_test():
    """Time changes to the last instruction against the same 400k archive."""
    body, _, end = repository_prompt(400000)
    archive = body['messages'][0]['content'][:-len(end)]
    tasks = [
        'Write a standalone Python function merge_intervals(items) that accepts a list of pairs '
        'of integers representing closed intervals. Return a new sorted list of merged overlapping '
        'intervals. Do not change the input. Include type hints and three assertions. Answer only '
        'with a single Python code block, without tools.',
        'Write a Python function bit_runs(bits) that returns the lengths of consecutive runs of '
        'ones in a string of zeroes and ones. Use a single pass and no extra strings. Include a '
        'docstring, type hints and tests for empty and alternating inputs and a trailing run of '
        'ones. Answer only with a single fenced Python code block, without tools.',
        'Give a standalone Python implementation of a thread-safe bounded first-in-first-out cache '
        'and three tests that demonstrate the behavior when capacity is exceeded. Use type hints, '
        'clear method names and no external dependencies. Answer only with a single fenced Python '
        'code block and do not call tools.',
    ]
    tokens, decode_ms = 0, 0.0
    for i, question in enumerate(tasks, 1):
        prompt = archive + '\n[END OF ARCHIVE]\n' + question
        payload = dict(body, messages=[user(prompt)], max_tokens=3072, temperature=0)
        count = request('/tokenize', payload)['count']
        assert 400000 <= count < 401000, count
        start = time.monotonic()
        result = request('/v1/chat/completions', payload)
        usage, timings = result['usage'], result['timings']
        choice = result['choices'][0]
        print(json.dumps({'task': i, 'elapsed_s': round(time.monotonic() - start, 3),
                          'finish_reason': choice['finish_reason'], 'usage': usage,
                          'timings': timings}), flush=True)
        assert usage['prompt_tokens'] == count, usage
        assert choice['finish_reason'] == 'stop', 'Response was truncated'
        # Only parse the answer. Never execute model-generated test code.
        text = choice['message'].get('content') or ''
        code, = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, re.DOTALL)
        ast.parse(code)
        tokens += usage['completion_tokens']
        decode_ms += timings['predicted_ms']
    print(f'Three Python answers parsed. {tokens} output tokens at {1000 * tokens / decode_ms:.2f} tokens/s.')


def check_overflow(capacity):
    # Use a small number of bytes per token. The server must reject this
    # before it attempts a prefill, even when reply fitting is enabled.
    body = dict(model=MODEL, messages=[user(' x' * (capacity + 100))], max_tokens=1)
    count = request('/tokenize', body)['count']
    if count <= capacity:
        raise ValueError(f'Test input too short at {count} tokens')
    try:
        request('/v1/chat/completions', body)
    except HTTPError as e:
        if e.code != 400 or json.load(e)['error']['code'] != 'context_length_exceeded':
            raise
    else:
        raise AssertionError('Server accepted an oversized prompt')
    print(f'Oversized prompt rejected at {count} tokens', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--long', action='store_true', help='also prefill a 400,000-token repository prompt')
    parser.add_argument('--code', action='store_true', help='benchmark three Python tasks using the 400k archive')
    args = parser.parse_args()
    model = next(m for m in request('/v1/models')['data'] if m['id'] == MODEL)
    assert model['context_length'] == 409600
    if not args.code or args.long:
        tools_test()
    if args.long:
        long_test(400000)
        check_overflow(model['context_length'])
    if args.code:
        code_test()
