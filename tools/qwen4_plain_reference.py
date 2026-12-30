"""Replay the original natural workload on a fresh, non-speculative vLLM.

Use a leased loopback server. Verify its build and effective launch settings
separately. The report retains no messages, token sequences or output text.
"""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import runpy
import time


SOURCE = runpy.run_path(str(Path(__file__).with_name('qwen4_reference_speed.py')))
require = SOURCE['require']
SUCCESS = 'vllm:request_success_total'
HITS = 'vllm:prefix_cache_hits_total'


def request(port, path, body, read):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=180)
    try:
        start = time.perf_counter()
        if body is None:
            conn.request('GET', path)
        else:
            conn.request('POST', path, json.dumps(body).encode(),
                         {'Content-Type': 'application/json'})
        response = conn.getresponse()
        require(response.status == 200, f'{path} HTTP {response.status}')
        return read(response, start)
    finally:
        conn.close()


def counters(response, _start):
    result = {}
    for line in response:
        parts = line.decode().strip().split()
        if not parts or parts[0].startswith('#'):
            continue
        name = parts[0].split('{')[0]
        if name not in (SUCCESS, HITS) and not (
                name.startswith('vllm:spec_decode_') and name.endswith('_total')):
            continue
        # Labels can contain spaces. Only accept one numeric value, with
        # no timestamp, like the pinned server's Prometheus text endpoint.
        fields = re.fullmatch(re.escape(name) + r'(?:\{.*\})?\s+(\S+)', line.decode().strip())
        require(fields is not None, 'invalid counter format')
        value = float(fields[1])
        require(math.isfinite(value) and value >= 0, 'invalid counter')
        result[name] = result.get(name, 0) + value
    require(HITS in result and SUCCESS in result, 'missing server counters')
    require(not result[HITS] and not any(v for k, v in result.items()
                                        if k.startswith('vllm:spec_decode_')),
            'prefix hit or speculative draft')
    return result


def stream(response, start, clock=time.perf_counter):
    identity = usage = None
    times, reasons = [], []
    digest = hashlib.sha256()
    for line in response:
        now = clock() - start
        if not line.startswith(b'data:'):
            continue
        payload = line[5:].strip()
        if payload == b'[DONE]':
            break
        data = json.loads(payload)
        require(not data.get('error') and data['model'] == SOURCE['MODEL'], 'model or error')
        identity = identity or data['id']
        require(isinstance(identity, str) and re.fullmatch(r'chatcmpl-[A-Za-z0-9_-]{1,128}', identity)
                and identity == data['id'], 'response ID')
        if data.get('usage'):
            require(usage is None, 'duplicate usage')
            usage = data['usage']
        require(len(data['choices']) <= 1, 'multiple choices')
        for choice in data['choices']:
            require(choice['index'] == 0 and not reasons, 'choice after finish')
            delta = choice.get('delta')
            require(delta is None or isinstance(delta, dict), 'invalid delta')
            pieces = [(delta or {}).get(k) for k in ('content', 'reasoning_content', 'reasoning')]
            require(all(p is None or isinstance(p, str) for p in pieces), 'invalid output text')
            text = ''.join(p for p in pieces if p)
            if text:
                times.append(now)
                digest.update(text.encode())
            if choice.get('finish_reason'):
                reasons.append(choice['finish_reason'])
    else:
        raise ValueError('missing DONE')
    elapsed = clock() - start
    require(len(times) >= 2 and times == sorted(times) and reasons == ['length']
            and usage and usage['completion_tokens'] == 256
            and usage['total_tokens'] == usage['prompt_tokens'] + 256
            and not (usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
            'incomplete stream or cached tokens')
    return dict(**SOURCE['timing'](times[0], times[-1], elapsed), request_id=identity,
                chunks=len(times), finish=reasons[0], output_sha256=digest.hexdigest(),
                prompt_tokens=usage['prompt_tokens'], completion_tokens=256)


def run(directory, output, port):
    require(not output.exists() and 0 < port < 65536, 'output or port')
    inputs, origins, seen = [], {}, set()
    for n in SOURCE['LENGTHS']:
        path = directory / f'samples_qwen4_mtp3_kv6_qwen4-chat-v1_{n}.jsonl'
        raw = path.read_bytes()
        origins[str(n)] = hashlib.sha256(raw).hexdigest()
        lines = raw.splitlines()
        require(len(lines) == 5, 'sample count')
        for i, line in enumerate(lines):
            sample = json.loads(line)
            source = SOURCE['reference'](sample, n, i)
            require(source['input_sha256'] not in seen, 'duplicate prompt')
            seen.add(source['input_sha256'])
            inputs.append((sample, source))
    require(len({s['source_sha256'] for _, s in inputs}) == 1, 'mixed sources')
    for sample, source in inputs:
        body = {k: sample['request'][k] for k in (
            'model', 'messages', 'add_generation_prompt', 'add_special_tokens')}
        info = request(port, '/tokenize', body, lambda r, _: json.load(r))
        require(info['count'] == source['length'] and info['tokens'] == sample['input_ids']
                and SOURCE['fingerprint'](info['tokens']) == source['input_sha256'],
                'token mismatch')
    rows, ids = [], set()
    for sample, source in inputs:
        before = request(port, '/metrics', None, counters)
        require(before[SUCCESS] == len(rows), 'busy server')
        result = request(port, '/v1/chat/completions', sample['request'], stream)
        after = request(port, '/metrics', None, counters)
        require(after[SUCCESS] == len(rows) + 1 and result['request_id'] not in ids
                and result['prompt_tokens'] == source['length'], 'request accounting')
        ids.add(result['request_id'])
        row = {k: source[k] for k in ('length', 'index', 'kind', 'input_sha256', 'source_sha256')}
        rows.append(dict(row, before=before, after=after, plain=result))
        print(row['length'], row['index'], result['first_s'], result['decode_tps'], flush=True)
    report = dict(files=origins, rows=rows, plain=SOURCE['summary'](rows, 'plain'))
    with output.open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--port', required=True, type=int)
    args = parser.parse_args()
    run(args.directory, args.output, args.port)
