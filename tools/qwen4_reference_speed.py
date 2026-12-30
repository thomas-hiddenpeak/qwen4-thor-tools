"""Compare local vLLM Qwen4 natural-reading captures with a leased q4t.

Local loopback only. Neither prompts nor generations are written to the report.
Run against a fresh uninstrumented service. Check the server's cache and exit
events separately. Never send the private source transcripts to a remote host.
"""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import statistics
import time

MODEL = 'qwen4-35b-a3b'
LENGTHS = (1024, 4096, 16384)
SAMPLING = dict(model=MODEL, max_tokens=256, temperature=0, top_p=1, seed=0,
                stream=True, stream_options={'include_usage': True})


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def timing(first, last, elapsed):
    require(0 < first < last <= elapsed < math.inf, 'invalid stream times')
    return dict(first_s=first, last_s=last, elapsed_s=elapsed,
                decode_tps=255 / (last - first))


def frame_metrics(times):
    require(len(times) >= 2 and all(type(t) in (int, float) and 0 < t < math.inf
                                   for t in times)
            and all(b >= a for a, b in zip(times, times[1:])), 'invalid frame clock')
    return dict(second_s=times[1], first_gap_s=times[1] - times[0],
                max_gap_s=max(b - a for a, b in zip(times, times[1:])))


def reference(row, length, index, frames=False):
    kind = 'warmup' if index < 2 else 'measure'
    ids = row['input_ids']
    request = dict(SAMPLING, add_generation_prompt=True, add_special_tokens=False,
                   ignore_eos=True, messages=row['messages'])
    require(row['request'] == request and row['kind'] == kind and row['index'] == index
            and row['variant'] == 'mtp3_kv6' and row['flavor'] == 'natural_reading_chat_v1'
            and row['valid'] is True and row['spec_active'] is True
            and 0 <= row['spec_accepted'] <= row['spec_proposed']
            and row['spec_proposed'] == 3 * row['spec_drafts'] > 0
            and row['request_success_delta'] == 1, 'reference settings')
    hits = 'vllm:prefix_cache_hits_total'
    require(row['metrics_pre'][hits] == row['metrics_post'][hits], 'prefix hit')
    usage = row['usage']
    require(isinstance(row['source_sha256'], str)
            and re.fullmatch('[a-f0-9]{64}', row['source_sha256']), 'reference source digest')
    require(len(ids) == length == row['input_tokens'] == usage['prompt_tokens']
            and all(type(i) is int and i >= 0 for i in ids)
            and fingerprint(ids) == row['input_ids_sha256']
            and row['output_tokens'] == usage['completion_tokens'] == 256
            and usage['total_tokens'] == length + 256, 'reference tokens')
    chunks = row['chunks']
    times = [c['elapsed_s'] for c in chunks]
    require(len(chunks) == row['nonempty_chunks'] >= 2
            and all(isinstance(c.get('text'), str) and c['text'] for c in chunks)
            and times == sorted(times), 'reference chunks')
    values = timing(times[0], times[-1], row['e2e_ms'] / 1000)
    if frames:
        values.update(frame_metrics(times))
    require(math.isclose(times[0] * 1000, row['client_ttft_ms'], rel_tol=1e-12)
            and math.isclose(values['decode_tps'], row['decode_tok_s'], rel_tol=1e-12),
            'reference metrics')
    return dict(length=length, index=index, kind=kind, input_sha256=fingerprint(ids),
                source_sha256=row['source_sha256'], accepted=row['spec_accepted'],
                proposed=row['spec_proposed'], reference=values)


def check_stream(response, started, clock=time.perf_counter, *, frames=False):
    usage = first = last = request_id = None
    digest = hashlib.sha256()
    reasons = []
    arrivals = []
    count = 0
    for line in response:
        now = clock()
        line = line.strip()
        if not line.startswith(b'data:'):
            continue
        if line[5:].strip() == b'[DONE]':
            break
        data = json.loads(line[5:])
        require(not data.get('error') and data.get('model') == MODEL, 'stream model or error')
        if not request_id:
            request_id = data.get('id')
        require(isinstance(request_id, str) and re.fullmatch('chatcmpl-auto-[a-f0-9]{32}', request_id)
                and data['id'] == request_id, 'response ID')
        if data.get('usage'):
            require(usage is None, 'multiple usage records')
            usage = data['usage']
        if frames:
            require(len(data['choices']) <= 1, 'multiple choices in one frame')
        for choice in data['choices']:
            require(choice['index'] == 0 and not reasons, 'unexpected choice')
            delta = choice.get('delta') or {}
            pieces = [delta.get(k) for k in ('content', 'reasoning_content', 'reasoning')]
            require(all(p is None or isinstance(p, str) for p in pieces), 'invalid output text')
            text = ''.join(p for p in pieces if p)
            if text:
                if first is None:
                    first = now
                last = now
                if frames:
                    arrivals.append(now - started)
                digest.update(text.encode())
                count += 1
            if choice.get('finish_reason'):
                reasons.append(choice['finish_reason'])
    else:
        raise ValueError('missing DONE')
    end = clock()
    require(usage and count >= 2 and reasons == ['length']
            and usage['completion_tokens'] == 256
            and usage['total_tokens'] == usage['prompt_tokens'] + 256, 'incomplete generation')
    values = timing(first - started, last - started, end - started)
    if frames:
        values.update(frame_metrics(arrivals))
    return dict(**values,
                request_id=request_id, output_sha256=digest.hexdigest(),
                chunks=count, prompt_tokens=usage['prompt_tokens'],
                completion_tokens=usage['completion_tokens'], finish=reasons[0])


def post(port, endpoint, body, read):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=240)
    try:
        started = time.perf_counter()
        connection.request('POST', '/v1/chat/' + endpoint, json.dumps(body).encode(),
                           {'Content-Type': 'application/json'})
        response = connection.getresponse()
        require(response.status == 200, f'{endpoint} HTTP {response.status}')
        return read(response, started)
    finally:
        connection.close()


def prepare(port, row, tokenizer):
    ids = row['input_ids']
    for mode in ('messages', 'prompt'):
        if mode == 'messages':
            body = dict(SAMPLING, messages=row['messages'])
        else:
            raw = tokenizer.decode(ids, skip_special_tokens=False)
            require(tokenizer.encode(raw, add_special_tokens=False).ids == ids, 'tokenizer round trip')
            body = dict(SAMPLING, prompt=raw)
        preview = post(port, 'preflight', dict(request=body, include_token_ids=True),
                       lambda response, _: json.load(response))
        if (preview['model'] == MODEL and preview['token_ids'] == ids
                and all(type(i) is int for i in preview['token_ids'])):
            return mode, body, fingerprint(preview['token_ids'])
    raise ValueError('q4t input differs from vLLM')


def summary(rows, key, frames=False):
    metrics = ('first_s', 'decode_tps', 'elapsed_s')
    if frames:
        metrics += ('second_s', 'first_gap_s', 'max_gap_s')
    return {str(n): {k: statistics.median(r[key][k] for r in rows
                                         if r['length'] == n and r['kind'] == 'measure')
                     for k in metrics} for n in LENGTHS}


def run(directory, output, port=None, tokenizer=None, *, frames=False):
    require(not output.exists(), 'use a fresh output path')
    rows, private, inputs = [], [], set()
    origins = {}
    for length in LENGTHS:
        path = directory / f'samples_qwen4_mtp3_kv6_qwen4-chat-v1_{length}.jsonl'
        raw = path.read_bytes()
        origins[str(length)] = hashlib.sha256(raw).hexdigest()
        samples = [json.loads(line) for line in raw.splitlines()]
        require(len(samples) == 5, 'warmup or measurement missing')
        for index, sample in enumerate(samples):
            row = reference(sample, length, index, frames)
            require(row['input_sha256'] not in inputs, 'reused prompt')
            inputs.add(row['input_sha256'])
            rows.append(row)
            private.append(sample)
    require(len({r['source_sha256'] for r in rows}) == 1, 'mixed source')
    report = dict(files=origins, rows=rows, reference=summary(rows, 'reference', frames))
    if port is not None:
        prepared = [prepare(port, sample, tokenizer) for sample in private]
        for row, (mode, body, digest) in zip(rows, prepared):
            response = post(port, 'completions', body,
                            lambda r, start: check_stream(r, start, frames=frames))
            require(response['prompt_tokens'] == row['length'], 'prompt usage')
            row.update(q4t=dict(response, input_sha256=digest), entry=mode)
            print(row['length'], row['kind'], row['index'], mode,
                  round(response['decode_tps'], 3), flush=True)
        require(len({r['q4t']['request_id'] for r in rows}) == len(rows), 'duplicate response')
        report['q4t'] = summary(rows, 'q4t', frames)
    with output.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--port', type=int)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--frame-timing', action='store_true',
                        help='Include second nonempty output and initial and maximum gaps')
    args = parser.parse_args()
    tokenizer = None
    if args.port is not None:
        if not args.tokenizer or not 1 <= args.port <= 65535:
            parser.error('live replay requires a local port and tokenizer.json')
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    run(args.directory, args.output, args.port, tokenizer, frames=args.frame_timing)


if __name__ == '__main__':
    main()
