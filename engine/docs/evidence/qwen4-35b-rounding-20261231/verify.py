"""Replay the failed ordinary 35B GDN screen and its strict-input diagnosis."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / 'qwen4-35b-balance-20261231/verify.py'))
RUN = BASE['RUN']
require = RUN.require
NVML = runpy.run_path(str(HERE.parents[2] / 'tools/evalscope/nvml_process_query.py'))
ROOT = BASE['ARENA']['ROOT']
PILOT = 'pilot-screen'
OBSERVE = 'strict-4k'
IDENTITY = {
    PILOT: ('a10a5c5959f2a3a9335f40a5a5a9212da8c338df',
            'f3ef7c72814a6ff1221e9b429bc5e35eb7b7e801',
            'ec1ef8e6dac44a1f5345296c2c7d28d5a9ab45c8128bfcba43e74a2541ed6b23'),
    OBSERVE: ('e362a3cd61fbe58c1befbba60816362fa5931eb5',
              '98f0a9a2c6b3eaabb9706c326dd7bc9b0239601c',
              'ed7acfa5d88d9fdb36d69ab12804d214498e7107efbdd0c00bab945dc0119aa5'),
}
FLAG = 'Q4T_STUDY_GDN_ROUNDING'
SCREEN = '[study] gdn_qkv_z=screened chunk=512 k=2048'
DIFFERENT = '883bf711b6af4a8afc29fdfdee63933c4b42b3edaef0e876a21b649ab2e97318'
PROBE = 'e8793ef6006d8a53fc8bf47bf908c2c58af9c369c42feb27b9f5241552ccd92c'


def read(tag):
    return json.loads((HERE / f'{tag}.json').read_bytes())


def command(tag, port):
    observe = tag == OBSERVE
    folder = 'observe' if observe else 'round'
    home = f'{ROOT}/{folder}/.q4t-work/{tag}/isolated-home'
    prefix = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
              f'XDG_STATE_HOME={home}/.local/state',
              FLAG + ('=observe' if observe else '=1'), 'python3']
    if tag == 'numeric-screen':
        return [*prefix, '-IB', f'{ROOT}/round-numeric.py', '--port', port]
    return [*prefix, '-B', 'tools/evalscope/run_acceptance.py', '--mode', 'performance',
            '--perf-lengths', '4096' if observe else '1024,4096',
            '--request-deadline-ms', '5400000', '--perf-repeats', '1' if observe else '3',
            '--binary', '$ENGINE/.q4t-work/q4-35b-20261229/build/q4t', '--model-dir',
            '$MODEL', '--qwen4-35b', '--output', f'.q4t-work/{tag}/http', '--fixtures',
            '$ENGINE/.q4t-work/q4-35b-perf-20261229/fixtures/performance', '--reference',
            f'{ROOT}/balance/.q4t-work/pilot-balance/http/results.json', '--port', port]


def monitor(record, samples, start, end, count):
    # A failed child is not a successful lease. Replay the worker independently.
    n = record['nvml_session']
    pid = n['worker_pid']
    require(record['compute_backend'] == 'nvml' and record['external_lease'] is False
            and record['performance_acceptance'] is False
            and record['lock_path'] == 'gpu-exclusive.lock'
            and record['nvml_worker_lifetime'] == 'lease'
            and n['worker_reaped'] is True and n['worker_returncode'] == 0
            and n['status'] == 'OK' and type(pid) is int and pid > 0
            and n['queries'] == n['completed_queries'] == record['retained_samples']
            == len(samples) == count > 0, 'monitor coverage')
    require(samples[0]['pids'] == samples[-1]['pids'] == []
            and len({p for row in samples for p in row['pids']}) <= 1, 'GPU process samples')
    ids = set()
    previous = start
    for index, row in enumerate([*samples, n['shutdown']]):
        last = index == count
        nonce = row['request_id']
        require(row['worker_pid'] == pid and row['worker_lifetime'] == 'lease'
                and row['operation'] == ('shutdown' if last else 'query')
                and row['status'] == 'OK' and re.fullmatch('[a-f0-9]{32}', nonce)
                and nonce not in ids, 'monitor session identity')
        ids.add(nonce)
        if last:
            require(row['api_calls'] == ['shutdown'], 'monitor shutdown')
        else:
            NVML['fresh_sample'](row, row['api_calls'], index == 0)
            require(previous < row['monotonic'] <= end and row['device_count'] == 1,
                    'monitor sample time or device')
            previous = row['monotonic']


def schedule():
    ports = {}
    previous = 0
    for tag, code, seconds, count in [('pilot-round', 1, 520, 3), (PILOT, 1, 520, 117),
                                      ('numeric-screen', 2, 600, 49), (OBSERVE, 0, 300, 36)]:
        record = read(tag + '-lease')
        start, stop = read(tag + '-window')
        raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
        samples = [json.loads(line) for line in raw.splitlines()]
        lo, hi = start['monotonic'], stop['monotonic']
        finished = record['finished']
        port = record['command'][-1]
        require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
                and start['pid'] == stop['pid'] == finished['pid'] > 0
                and previous < lo < hi <= finished['monotonic'] <= lo + seconds
                and record['child_returncode'] == code
                and stop['status'] == record['status'] == ('COMMAND_FAILED' if code else 'COMPLETED')
                and record['retained_samples_sha256'] == sha256(raw).hexdigest()
                and port.isdecimal() and 0 < int(port) < 65536
                and record['command'] == command(tag, port), 'stage, order or outcome')
        monitor(record, samples, lo, hi, count)
        if not code:
            NVML['verify_lease_samples'](record, samples)
        if tag != 'pilot-round':
            require(any(row['pids'] for row in samples), 'no observed compute process')
        if tag == 'pilot-round':
            failed = read(tag)
            require(failed['events'] == ['runner_start']
                    and failed['error'].endswith("/round/tools/evalscope/.venv/bin/python'")
                    and (failed['workspace'], failed['binary']) == IDENTITY[PILOT][1:]
                    and all(x['pids'] == [] for x in samples), 'pre-model failure')
        if tag in IDENTITY:
            rows = read(tag)['rows']
            BASE['STAGING']['HC']['single_stream'](rows)
            require(lo <= rows[0]['timing']['start_monotonic_seconds']
                    and rows[-1]['timing']['end_monotonic_seconds'] <= hi, 'HTTP time')
            ports[tag] = port
        previous = finished['monotonic']
    return ports


def mode(tag, log, data):
    require((log['source'], log['workspace'], data['binary']) == IDENTITY[tag]
            and data['workspace'] == log['workspace']
            and log['server_log_sha256'] == data['server_log_sha256']
            and re.fullmatch('[a-f0-9]{64}', data['server_log_sha256'])
            and log['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and log['study'] == [SCREEN if tag == PILOT else SCREEN.replace('screened', 'observe')]
            and sorted(log['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'source, ordinary mode or instrumentation')


def http(tag, data, base, port):
    observe = tag == OBSERVE
    args = list(base['server']['argv'])
    args[5] = port
    env = {FLAG: 'observe' if observe else '1'}
    plan = dict(base['plan'])
    result = dict(base['exit'])
    if observe:
        plan.update(lengths=[4096], repeats=1, requests=[dict(plan['requests'][1], repeats=1)])
        result.update(completed=1)
    else:
        result.update(http_output_checks_passed=False,
                      failure='RuntimeError: performance output/prompt differs from reference')
    require('--no-mtp' in args and base['binary'] == BASE['PROGRAM']
            and base['workspace'] == BASE['WORKSPACE']
            and data['server'] == dict(base['server'], argv=args, effective_q4t_environment=env)
            and all(data[k] == base[k] for k in ('runner', 'build_cache', 'capacity', 'evalscope'))
            and data['plan'] == plan and data['exit'] == result and result['server'] == 0
            and result['performance_acceptance'] is False, 'HTTP contract or failure')
    RUN.OLD['cleanup'](data)
    rows = data['rows']
    RUN.OLD['performance'](rows, plan['lengths'], plan['repeats'])
    RUN.OLD['cache_paths'](rows, quality=False)
    require(BASE['ARENA']['peak'](base, data) == 0
            and len({r['response_id'] for r in rows}) == len(rows), 'peak or repeated ID')
    for r, ref in zip(rows, base['rows'][3:4] if observe else base['rows'], strict=True):
        timing = r['timing']
        mismatch = not observe and r['length'] == 4096
        require(r['success'] == r['released'] == 1 and r['outcome'] == 'success'
                and r['request_stream'] is True and r['response_id_valid'] is True
                and r['response_id'].startswith('chatcmpl-') and r['model'] == 'qwen4-35b-a3b'
                and timing['within_client_boundaries'] is True and 0 < r['ttft'] < r['latency'] < math.inf
                and math.isclose(timing['end_monotonic_seconds'] - timing['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0
                and r['prompt_sha256'] == ref['prompt_sha256']
                and (r['output_sha256'] != ref['output_sha256']) == mismatch
                and (not mismatch or r['output_sha256'] == DIFFERENT), 'HTTP identity or timing')
    return rows


def metrics(rows, tier):
    group = [row for row in rows if row['length'] == tier]
    return dict(ttft=median(r['ttft'] for r in group) if tier == 1024 else group[0]['ttft'],
                decode=median(r['decode_tps'] for r in group), first=group[0]['latency'],
                total=median(r['latency'] for r in group))


def decisions(before, after):
    misses = []
    for tier in (1024, 4096):
        a, b = (metrics(group, tier) for group in (before, after))
        print(tier, 'parent', a, 'screen', b, 'TTFT reduction', 1 - b['ttft'] / a['ttft'],
              'ordinary decode change', b['decode'] / a['decode'] - 1)
        if b['ttft'] > .95 * a['ttft']:
            misses.append((tier, 'TTFT'))
        for k in ('first', 'total'):
            if b[k] >= a[k]:
                misses.append((tier, k))
        if any(x['output_sha256'] != y['output_sha256']
               for x, y in zip(before, after, strict=True) if x['length'] == tier):
            misses.append((tier, 'output'))
    return misses


def counterexample(case):
    # With unit weights, each add after channel 1 is a binary32 tie.
    def fp32(x):
        return struct.unpack('f', struct.pack('f', x))[0]

    partial = 1 + 2**-8
    for _ in range(2046):
        partial = fp32(partial + 2**-24)
    v = fp32(case['estimate'])
    require(partial == 1 + 2**-8 and round(partial * 128) / 128 == case['expected'] == 1
            and case['index'] == 0 and case['estimate'] == 1.0040282
            and round(v * 128) / 128 == case['observed'] == 1 + 2**-7
            and fp32(v - v * 2**-15) > partial, 'half-ULP counterexample')


def numeric(data, base):
    comp = data['comparison']
    require(data['binary'] == '0d483103795b20cdcfd0519b4f15cc9c90019cc7e1e5f9f1d81252203e11a234'
            and data['probe'] == '8f72372f543f728800229a0c247f557be2cd99dbf547e86d4e0540453a99347e'
            and data['study'] == [SCREEN] and base['binary'] == BASE['CAPTURE']
            and data['capture'] == ['ordered_projection=pass cases=24', base['capture'][2], base['capture'][-1]]
            and len(data['captures']) == 45 and data['captures'] == base['captures']
            and comp == base['comparison']
            and comp['first'] == comp['native_first'] == 11751
            and comp['second'] == comp['native_second'] == 13
            and all(0 <= comp[k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'short capture or CPU gate')
    cases = data['cases']
    require([(r['label'], r['m'], r['n'], r['raw'], r['redo'], r['missed']) for r in cases] == [
        ('short', 5, 8192, 40, 1243, 0), ('tail', 257, 4096, 959, 32918, 0),
        ('tile', 512, 8192, 3795, 131149, 0), ('half_ulp', 128, 4096, 114688, 65536, 81920),
    ] and data['assessment'] == dict(changed=[], reference_returncode=0,
                                     probe_misses=sum(r['missed'] for r in cases)), 'probe results')
    counterexample(cases[-1])


def observe(lines):
    totals = Counter()
    failures = []
    layers = [(i, n) for i in range(40) if i % 4 != 3 for n in (8192, 4096)]
    for line, shape in zip(lines, layers, strict=True):
        prefix, *fields = line.split()
        layer, m, n, raw, a, ma, b, mb, c, mc, first, unexpected = map(int, fields)
        size = m * n
        require(prefix == '[gdn-observe]' and (layer, n) == shape and m == 4074
                and unexpected == 0 and 0 <= mc <= mb <= ma <= raw <= size
                and 0 <= a <= b <= c <= size
                and all(raw - miss <= redo <= size - miss
                        for redo, miss in ((a, ma), (b, mb), (c, mc)))
                and ma - mb <= b - a and mb - mc <= c - b, 'layer, screen or nesting')
        require((0 <= first < size) if ma else first == -1, 'first mismatch index')
        if ma:
            failures.append((layer, n, *divmod(first, n)))
        totals.update(size=size, raw=raw, redo=a, missed=ma, double=b, missed2=mb,
                      quadruple=c, missed4=mc)
    return dict(totals), failures


def verify():
    ports = schedule()
    modes = read('modes')
    parent = RUN.read(BASE['PILOT'])
    RUN.OLD['cleanup'](parent)
    RUN.OLD['performance'](parent['rows'], [1024, 4096], 3)
    RUN.OLD['cache_paths'](parent['rows'], quality=False)
    for tag in (PILOT, OBSERVE):
        data = read(tag)
        mode(tag, modes[tag], data)
        rows = http(tag, data, parent, ports[tag])
        if tag == PILOT:
            misses = decisions(parent['rows'], rows)
            require(misses == [(4096, 'total'), (4096, 'output')], 'pilot decision')
    require(sha256((HERE / 'probe.cu.in').read_bytes()).hexdigest() == PROBE, 'probe source')
    numeric(read('numeric-screen'), RUN.read(BASE['NUMERIC']))
    counts, errors = observe((HERE / 'observe.txt').read_text().splitlines())
    require(counts == dict(size=1501839360, raw=1386902, redo=34904035, missed=1,
                           double=64183386, missed2=0, quadruple=117154874, missed4=0)
            and errors == [(30, 8192, 3240, 3232)], 'strict-input observation')
    print('NO_GO', misses, 'half-ULP misses 81920', 'strict-input diagnostic', counts, errors)


if __name__ == '__main__':
    verify()
