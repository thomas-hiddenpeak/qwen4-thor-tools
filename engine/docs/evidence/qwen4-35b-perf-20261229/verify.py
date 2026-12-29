"""Replay the Thor 35B HTTP comparison. Uses only retained, public evidence."""
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median

HERE = Path(__file__).resolve().parent
BASE = 'f15cfd03d6de2aa2416a711daa06ae34e90e1628568fc861706c754ee712b589'
CANDIDATE = '507c5096b03ef13c041c05edfbc641cd689daad17264dc0a1599949e93e30a9d'
CACHE = 'd756a846ea7894fab09689404b7b49cbd23d4a2d0b13b5fb2a0e2d92802c9c9e'
RUNNER = '8c10c2364935469b8f4d3d9b3e1cdb58961dcc7e9183d3be390229bdaab0e67f'
EARLY = '1d8dfb84bd8f4877c927902b3d503412ab1f7f84f0f95a7c848a3e421e7216b1'
CAP = dict(max_len=208896, max_seq=1, max_prefill=8192)
LENGTHS = {1024: 1006, 4096: 4075, 8192: 8159, 45056: 45050, 204800: 204789}
PROFILE = dict(Q4T_LAYER_TIMING='1', Q4T_LAYER_SUBTIMING='1',
               Q4T_QSA_SUBTIMING='1', Q4T_EXEC_DIAGNOSTIC='1')


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def lease(x, tag):
    base = '$ENGINE/.q4t-work/q4-35b-perf-20261229'
    qa = 'base-qa' if tag in ('baseline1', 'profile1') else 'hc-qa'
    home = f'{base}/{qa}/.q4t-work/{tag}/isolated-home'
    command = x['command']
    require(command[:4] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                           f'XDG_STATE_HOME={home}/.local/state']
            and command[-2] == '--port' and command[-1].isdigit(), 'lease stage')
    if tag in ('baseline1', 'profile1', 'pilot1'):
        args = command[4:-2]
        if tag == 'profile1':
            require(set(args[:4]) == {f'{k}=1' for k in PROFILE}, 'diagnostic flags')
            args = args[4:]
        expected = ['python3', '-B', 'tools/evalscope/run_acceptance.py', '--mode',
                    'performance', '--perf-lengths', '1024', '--perf-repeats',
                    '1' if tag == 'profile1' else '3', '--binary',
                    '$ENGINE/.q4t-work/q4-35b-20261229/build/q4t', '--model-dir',
                    '$MODEL', '--qwen4-35b', '--output', f'.q4t-work/{tag}/http']
        if tag != 'baseline1':
            fixture = f'{base}/base-qa/.q4t-work/baseline1/http'
            expected += ['--fixtures', fixture, '--reference', f'{fixture}/results.json']
        require(args == expected, 'HTTP lease command')
    else:
        driver = {'numeric1': ['verify-numeric.py'], 'short1': ['paired.py', 'small'],
                  'short2': ['resume.py', 'small'], 'long1': ['paired.py', 'long'],
                  'matrix1': ['paired.py', 'performance']}[tag]
        require(command[4:-2] == ['python3', '-IB', f'{base}/{driver[0]}', *driver[1:]],
                'paired lease command')
    n = x['nvml_session']
    shutdown = n['shutdown']
    require(x['nvml_worker_lifetime'] == shutdown['worker_lifetime'] == 'lease'
            and n['worker_pid'] == shutdown['worker_pid'] > 0
            and shutdown['operation'] == 'shutdown' and shutdown['api_calls'] == ['shutdown'],
            'NVML worker identity')
    # The first short quality run exited after the parent stopped. The
    # postprocessor matched a boolean field as well as the final event.
    expected = ('COMMAND_FAILED', 1) if tag == 'short1' else ('COMPLETED', 0)
    require(x['compute_backend'] == 'nvml'
            and (x['status'], x['child_returncode']) == expected and x['performance_acceptance'] is False
            and n['status'] == n['shutdown']['status'] == 'OK'
            and n['completed_queries'] == n['queries'] == x['retained_samples'] > 0
            and n['worker_reaped'] is True and n['worker_returncode'] == 0, 'GPU lease')


def cleanup(obs):
    prepared, started, final = obs['reservation']
    for item, event in zip((prepared, started, final),
                           ('prepared', 'startup_complete', 'finalized')):
        require(item['event'] == event and item['status'] == 'PASS'
                and item['count'] == item['allocated'] == 1289
                and item['device_bytes'] == 31330111760 and not item['release_unknown']
                and item['plan_sha256'] == prepared['plan_sha256'], 'reservation')
    require(started['handed_live'] == final['consumed'] == final['freed'] == 1289
            and final['handed_live'] == final['unhanded_remaining'] == 0, 'release')
    q = obs['quota']
    require(q['enabled'] is True and q['event'] == 'server_destroyed'
            and q['poisoned'] is False and q['peak_bytes'] >= final['device_bytes']
            and all(q[k] == 0 for k in ('entries', 'charged_bytes', 'pending_bytes',
                                        'live_bytes', 'unknown_bytes', 'contract_failures',
                                        'backend_failures')), 'CUDA quota')


def http(name, binary, *, quality=False, full=False):
    obs = read(name)
    require(obs['binary'] == binary and obs['build_cache'] == CACHE
            and obs['evalscope'] == '1.12.0'
            and obs['runner'] == (EARLY if name in ('baseline1', 'profile1') else RUNNER),
            'execution identity')
    cap = obs['capacity']
    require(cap['requested'] == cap['reported_requested'] == cap['effective'] == CAP
            and cap['matches_requested'] is True and cap['budget_feasible'] == 'true',
            'effective capacity')
    server = obs['server']
    args = server['argv']
    options = ['--max-seq', '1', '--max-prefill', '8192', '--max-len', '208896',
               '--max-tokens', '256', '--no-mtp']
    if quality or full:
        options.extend(['--request-deadline-ms', '5400000'])
    require(args[1:5] == ['serve', '--model-dir', '$MODEL', '--port']
            and args[6:] == options and not server['removed_environment']
            and server['effective_q4t_environment'] == (PROFILE if name == 'profile1' else {}),
            'server arguments')
    status = obs['exit']
    require(status['server'] == 0 and status['cleanup_failure'] is None and status['failure'] is None
            and status['http_output_checks_passed'] is True
            and status['full_five_tier_completed'] is full
            and status['performance_acceptance'] is False, 'HTTP exit')
    cleanup(obs)
    rows = obs['rows']
    require(len({x['response_id'] for x in rows}) == len(rows), 'response identity')
    for x in rows:
        timing = x['timing']
        require(x['success'] == x['released'] == 1 and x['outcome'] == 'success'
                and x['request_stream'] is True and x['response_id_valid'] is True
                and x['response_id'].startswith('chatcmpl-') and x['model'] == 'qwen4-35b-a3b'
                and timing['within_client_boundaries'] is True
                and math.isclose(timing['end_monotonic_seconds'] - timing['start_monotonic_seconds'],
                                 x['latency'], abs_tol=1e-6)
                and x['actual_input'] + x['requested_max_tokens'] <= CAP['max_len']
                and 0 < x['actual_output'] <= x['requested_max_tokens']
                and 0 < x['ttft'] < x['latency'] < math.inf
                and 0 <= x['scheduler_ms'] <= x['elapsed_ms'] and x['mem_available_gb'] > 0,
                'streaming response')
    if quality:
        require(status['completed'] == len(rows) and obs['plan'] is None, 'quality count')
    else:
        repeats = 1 if name == 'profile1' else 3
        tiers = list(LENGTHS) if full else [1024]
        plan = obs['plan']
        require(plan['lengths'] == tiers and plan['repeats'] == repeats
                and plan['full_five_tier_requested'] is full
                and status['completed'] == len(tiers), 'performance plan')
        performance(rows, tiers, repeats)
    cache_paths(rows, quality=quality)
    return rows


def cache_paths(rows, *, quality):
    """Distinguish a full prefill from a one-token tail after a restore."""
    seen = set()
    for row in rows:
        tier = row['length']
        boundary = row['actual_input'] - 1
        if tier == 1024:
            expected = []
        elif quality or tier not in seen:
            expected = [('restore', 0, 'session'), ('save', boundary, 'shared')]
        else:
            expected = [('restore', boundary, 'shared')]
        events = row['cache']
        require([(x['event'], x['prefix'], x['source']) for x in events] == expected
                and all(x['layout'] == 'target' and x['error'] == 'none'
                        and 0 <= x['ms'] < math.inf for x in events), 'prefix cache path')
        seen.add(tier)


def performance(rows, tiers, repeats):
    require([x['length'] for x in rows] == [t for t in tiers for _ in range(repeats)],
            'performance matrix')
    for x in rows:
        require(x['actual_input'] == LENGTHS[x['length']]
                and x['finish'] == ['length'] and x['actual_output'] == x['requested_max_tokens'] == 256
                and math.isclose(x['decode_tps'], 255 / (x['latency'] - x['ttft']), rel_tol=1e-12),
                'performance metrics')


def comparison(rows, other, tiers):
    values = {}
    for t in tiers:
        parent, candidate = ([x for x in seq if x['length'] == t] for seq in (rows, other))
        require(parent and candidate
                and len({(x['prompt_sha256'], x['output_sha256']) for x in parent + candidate}) == 1
                and all(re.fullmatch('[a-f0-9]{64}', x[k]) for x in parent + candidate
                        for k in ('prompt_sha256', 'output_sha256')), 'performance equality')
        before, after = (median(x['decode_tps'] for x in col) for col in (parent, candidate))
        values[t] = after / before - 1
    return values


def quality(rows, manifest):
    require(len(rows) == len(manifest) and len({x['id'] for x in rows}) == len(rows)
            and {x['id'] for x in rows} == {x['id'] for x in manifest}, 'quality matrix')
    by_id = {x['id']: x for x in manifest}
    for x in rows:
        expected = by_id[x['id']]
        require(all(x[k] == v for k, v in expected.items())
                and x['length_match'] is True and x['exact_match'] is True
                and x['requested_max_tokens'] == 32 and x['finish'] == ['stop']
                and x['actual_input'] == x['length'] and x['text'].strip() == x['expected']
                and x['output_sha256'] == hashlib.sha256(x['text'].encode()).hexdigest(),
                'retrieval check')
    return {x['id']: x['text'] for x in rows}


def timings():
    lines = (HERE / 'events.txt').read_text().splitlines()
    summary = {}
    for key in ('layer-timing', 'sub-timing', 'hc-mix-subtiming', 'qsa-subtiming'):
        events = [{k: float(v) for k, v in re.findall(r'(\w+)=([0-9.]+)', line)}
                  for line in lines if line.startswith(f'[{key}] ')]
        count = 1 if key == 'qsa-subtiming' else 256
        require([x['T'] for x in events] == [1006] + [1] * (count - 1), 'GPU event count')
        require(all(x.keys() == events[0].keys() and all(0 <= v < math.inf for v in x.values())
                    for x in events), 'GPU event fields')
        if key == 'sub-timing':
            parts = ('ple', 'grread', 'attn', 'wrar', 'moe', 'write')
            require(all(abs(x['total'] - sum(x[k] for k in parts)) < .041 for x in events),
                    'GPU stage sum')
        if key == 'qsa-subtiming':
            require(events[0]['valid'] == 1 and events[0]['layers'] == 10, 'QSA samples')
        summary[key] = {'prefill': events[0]}
        if count > 1:
            summary[key]['decode_mean'] = {
                k: round(mean(x[k] for x in events[1:]), 4) for k in events[0]}
    require(len(lines) == 769 and summary == read('timing'), 'GPU timing summary')


def numeric():
    old = HERE.parent / 'qwen4-35b-20261229'
    x = read('numeric')
    transcript = (HERE / 'contracts.txt').read_bytes()
    require(hashlib.sha256(transcript).hexdigest() ==
            '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04', 'CPU transcript')
    contracts = transcript.decode().splitlines()
    require(len({s for s in contracts if s.startswith('[PASS] ')}) == 61
            and contracts[-1] == '61 tests, 61 passed, 0 failed, 0 skipped', 'CPU contracts')
    require(x['capture'] == ['ordered_projection=pass cases=5',
                             'layers=40 slots=2 first=11751 second=13 decode_equal=1']
            and len(x['captures']) == 45
            and x['captures'] == json.loads((old / 'ordered.json').read_bytes())['captures']
            and x['comparison'] == json.loads((old / 'ordered-ref.json').read_bytes()),
            'independent numerical reference')


def pilot():
    for tag in ('baseline1', 'profile1', 'pilot1', 'numeric1'):
        lease(read(tag + '-lease'), tag)
    parent = http('baseline1', BASE)
    profile = http('profile1', BASE)
    candidate = http('pilot1', CANDIDATE)
    comparison(parent, profile, [1024])
    delta = comparison(parent, candidate, [1024])[1024]
    require(delta >= .1 and all(y['ttft'] <= x['ttft'] and y['latency'] <= x['latency']
                                for x, y in zip(parent, candidate)), 'pilot gate')
    timings()
    numeric()
    print(f'35B pilot decode {delta:+.2%}, GPU timing and numerical replay passed')


def retrieval(first, second, manifest):
    a = http(first + '-parent', BASE, quality=True)
    b = http(second + '-candidate', CANDIDATE, quality=True)
    require(quality(a, manifest) == quality(b, manifest), 'quality equality')


def verify():
    pilot()
    cases = read('quality')
    require(hashlib.sha256((HERE / 'quality.json').read_bytes()).hexdigest() ==
            '78a3cd59aac97156b4a7e538322573c165c4bde76f86d18859476c693705e555',
            'frozen retrieval prompts')
    lease(read('short1-lease'), 'short1')
    lease(read('short2-lease'), 'short2')
    retrieval('short1', 'short2', cases[:9])
    lease(read('long1-lease'), 'long1')
    retrieval('long1', 'long1', cases[9:])
    lease(read('matrix1-lease'), 'matrix1')
    parent = http('matrix1-parent', BASE, full=True)
    candidate = http('matrix1-candidate', CANDIDATE, full=True)
    gains = comparison(parent, candidate, LENGTHS)
    comparison(parent, http('baseline1', BASE), [1024])
    print('11 paired exact retrievals. Five-tier median decode gains',
          {k: round(100 * v, 2) for k, v in gains.items()})


if __name__ == '__main__':
    verify()
