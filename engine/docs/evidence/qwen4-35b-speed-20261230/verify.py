"""Verify the bounded #1732 comparison offline. No CUDA or private transcripts."""
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
from statistics import mean, median

HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / 'qwen4-35b-perf-20261229/verify.py'))
require = OLD['require']
ROOT = '$ENGINE/.q4t-work/q4-speed-20261230'
BUILD = '$ENGINE/.q4t-work/q4-35b-20261229/build/q4t'
FIXTURE = '$ENGINE/.q4t-work/q4-35b-perf-20261229/hc-qa/.q4t-work/matrix1/candidate'
PROGRAM = {
    'main': OLD['CANDIDATE'],
    'tile': '42124322a7a59171bb7aca4c64f330f46df6e589b132d5694e2f62eb98b98de2',
    'burst': '3cad27f88b1cd8c4665817b1a3e1d7f12e41bc044cb235f554a7f9a90fe6fe5c',
    'expert': '97299685ae6e8b213078322c917a4f660b22d2fd081630cd5abf1df918b76987',
}
CAPTURE = {
    'tile': '1bf3be8e38d9240e1f5fbbe29912b975168e98e875fbfec8c213a146e9bf443b',
    'burst': 'd0850f81659c869d78bb64e0019502883bd674faa1d9e081544a34cfed4f2b30',
    'expert': '49228aeda42cd6101ebcee8ccfc221f15aa5dfdbd7c2ae83f50f844a881f54bb',
}
WORKSPACE = {'main': '77427f86e11f9dc304ee54d7f1e9bc74bbb673ce',
             'tile': 'c649ef48eeac60d7a4223963604d4ec812cb720d',
             'burst': '9c1f1c8c2e866ccf8d3d6bdb697437939d84316e',
             'expert': 'da11dfce7db348658c107a5db306d487eb889a6f'}


def read(tag):
    return json.loads((HERE / f'{tag}.json').read_bytes())


def lease(tag, variant, record):
    qa = 'base' if variant == 'main' else variant
    home = f'{ROOT}/{qa}/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state']
    if tag.startswith(('profile-', 'pilot-')):
        profile = tag.startswith('profile-')
        if profile:
            args.extend(['Q4T_EXEC_DIAGNOSTIC=1', 'Q4T_LAYER_TIMING=1',
                         'Q4T_LAYER_SUBTIMING=1', 'Q4T_QSA_SUBTIMING=1'])
        args.extend(['python3', '-B', 'tools/evalscope/run_acceptance.py', '--mode',
                     'performance', '--perf-lengths', '1024', '--perf-repeats',
                     '1' if profile else '3', '--binary',
                     f'{ROOT}/parent/q4t' if variant == 'main' else BUILD,
                     '--model-dir', '$MODEL', '--qwen4-35b'])
        if variant == 'main':
            args.extend(['--request-deadline-ms', '5400000'])
        args.extend(['--output', f'.q4t-work/{tag}/http', '--fixtures', FIXTURE,
                     '--reference', FIXTURE + '/results.json'])
    else:
        script = 'verify-numeric' if tag.startswith('numeric-') else {
            'validation': 'full', 'natural': 'natural', 'flash-http': 'flash-http'}[tag]
        args.extend(['python3', '-IB', f'{ROOT}/{script}.py'])
        if tag == 'validation':
            args.append(PROGRAM['expert'])
    cmd = record['command']
    n = record['nvml_session']
    end = n['shutdown']
    require(cmd[:-1] == [*args, '--port'] and 0 < int(cmd[-1]) < 65536
            and record['status'] == 'COMPLETED' and record['child_returncode'] == 0
            and record['performance_acceptance'] is False and record['compute_backend'] == 'nvml'
            and record['nvml_worker_lifetime'] == end['worker_lifetime'] == 'lease'
            and n['worker_pid'] == end['worker_pid'] > 0 and n['worker_reaped'] is True
            and n['worker_returncode'] == 0 and n['status'] == end['status'] == 'OK'
            and end['operation'] == 'shutdown' and end['api_calls'] == ['shutdown']
            and n['completed_queries'] == n['queries'] == record['retained_samples'] > 0
            and re.fullmatch('[a-f0-9]{64}', record['retained_samples_sha256']), 'GPU lease')


def http(tag, variant):
    obs = read(tag)
    profile = tag.startswith('profile-')
    quality = tag in ('small', 'long')
    full = tag == 'performance'
    cap, server, status = (obs[k] for k in ('capacity', 'server', 'exit'))
    argv = server['argv']
    options = ['--max-seq', '1', '--max-prefill', '8192', '--max-len', '208896',
               '--max-tokens', '256', '--no-mtp']
    if quality or full or variant == 'main':
        options.extend(['--request-deadline-ms', '5400000'])
    require(obs['binary'] == PROGRAM[variant] and obs['workspace'] == WORKSPACE[variant]
            and obs['build_cache'] == OLD['CACHE'] and obs['runner'] == OLD['RUNNER']
            and obs['evalscope'] == '1.12.0'
            and argv[:5] == [f'{ROOT}/parent/q4t' if variant == 'main' else BUILD,
                             'serve', '--model-dir', '$MODEL', '--port']
            and 0 < int(argv[5]) < 65536 and argv[6:] == options
            and not server['removed_environment']
            and server['effective_q4t_environment'] == (OLD['PROFILE'] if profile else {})
            and cap['requested'] == cap['reported_requested'] == cap['effective'] == OLD['CAP']
            and cap['matches_requested'] is True and cap['budget_feasible'] == 'true',
            'program, configuration or capacity')
    OLD['cleanup'](obs)
    rows = obs['rows']
    require(status['http_output_checks_passed'] is True and status['server'] == 0
            and status['cleanup_failure'] is None and status['failure'] is None
            and status['full_five_tier_completed'] is full
            and status['performance_acceptance'] is False
            and len({r['response_id'] for r in rows}) == len(rows), 'HTTP exit')
    for r in rows:
        t = r['timing']
        require(r['success'] == r['released'] == 1 and r['outcome'] == 'success'
                and r['request_stream'] is True and r['response_id_valid'] is True
                and r['response_id'].startswith('chatcmpl-') and r['model'] == 'qwen4-35b-a3b'
                and t['within_client_boundaries'] is True and 0 < r['ttft'] < r['latency'] < math.inf
                and math.isclose(t['end_monotonic_seconds'] - t['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0
                and r['actual_input'] + r['requested_max_tokens'] <= OLD['CAP']['max_len']
                and 0 < r['actual_output'] <= r['requested_max_tokens'], 'stream evidence')
    if quality:
        require(status['completed'] == len(rows) and obs['plan'] is None, 'quality count')
    else:
        tiers = list(OLD['LENGTHS']) if full else [1024]
        repeats = 1 if profile else 3
        plan = obs['plan']
        require(plan['lengths'] == tiers and plan['repeats'] == repeats
                and plan['full_five_tier_requested'] is full
                and status['completed'] == len(tiers), 'performance plan')
        OLD['performance'](rows, tiers, repeats)
    OLD['cache_paths'](rows, quality=quality)
    return rows


def timings(tag):
    lines = (HERE / f'{tag}-events.txt').read_text().splitlines()
    expected = read(tag + '-stats')
    require(len(lines) == 769, 'event count')
    for key in ('layer-timing', 'sub-timing', 'hc-mix-subtiming', 'qsa-subtiming'):
        events = [{k: float(v) for k, v in re.findall(r'(\w+)=([0-9.]+)', line)}
                  for line in lines if line.startswith(f'[{key}] ')]
        count = 1 if key == 'qsa-subtiming' else 256
        require([e['T'] for e in events] == [1006] + [1] * (count - 1)
                and all(e.keys() == events[0].keys() and all(0 <= v < math.inf for v in e.values())
                        for e in events), 'GPU timing fields')
        if key == 'sub-timing':
            keys = ('ple', 'grread', 'attn', 'wrar', 'moe', 'write')
            require(all(abs(e['total'] - sum(e[k] for k in keys)) < .041 for e in events),
                    'GPU stage sum')
        if count == 1:
            require(events[0]['valid'] == 1 and events[0]['layers'] == 10, 'QSA stages')
        result = {'prefill': events[0]}
        if count > 1:
            result['decode_mean'] = {
                k: round(mean(e[k] for e in events[1:]), 4) for k in events[0]}
        require(result == expected[key], 'timing summary')


def pilots():
    original = OLD['read']('numeric')
    before = OLD['http']('pilot1', PROGRAM['main'])
    for variant in PROGRAM:
        profile = 'profile-' + variant
        lease(profile, variant, read(profile + '-lease'))
        timings(profile)
        OLD['comparison'](before, http(profile, variant), [1024])
        if variant == 'main':
            continue
        pilot, numeric = 'pilot-' + variant, 'numeric-' + variant
        for tag in (pilot, numeric):
            lease(tag, variant, read(tag + '-lease'))
        rows = http(pilot, variant)
        gain = OLD['comparison'](before, rows, [1024])[1024]
        first, second = (median(r['ttft'] for r in series) for series in (before, rows))
        require((second <= .8 * first if variant == 'tile' else
                 gain >= (.10 if variant == 'burst' else .08)), 'pilot threshold')
        result = read(numeric)
        checks = [f"ordered_projection=pass cases={8 if variant == 'tile' else 11}"]
        if variant == 'expert':
            checks.append('expert_decode=pass layers=3 lanes=6144')
        checks.append('layers=40 slots=2 first=11751 second=13 decode_equal=1')
        require(result['binary'] == CAPTURE[variant] and result['capture'] == checks
                and len(result['captures']) == 45 and result['captures'] == original['captures']
                and result['comparison'] == original['comparison'], 'ordered numerical reference')
        before = rows
    require((HERE / 'contracts.txt').read_bytes() ==
            (OLD['HERE'] / 'contracts.txt').read_bytes(), 'host contracts')


CLIENT_SHA = '62d8719cee3bd4e5f978dcdb4a153ad9a0d83b9f00754090e2395e31f531e3b3'


def check_preflight(client_sha, rows):
    require(client_sha == CLIENT_SHA and rows
            and all(r['q4t']['input_sha256'] == r['input_sha256'] for r in rows),
            'reference client or preflight IDs')


def reference_report(data):
    rows = data['rows']
    items = [(n, i, 'warmup' if i < 2 else 'measure')
             for n in (1024, 4096, 16384) for i in range(5)]
    require([(r['length'], r['index'], r['kind']) for r in rows] == items
            and len({r['input_sha256'] for r in rows}) == 15, 'natural order')
    check_preflight(data['server']['tool'], rows)
    original = dict(files=data['files'], reference=data['reference'],
                    rows=[{k: v for k, v in row.items() if k not in ('entry', 'q4t')}
                          for row in rows])
    encoded = json.dumps(original, sort_keys=True, separators=(',', ':')).encode()
    require(hashlib.sha256(encoded).hexdigest() ==
            '3392504f0d66551bf95d26d48540b44d778a3445560ee1dcdc75528f9adfae70',
            'pinned vLLM reference')
    for row in rows:
        x = row['q4t']
        require(row['entry'] in ('prompt', 'messages')
                and x['prompt_tokens'] == row['length'] and x['completion_tokens'] == 256
                and x['finish'] == 'length' and x['chunks'] >= 2
                and re.fullmatch('chatcmpl-auto-[a-f0-9]{32}', x['request_id'])
                and re.fullmatch('[a-f0-9]{64}', x['output_sha256']), 'natural response')
        for program in ('q4t', 'reference'):
            t = row[program]
            require(0 < t['first_s'] < t['last_s'] <= t['elapsed_s'] < math.inf
                    and math.isclose(255 / (t['last_s'] - t['first_s']),
                                     t['decode_tps'], rel_tol=1e-12), 'natural timing')
    target = True
    for n in (1024, 4096, 16384):
        measured = [r for r in rows if r['length'] == n and r['kind'] == 'measure']
        for metric in ('first_s', 'decode_tps', 'elapsed_s'):
            ref, own = (median(r[k][metric] for r in measured) for k in ('reference', 'q4t'))
            require(data['reference'][str(n)][metric] == ref
                    and data['q4t'][str(n)][metric] == own, 'natural median')
            target &= (own >= ref if metric == 'decode_tps' else own <= ref)
    server = data['server']
    requests = server['requests']
    ids = [r['q4t']['request_id'] for r in rows]
    require(server['binary'] == PROGRAM['expert'] and server['exit'] == 0
            and server['options'] == ['--max-prefill', '4096', '--max-len', '17664',
                                      '--max-seq', '1', '--no-mtp', '--max-tokens', '256',
                                      '--startup-plan', 'required']
            and [r['id'] for r in requests] == ids and len(set(ids)) == 15
            and all(r['released'] == '1' and r['outcome'] == 'success' for r in requests),
            'natural server and releases')
    cache = server['cache']
    for r in rows:
        events = [x for x in cache if x['request'] == r['q4t']['request_id']]
        # A rendered prompt ends at T-1. Messages can end earlier, at a
        # complete turn. Both require a miss before any save.
        if r['length'] == 1024:
            require(not events, 'ineligible natural prefix')
            continue
        require(len(events) == 2 and events[0]['event'] == 'restore'
                and int(events[0]['prefix']) == 0 and events[1]['event'] == 'save'
                and 1024 <= int(events[1]['prefix']) < r['length']
                and (r['entry'] == 'messages' or int(events[1]['prefix']) == r['length'] - 1),
                'natural prefix')
    require(all(c['request'] in ids and c['error'] == 'none' for c in cache), 'natural cache')
    release(server)
    return target


def release(server):
    prepared, started, final = server['reservation']
    require([x['event'] for x in server['reservation']] ==
            ['prepared', 'startup_complete', 'finalized']
            and all(x['status'] == 'PASS' and x['plan_sha256'] == prepared['plan_sha256']
                    and x['release_unknown'] == 0 for x in server['reservation'])
            and started['handed_live'] == final['count'] == final['freed'] == final['allocated'] > 0
            and final['handed_live'] == 0, 'server reservation')
    quota = server['quota']
    require(quota['enabled'] and quota['event'] == 'server_destroyed' and not quota['poisoned']
            and all(quota[k] == 0 for k in ('entries', 'charged_bytes', 'pending_bytes',
                                            'live_bytes', 'unknown_bytes', 'contract_failures',
                                            'backend_failures')), 'server quota')


def flash_regression(abort, driver, flash):
    # The direct CLI never completed. Only the separately leased raw Chat
    # request can qualify the ten-group kernels after sorted reservations.
    n = abort['nvml_session']
    require(abort['status'] == 'ENV_ABORT' and abort['child_returncode'] != 0
            and abort['compute_backend'] == 'nvml' and abort['performance_acceptance'] is False
            and abort['command'][4:-2] == ['python3', '-IB', f'{ROOT}/flash.py']
            and n['status'] == 'ABORTED' and n['worker_reaped'] is True
            and n['completed_queries'] == 48 and n['queries'] == abort['retained_samples'] == 49
            and abort['last']['status'] == 'TIMEOUT' and abort['last']['seconds'] >= 5
            and abort['last']['pids'] is None and abort['previous']['status'] == 'OK',
            'preserved Flash environment abort')
    require(driver['status'] == 'COMMAND_FAILED' and driver['child_returncode'] == 1
            and driver['command'][4:-2] == ['python3', '-IB', f'{ROOT}/flash-serve.py']
            and driver['server_log_bytes'] == 0 and driver['nvml_session']['status'] == 'OK'
            and driver['nvml_session']['worker_reaped'] is True
            and len(driver['samples']) == driver['retained_samples'] == 3
            and all(s['pids'] == [] and s['status'] == 'OK' for s in driver['samples'])
            and driver['error'] == "AttributeError: 'function' object has no attribute 'client'",
            'preserved pre-request driver failure')
    release(flash)
    require(flash['binary'] == PROGRAM['expert'] and flash['exit'] == 0
            and flash['reservation'][-1]['strategy'] == 'stable_descending_bytes'
            and flash['request'] == dict(model='qwen3.8-flash-next', prompt='The capital of France is',
                                         max_tokens=2, temperature=0, stream=False)
            and flash['options'] == ['--no-mtp', '--max-seq', '1', '--max-prefill', '512',
                                     '--max-len', '4096', '--max-tokens', '2',
                                     '--startup-plan', 'required']
            and flash['usage']['prompt_tokens'] == 5 and flash['usage']['completion_tokens'] == 2
            and flash['finish'] == 'length' and flash['answer'] == ' Paris.'
            and len(flash['groups']) == 2
            and all(f'groups=10 N={n} K={k} mode=per-row' in line
                    for line, (n, k) in zip(flash['groups'], [(1280, 2560), (2560, 640)])),
            'Flash regression')


def verify():
    pilots()
    for tag in ('validation', 'flash-http', 'natural'):
        lease(tag, 'expert', read(tag + '-lease'))
    flash_regression(read('flash-abort'), read('flash-driver-failure'), read('flash'))
    quality = OLD['read']('quality')
    for tag, parent, manifest in [('small', 'short2', quality[:9]), ('long', 'long1', quality[9:])]:
        current = http(tag, 'expert')
        before = OLD['http'](parent + '-candidate', PROGRAM['main'], quality=True)
        require(OLD['quality'](current, manifest) == OLD['quality'](before, manifest),
                'retrieval regression')
    matrix = http('performance', 'expert')
    baseline = OLD['http']('matrix1-candidate', PROGRAM['main'], full=True)
    gains = OLD['comparison'](baseline, matrix, OLD['LENGTHS'])
    for length, gain in gains.items():
        cold = [next(r for r in group if r['length'] == length) for group in (baseline, matrix)]
        require(gain >= .20 and cold[1]['ttft'] <= .8 * cold[0]['ttft'], 'tier thresholds')
    require(all(b['latency'] < a['latency'] for a, b in zip(baseline, matrix)), 'total latency')
    print('Ordered HTTP comparison passed. Decode gains', gains)
    print('Matched all vLLM timing targets', reference_report(read('natural')))


if __name__ == '__main__':
    verify()
