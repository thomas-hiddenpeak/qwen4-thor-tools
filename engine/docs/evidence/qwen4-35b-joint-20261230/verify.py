"""Replay the ordinary 35B narrow prefill and joint projection measurements."""
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
GDN = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdnrow-20261230/verify.py'))
check_window = GDN['check_window']
# The rejected GDN experiment supplies only its timeline helper and the
# unchanged historical rules. The measured parent is the injection build.
INJECT = GDN['INJECT']
PARENT = INJECT['RUN']
STAGING = INJECT['STAGING']
QUAD = INJECT['QUAD']
ROOT = INJECT['ROOT']
TIERS = INJECT['TIERS']
middle = INJECT['middle']
DEADLINE = STAGING['DEADLINE']
SOURCE = '27ef332130c13e4abaa5ccdb3450b88e23c142ba'
PROGRAM = '9871eac40d76a167e5c83297899d6b4acdb8f5dde8a0156c587ef877854686ec'
WORKSPACE = 'b5bbb3a9f40158913b2bd10c6cc35dc30a03ca85'
CAPTURE = '0a1cfc2f63f1271cf01b5503bc3f9b76229aca45a9fc04b13bc64c5d570be737'
QSA = '82c7941da3415308627b6c43abd19ebe49eb169d500c4400c00f6c4fc22d0f1e'

# Load a private instance. The parent still validates its own worktree and
# paths, including the 'expert' program binding in reference_report().
RUN = STAGING['HC']['rules']()
RUN.HERE = HERE
RUN.PROGRAM.update(joint=PROGRAM, expert=PROGRAM)
RUN.WORKSPACE['joint'] = WORKSPACE
RUN.OLD['RUNNER'] = PARENT.OLD['RUNNER']
require = RUN.require


def lease(tag, *, pilot=None):
    home = f'{ROOT}/joint/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3']
    if tag == 'pilot-joint':
        record = pilot
        args += ['-B', 'tools/evalscope/run_acceptance.py', '--mode', 'performance',
                 '--perf-lengths', '1024,4096', *DEADLINE, '--perf-repeats', '3',
                 '--binary', RUN.BUILD, '--model-dir', '$MODEL', '--qwen4-35b',
                 '--output', f'.q4t-work/{tag}/http', '--fixtures',
                 '$ENGINE/.q4t-work/q4-35b-perf-20261229/fixtures/performance',
                 '--reference', f'{ROOT}/inject/.q4t-work/validation/performance/results.json']
    else:
        record = RUN.read(tag + '-lease')
        args += ['-IB', *{
            'numeric-joint': [f'{ROOT}/check-joint.py', 'joint'],
            'validation': [f'{ROOT}/full-joint.py', PROGRAM],
            'natural': [f'{ROOT}/natural-joint.py'],
        }[tag]]
    cmd = record['command']
    n = record['nvml_session']
    end = n['shutdown']
    require(cmd[:-1] == [*args, '--port'] and 0 < int(cmd[-1]) < 65536
            and record['status'] == 'COMPLETED' and record['child_returncode'] == 0
            and record['performance_acceptance'] is False and record['compute_backend'] == 'nvml'
            and record['external_lease'] is False and record['lock_path'] == 'gpu-exclusive.lock'
            and record['nvml_worker_lifetime'] == end['worker_lifetime'] == 'lease'
            and n['worker_pid'] == end['worker_pid'] > 0 and n['worker_reaped'] is True
            and n['worker_returncode'] == 0 and n['status'] == end['status'] == 'OK'
            and end['operation'] == 'shutdown' and end['api_calls'] == ['shutdown']
            and n['completed_queries'] == n['queries'] == record['retained_samples'] > 0
            and re.fullmatch('[a-f0-9]{64}', record['retained_samples_sha256']), 'GPU lease')
    return cmd[-1]


def schedule(windows, records):
    """Each measured stage must finish before the next lease is acquired."""
    limits = {'pilot': 520, 'numeric-joint': 600, 'validation': 4800, 'natural': 1200}
    require(windows.keys() == records.keys() == limits.keys(), 'lease stages')
    previous = 0
    for name, limit in limits.items():
        events, record = windows[name], records[name]
        check_window(events, record, limit, [])
        require(previous <= events[0]['monotonic'], 'lease order')
        previous = record['finished']['monotonic']


def compare(before, after, *, pilot=False):
    tiers = TIERS[:2] if pilot else TIERS
    decode = QUAD['pairs'](before, after, tiers)
    result = {}
    for n in tiers:
        a, b = ([r for r in rows if r['length'] == n] for rows in (before, after))
        require(decode[n] >= .05, 'ordinary decode')
        require(b[0]['latency'] < a[0]['latency']
                and middle(b, 'latency') < middle(a, 'latency'), 'end-to-end time')
        if pilot:
            require(b[0]['ttft'] < a[0]['ttft'], 'uncached pilot first token')
        # Keep all TTFT observations for the separate engineering review.
        result[n] = dict(first_delta_ms=[1000 * (y['ttft'] - x['ttft'])
                                         for x, y in zip(a, b, strict=True)],
                         decode_gain=decode[n],
                         elapsed_reduction=1 - middle(b, 'latency') / middle(a, 'latency'))
    return result


def pilot():
    data = RUN.read('pilot-joint')
    port = lease('pilot-joint', pilot=data['lease'])
    server, status, plan = (data[k] for k in ('server', 'exit', 'plan'))
    cap, rows = data['capacity'], data['rows']
    check_window(RUN.read('pilot-window'), data['lease'], 520, rows)
    args = [RUN.BUILD, 'serve', '--model-dir', '$MODEL', '--port', port, '--max-seq', '1',
            '--max-prefill', '8192', '--max-len', '208896', '--max-tokens', '256', '--no-mtp',
            *DEADLINE]
    require(data['source'] == SOURCE and data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and data['runner'] == RUN.OLD['RUNNER']
            and data['build_cache'] == RUN.OLD['CACHE'] and data['evalscope'] == '1.12.0'
            and server['argv'] == args and not server['removed_environment']
            and server['effective_q4t_environment'] == {}
            and cap['requested'] == cap['reported_requested'] == cap['effective'] == RUN.OLD['CAP']
            and cap['matches_requested'] is True and cap['budget_feasible'] == 'true',
            'pilot build or options')
    RUN.OLD['cleanup'](data)
    require(data['quota']['peak_bytes'] == PARENT.read('pilot-inject')['quota']['peak_bytes']
            and status['http_output_checks_passed'] is True and status['server'] == 0
            and status['cleanup_failure'] is None and status['failure'] is None
            and status['partial_performance_matrix'] is True and status['performance_acceptance'] is False
            and status['full_five_tier_completed'] is False and status['completed'] == 2
            and plan['lengths'] == TIERS[:2] and plan['repeats'] == 3
            and plan['full_five_tier_requested'] is False
            and len({r['response_id'] for r in rows}) == len(rows), 'pilot scope or exit')
    for r in rows:
        timing = r['timing']
        require(r['success'] == r['released'] == 1 and r['outcome'] == 'success'
                and r['request_stream'] is True and r['response_id_valid'] is True
                and r['response_id'].startswith('chatcmpl-') and r['model'] == 'qwen4-35b-a3b'
                and timing['within_client_boundaries'] is True
                and 0 < r['ttft'] < r['latency'] < math.inf
                and math.isclose(timing['end_monotonic_seconds'] - timing['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0,
                'pilot request')
    return compare(PARENT.http('performance', 'inject')[:6], rows, pilot=True)


def numeric(obs, parent, qsa):
    require(qsa == dict(binary=QSA,
                        result='35B QSA passed 3 seeds, 25 lengths, single and paired slots'),
            'QSA difference check')
    common = ['expert_decode=pass layers=3 lanes=6144',
              'layers=40 slots=2 first=11751 second=13 decode_equal=1']
    require(obs['binary'] == CAPTURE and parent['binary'] == INJECT['CAPTURE']
            and obs['capture'] == ['ordered_projection=pass cases=23', *common]
            and parent['capture'] == ['ordered_projection=pass cases=17', *common]
            and len(obs['captures']) == 45 and obs['captures'] == parent['captures']
            and obs['comparison'] == parent['comparison']
            and all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'ordered arithmetic or independent CPU reference')


def contracts():
    parent = (PARENT.HERE / 'contracts.txt').read_text().splitlines()
    require(len(set(parent[:-1])) == 61 and parent[-1] == '61 tests, 61 passed, 0 failed, 0 skipped'
            and (HERE / 'contracts.txt').read_text().splitlines() == parent, 'host contracts')
    lease('numeric-joint')
    numeric(RUN.read('numeric-joint'), PARENT.read('numeric-inject'), RUN.read('qsa-joint'))


def validation():
    lease('validation')
    manifest = RUN.OLD['read']('quality')
    ordered = []
    for tag, items in [('small', manifest[:9]), ('long', manifest[9:])]:
        before, after = PARENT.http(tag, 'inject'), RUN.http(tag, 'joint')
        require(RUN.OLD['quality'](before, items) == RUN.OLD['quality'](after, items), 'retrieval')
        ordered.extend(after)
    for tag in ('small', 'long', 'performance'):
        require(RUN.read(tag)['quota']['peak_bytes'] == PARENT.read(tag)['quota']['peak_bytes'],
                'CUDA peak charge')
    rows = RUN.http('performance', 'joint')
    check_window(RUN.read('validation-window'), RUN.read('validation-lease'), 4800,
                 ordered + rows)
    return compare(PARENT.http('performance', 'inject'), rows)


def natural(before, after):
    PARENT.reference_report(before)
    RUN.reference_report(after)
    STAGING['HC']['same_responses'](before['rows'], after['rows'])
    require(before['server']['quota']['peak_bytes'] == after['server']['quota']['peak_bytes'],
            'natural CUDA peak charge')
    for n in ('1024', '4096', '16384'):
        a, b = before['q4t'][n], after['q4t'][n]
        require(b['first_s'] < a['first_s'] and b['elapsed_s'] < a['elapsed_s']
                and b['decode_tps'] >= 1.05 * a['decode_tps'], 'ordinary natural target')
    # Replay the separately captured no-MTP configuration and its counters.
    # The embedded historical MTP3 timings are never used for this decision.
    STAGING['plain']()
    return STAGING['plain_summary'](STAGING['RUN'].read('plain'), after)


def capabilities(records, logs):
    """Match the exported startup lines to each run's server log digest."""
    require(set(records) == set(logs) == {
        'pilot-joint', 'small', 'long', 'performance', 'natural'
    } and len(set(logs.values())) == 5, 'startup records')
    for tag, digest in logs.items():
        require(re.fullmatch('[a-f0-9]{64}', digest)
                and records[tag]['server_log_sha256'] == digest
                and records[tag]['lines'] == [
                    '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                    '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
                ], 'effective non-speculative mode')


def verify():
    records = {'pilot': RUN.read('pilot-joint')['lease']}
    for tag in ('numeric-joint', 'validation', 'natural'):
        records[tag] = RUN.read(tag + '-lease')
    schedule({tag: RUN.read(tag + '-window') for tag in records}, records)
    logs = {tag: RUN.read(tag)['server_log_sha256']
            for tag in ('pilot-joint', 'small', 'long', 'performance')}
    logs['natural'] = RUN.read('natural')['server']['server_log']
    capabilities(RUN.read('capabilities'), logs)
    print('Two-tier HTTP pilot', pilot())
    contracts()
    print('Five-tier comparison with the injection build', validation())
    lease('natural')
    print('Matched plain vLLM by length and metric', natural(PARENT.read('natural'),
                                                             RUN.read('natural')))


if __name__ == '__main__':
    verify()
