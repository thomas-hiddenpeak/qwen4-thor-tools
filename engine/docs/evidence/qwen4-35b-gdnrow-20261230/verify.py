"""Replay the GDN row stop decision. Verification cannot promote the trial."""
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
INJECT = runpy.run_path(str(HERE.parent / 'qwen4-35b-inject-20261230/verify.py'))
PARENT = INJECT['RUN']
STAGING = INJECT['STAGING']
QUAD = INJECT['QUAD']
ROOT = INJECT['ROOT']
TIERS = INJECT['TIERS']
middle = INJECT['middle']
DEADLINE = STAGING['DEADLINE']
SOURCE = 'ddc52d61c91dd13993a5501cff2b0dc2949ad47c'
PROGRAM = '76e676b18b7964b25d5dad3b63ccf4291f970329bd0bf30dea6d175ec21879ac'
WORKSPACE = 'c23090b25d7fd5f33bb40b3278f0033ce9d7843f'
CAPTURE = 'e6c9912b0328e098ad2410a88de7a9bf2771e3742119ffd1f1e32da4671258b1'

# Load a private instance. The parent still validates its own worktree and
# paths, including the 'expert' program binding in reference_report().
RUN = STAGING['HC']['rules']()
RUN.HERE = HERE
RUN.PROGRAM.update(gdnrow=PROGRAM, expert=PROGRAM)
RUN.WORKSPACE['gdnrow'] = WORKSPACE
RUN.OLD['RUNNER'] = PARENT.OLD['RUNNER']
require = RUN.require


def lease(tag, *, pilot=None):
    home = f'{ROOT}/gdnrow/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3']
    if tag == 'pilot-gdnrow':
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
            'numeric-gdnrow': [f'{ROOT}/check-gdnrow.py', 'gdnrow'],
            'validation': [f'{ROOT}/full-gdnrow.py', PROGRAM],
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


def check_window(events, record, limit, rows):
    """Compare on-device monotonic times, never client estimates of UTC."""
    start, stop = events
    finished = record['finished']
    lower, upper = start['monotonic'], stop['monotonic']
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and stop['status'] == record['status'] == 'COMPLETED'
            and start['pid'] == stop['pid'] == finished['pid'] > 0
            and 0 < lower < upper <= finished['monotonic'] <= lower + limit, 'lease window')
    if rows:
        STAGING['HC']['single_stream'](rows)
        require(lower <= rows[0]['timing']['start_monotonic_seconds']
                and rows[-1]['timing']['end_monotonic_seconds'] <= upper, 'HTTP outside lease')


def compare(before, after, *, pilot=False):
    tiers = TIERS[:2] if pilot else TIERS
    decode = QUAD['pairs'](before, after, tiers)
    result = {}
    for n in tiers:
        a, b = ([r for r in rows if r['length'] == n] for rows in (before, after))
        require(decode[n] >= .02, 'ordinary decode')
        require(middle(b, 'latency') < middle(a, 'latency'), 'median end-to-end time')
        # Only one startup per side. Expose every first-token delta for
        # engineering review, separating cold requests from cache restores.
        result[n] = dict(first_elapsed_delta=b[0]['latency'] - a[0]['latency'],
                         first_delta_ms=[1000 * (y['ttft'] - x['ttft'])
                                         for x, y in zip(a, b, strict=True)],
                         decode_gain=decode[n],
                         elapsed_reduction=1 - middle(b, 'latency') / middle(a, 'latency'))
    missed = [n for n in tiers if result[n]['first_elapsed_delta'] >= 0]
    return dict(decision='NO_GO' if missed else 'GO', missed_first=missed, tiers=result)


def pilot():
    data = RUN.read('pilot-gdnrow')
    port = lease('pilot-gdnrow', pilot=data['lease'])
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
    result = compare(PARENT.http('performance', 'inject')[:6], rows, pilot=True)
    require(result['decision'] == 'GO', 'pilot first end-to-end time')
    return result


def numeric(obs, parent):
    common = ['expert_decode=pass layers=3 lanes=6144',
              'layers=40 slots=2 first=11751 second=13 decode_equal=1']
    require(obs['binary'] == CAPTURE and parent['binary'] == INJECT['CAPTURE']
            and obs['capture'] == ['ordered_projection=pass cases=18', *common]
            and parent['capture'] == ['ordered_projection=pass cases=17', *common]
            and len(obs['captures']) == 45 and obs['captures'] == parent['captures']
            and obs['comparison'] == parent['comparison']
            and all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'ordered arithmetic or independent CPU reference')


def contracts():
    parent = (PARENT.HERE / 'contracts.txt').read_text().splitlines()
    require(len(set(parent[:-1])) == 61 and parent[-1] == '61 tests, 61 passed, 0 failed, 0 skipped'
            and (HERE / 'contracts.txt').read_text().splitlines() == parent, 'host contracts')
    lease('numeric-gdnrow')
    numeric(RUN.read('numeric-gdnrow'), PARENT.read('numeric-inject'))


def validation():
    lease('validation')
    manifest = RUN.OLD['read']('quality')
    ordered = []
    for tag, items in [('small', manifest[:9]), ('long', manifest[9:])]:
        before, after = PARENT.http(tag, 'inject'), RUN.http(tag, 'gdnrow')
        require(RUN.OLD['quality'](before, items) == RUN.OLD['quality'](after, items), 'retrieval')
        ordered.extend(after)
    for tag in ('small', 'long', 'performance'):
        require(RUN.read(tag)['quota']['peak_bytes'] == PARENT.read(tag)['quota']['peak_bytes'],
                'CUDA peak charge')
    rows = RUN.http('performance', 'gdnrow')
    check_window(RUN.read('validation-window'), RUN.read('validation-lease'), 4800,
                 ordered + rows)
    return replay_stop(PARENT.http('performance', 'inject'), rows)


def replay_stop(before, after):
    # The original first-request gate remains binding. The measurement
    # failed it, so a successful audit must reproduce that specific miss.
    result = compare(before, after)
    require(result['decision'] == 'NO_GO' and result['missed_first'] == [204800]
            and result['tiers'][204800]['first_elapsed_delta'] > 0
            and [i for i, (a, b) in enumerate(zip(before, after, strict=True))
                 if b['latency'] >= a['latency']] == [12], '200K stop decision')
    return result


def capabilities(records, logs):
    require(set(records) == set(logs) == {
        'pilot-gdnrow', 'small', 'long', 'performance'
    } and len(set(logs.values())) == 4, 'startup records')
    for tag, digest in logs.items():
        require(re.fullmatch('[a-f0-9]{64}', digest)
                and records[tag]['server_log_sha256'] == digest
                and records[tag]['lines'] == [
                    '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                    '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
                ], 'effective non-speculative mode')


def verify():
    logs = {tag: RUN.read(tag)['server_log_sha256']
            for tag in ('pilot-gdnrow', 'small', 'long', 'performance')}
    require(not any((HERE / f'{name}.json').exists() for name in ('natural', 'natural-lease')),
            'unexpected natural run after stop')
    capabilities(RUN.read('capabilities'), logs)
    print('Two-tier HTTP pilot', pilot())
    contracts()
    print('Five-tier decision', validation())
    print('NO_GO: the first 200K request took longer. Natural evaluation was not started.')


if __name__ == '__main__':
    verify()
