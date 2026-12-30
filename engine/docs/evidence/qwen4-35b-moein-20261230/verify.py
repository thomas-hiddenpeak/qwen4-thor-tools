"""Replay the ordinary 35B router and shared expert projection measurements."""
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
JOINT = runpy.run_path(str(HERE.parent / 'qwen4-35b-joint-20261230/verify.py'))
# Use the accepted joint build as the only parent. The earlier GDN study
# supplies its predeclared single-token comparison and lease window rules.
PARENT = JOINT['RUN']
STAGING = JOINT['STAGING']
ROOT = JOINT['ROOT']
TIERS = JOINT['TIERS']
DEADLINE = STAGING['DEADLINE']
check_window = JOINT['check_window']
SOURCE = 'a4d5641591896364e4a7269a7ecf44fe9c6139bc'
PROGRAM = '97d259448928ca6fefd8fc5cebe233417ad5f8ccb32582ed33537d528ebd6e6d'
WORKSPACE = '2b92bf7580a757a166347c5ad3ae4a5e5fe64836'
CAPTURE = 'eb79735ef041b60e2aacfc772d9e8fb02a130010ef9e7b02ee973687bacf9794'
QSA = '0e244a9bf70e07fc47769c6be20863afaf8e2b1dd47321b08e0729d578af22da'

# Load a private instance. The parent still validates its own worktree and
# paths, including the 'expert' program binding in reference_report().
RUN = STAGING['HC']['rules']()
RUN.HERE = HERE
RUN.PROGRAM.update(moein=PROGRAM, expert=PROGRAM)
RUN.WORKSPACE['moein'] = WORKSPACE
RUN.OLD['RUNNER'] = PARENT.OLD['RUNNER']
require = RUN.require


def lease(tag, *, pilot=None):
    home = f'{ROOT}/moein/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3']
    if tag == 'pilot-moein':
        record = pilot
        args += ['-B', 'tools/evalscope/run_acceptance.py', '--mode', 'performance',
                 '--perf-lengths', '1024,4096', *DEADLINE, '--perf-repeats', '3',
                 '--binary', RUN.BUILD, '--model-dir', '$MODEL', '--qwen4-35b',
                 '--output', f'.q4t-work/{tag}/http', '--fixtures',
                 '$ENGINE/.q4t-work/q4-35b-perf-20261229/fixtures/performance',
                 '--reference', f'{ROOT}/joint/.q4t-work/validation/performance/results.json']
    else:
        record = RUN.read(tag + '-lease')
        args += ['-IB', *{
            'numeric-moein': [f'{ROOT}/check-moein.py', 'moein'],
            'validation': [f'{ROOT}/full-moein.py', PROGRAM],
            'natural': [f'{ROOT}/natural-moein.py'],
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
    limits = {'pilot': 520, 'numeric-moein': 600, 'validation': 4800, 'natural': 1200}
    require(windows.keys() == records.keys() == limits.keys(), 'lease stages')
    previous = 0
    for name, limit in limits.items():
        events, record = windows[name], records[name]
        check_window(events, record, limit, [])
        require(previous <= events[0]['monotonic'], 'lease order')
        previous = record['finished']['monotonic']


def compare(before, after, *, pilot=False):
    result = JOINT['GDN']['compare'](before, after, pilot=pilot)
    require(result['decision'] == 'GO', 'first request end-to-end time')
    return result['tiers']


def pilot():
    data = RUN.read('pilot-moein')
    port = lease('pilot-moein', pilot=data['lease'])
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
    require(data['quota']['peak_bytes'] == PARENT.read('pilot-joint')['quota']['peak_bytes']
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
                and r['actual_input'] + r['requested_max_tokens'] <= RUN.OLD['CAP']['max_len']
                and r['actual_output'] == r['requested_max_tokens'] == 256
                and math.isclose(timing['end_monotonic_seconds'] - timing['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0,
                'pilot request')
    return compare(PARENT.http('performance', 'joint')[:6], rows, pilot=True)


def numeric(obs, parent, qsa):
    require(qsa == dict(binary=QSA,
                        result='35B QSA passed 3 seeds, 25 lengths, single and paired slots'),
            'QSA difference check')
    common = ['expert_decode=pass layers=3 lanes=6144',
              'layers=40 slots=2 first=11751 second=13 decode_equal=1']
    require(obs['binary'] == CAPTURE and parent['binary'] == JOINT['CAPTURE']
            and obs['capture'] == ['ordered_projection=pass cases=24', *common]
            and parent['capture'] == ['ordered_projection=pass cases=23', *common]
            and len(obs['captures']) == 45 and obs['captures'] == parent['captures']
            and obs['comparison'] == parent['comparison']
            and all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'ordered arithmetic or independent CPU reference')


def contracts():
    parent = (PARENT.HERE / 'contracts.txt').read_text().splitlines()
    require(len(set(parent[:-1])) == 61 and parent[-1] == '61 tests, 61 passed, 0 failed, 0 skipped'
            and (HERE / 'contracts.txt').read_text().splitlines() == parent, 'host contracts')
    lease('numeric-moein')
    numeric(RUN.read('numeric-moein'), PARENT.read('numeric-joint'), RUN.read('qsa-moein'))


def validation():
    lease('validation')
    manifest = RUN.OLD['read']('quality')
    ordered = []
    for tag, items in [('small', manifest[:9]), ('long', manifest[9:])]:
        before, after = PARENT.http(tag, 'joint'), RUN.http(tag, 'moein')
        require(RUN.OLD['quality'](before, items) == RUN.OLD['quality'](after, items), 'retrieval')
        ordered.extend(after)
    for tag in ('small', 'long', 'performance'):
        require(RUN.read(tag)['quota']['peak_bytes'] == PARENT.read(tag)['quota']['peak_bytes'],
                'CUDA peak charge')
    rows = RUN.http('performance', 'moein')
    check_window(RUN.read('validation-window'), RUN.read('validation-lease'), 4800,
                 ordered + rows)
    return compare(PARENT.http('performance', 'joint'), rows)


def natural(before, after):
    PARENT.reference_report(before)
    RUN.reference_report(after)
    STAGING['HC']['same_responses'](before['rows'], after['rows'])
    require(before['server']['quota']['peak_bytes'] == after['server']['quota']['peak_bytes'],
            'natural CUDA peak charge')
    for n in ('1024', '4096', '16384'):
        a, b = before['q4t'][n], after['q4t'][n]
        require(0 < b['first_s'] < b['elapsed_s'] and b['elapsed_s'] < a['elapsed_s']
                and b['decode_tps'] >= 1.02 * a['decode_tps'], 'ordinary natural target')
    first = {n: 1000 * (after['q4t'][n]['first_s'] - before['q4t'][n]['first_s'])
             for n in before['q4t']}
    # Replay the separately captured no-MTP configuration and its counters.
    # The embedded historical MTP3 timings are never used for this decision.
    STAGING['plain']()
    return first, STAGING['plain_summary'](STAGING['RUN'].read('plain'), after)


def capabilities(records, logs):
    """Match the exported startup lines to each run's server log digest."""
    require(set(records) == set(logs) == {
        'pilot-moein', 'small', 'long', 'performance', 'natural'
    } and len(set(logs.values())) == 5, 'startup records')
    for tag, digest in logs.items():
        require(re.fullmatch('[a-f0-9]{64}', digest)
                and records[tag]['server_log_sha256'] == digest
                and records[tag]['lines'] == [
                    '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                    '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
                ], 'effective non-speculative mode')


def verify():
    # A failed five-tier decision ends the study before natural requests
    # exist. Report that decision before loading any later-stage evidence.
    print('Two-tier HTTP pilot', pilot())
    contracts()
    print('Five-tier comparison with the joint build', validation())
    records = {'pilot': RUN.read('pilot-moein')['lease']}
    for tag in ('numeric-moein', 'validation', 'natural'):
        records[tag] = RUN.read(tag + '-lease')
    schedule({tag: RUN.read(tag + '-window') for tag in records}, records)
    logs = {tag: RUN.read(tag)['server_log_sha256']
            for tag in ('pilot-moein', 'small', 'long', 'performance')}
    logs['natural'] = RUN.read('natural')['server']['server_log']
    capabilities(RUN.read('capabilities'), logs)
    lease('natural')
    first, matched = natural(PARENT.read('natural'), RUN.read('natural'))
    print('Natural first-token changes in ms for separate review', first)
    print('Matched plain vLLM by length and metric', matched)


if __name__ == '__main__':
    verify()
