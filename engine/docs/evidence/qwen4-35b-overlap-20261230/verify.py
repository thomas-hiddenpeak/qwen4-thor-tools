"""Replay the two plain 35B HTTP pilots and the gated combined trial."""

import math
from pathlib import Path
import re
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
JOINT = runpy.run_path(str(HERE.parent / 'qwen4-35b-joint-20261230/verify.py'))
PARENT = JOINT['RUN']
STAGING = JOINT['STAGING']
ROOT = JOINT['ROOT']
TIERS = JOINT['TIERS']
DEADLINE = STAGING['DEADLINE']
require = PARENT.require
PREFETCH = ('c72779ab0e2bd59e78b35654f70a0a06f8c38c7b',
            'd1413c9f49e6366c3ec46de288aa70c0cdeadf9f',
            'dedafde2482dabd65e014ab29a87b81c17ca438362e0047909056820abd9b255')
OVERLAP = ('ea8e42434e9efe9ef2e2400de548165573ef2ec8',
           'd44b186023971feec882a9eb3657ab67f22af9cd',
           '7f4e38780c36aecbfb8cbc9bcdf9e7260780fc5e94465b291a834bc12279d60d')
RUN = STAGING['HC']['rules']()
RUN.HERE = HERE
RUN.PROGRAM.update(overlap=OVERLAP[2], expert=OVERLAP[2])
RUN.WORKSPACE['overlap'] = OVERLAP[1]
RUN.OLD['RUNNER'] = PARENT.OLD['RUNNER']


def first_changes(before, after):
    """Only the first request at 4K or above had a full prefill."""
    return [(y['ttft'] - x['ttft']) * 1000 for x, y in zip(before, after, strict=True)]


def single_decision(before, after):
    gains = JOINT['QUAD']['pairs'](before, after, TIERS[:2])
    short = median(r['ttft'] for r in after[:3]) / median(r['ttft'] for r in before[:3])
    long = after[3]['ttft'] / before[3]['ttft']
    require(.95 < short < 1 and .95 < long < 1
            and after[0]['latency'] > before[0]['latency'], 'expected prefetch stop')
    return dict(decision='NO_GO', reductions=[1 - short, 1 - long],
                decode_gain=gains, first_delta_ms=first_changes(before, after))


def combined_decision(before, after, *, pilot):
    # Preserve the existing joint trial's 5% ordinary decode and both total
    # latency guards. Check the uncached first tokens in the full run too.
    result = JOINT['compare'](before, after, pilot=pilot)
    require(all(item['first_delta_ms'][0] < 0 for item in result.values()),
            'uncached first token')
    if pilot:
        require(median(r['ttft'] for r in after[:3]) < median(r['ttft'] for r in before[:3]),
                '1K median first token')
    return result


def command(tag):
    folder = 'prefetch' if tag == 'pilot-prefetch' else 'overlap'
    home = f'{ROOT}/{folder}/.q4t-work/{tag}/isolated-home'
    argv = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3']
    if tag in ('pilot-prefetch', 'pilot-overlap'):
        argv += ['-B', 'tools/evalscope/run_acceptance.py', '--mode', 'performance',
                 '--perf-lengths', '1024,4096', *DEADLINE, '--perf-repeats', '3',
                 '--binary', RUN.BUILD, '--model-dir', '$MODEL', '--qwen4-35b',
                 '--output', f'.q4t-work/{tag}/http', '--fixtures',
                 '$ENGINE/.q4t-work/q4-35b-perf-20261229/fixtures/performance',
                 '--reference', f'{ROOT}/joint/.q4t-work/pilot-joint/http/results.json']
    else:
        argv += ['-IB', *{
            'numeric-overlap': [f'{ROOT}/check-overlap.py', 'overlap'],
            'validation': [f'{ROOT}/full-overlap.py', OVERLAP[2]],
            'natural': [f'{ROOT}/natural-overlap.py'],
        }[tag]]
    return [*argv, '--port']


def lease(tag, receipt):
    cmd = receipt['command']
    n = receipt['nvml_session']
    end = n['shutdown']
    require(cmd[:-1] == command(tag) and cmd[-1].isdecimal() and 0 < int(cmd[-1]) < 65536
            and receipt['status'] == 'COMPLETED' and receipt['child_returncode'] == 0
            and receipt['performance_acceptance'] is False and receipt['compute_backend'] == 'nvml'
            and receipt['external_lease'] is False and receipt['lock_path'] == 'gpu-exclusive.lock'
            and receipt['nvml_worker_lifetime'] == end['worker_lifetime'] == 'lease'
            and n['worker_pid'] == end['worker_pid'] > 0 and n['worker_reaped'] is True
            and n['worker_returncode'] == 0 and n['status'] == end['status'] == 'OK'
            and end['operation'] == 'shutdown' and end['api_calls'] == ['shutdown']
            and n['completed_queries'] == n['queries'] == receipt['retained_samples'] > 0
            and re.fullmatch('[a-f0-9]{64}', receipt['retained_samples_sha256']), 'GPU lease')
    return cmd[-1]


def schedule(stages):
    previous = 0
    for tag, limit, rows in stages:
        receipt = (RUN.read(tag)['lease'] if tag.startswith('pilot-')
                   else RUN.read(tag + '-lease'))
        events = RUN.read(tag + '-window')
        lease(tag, receipt)
        JOINT['check_window'](events, receipt, limit, rows)
        require(previous <= events[0]['monotonic'], 'stage order')
        previous = receipt['finished']['monotonic']


def capabilities(records, logs):
    require(set(records) == set(logs) and len(set(logs.values())) == len(logs),
            'startup records')
    for tag, digest in logs.items():
        require(re.fullmatch('[a-f0-9]{64}', digest)
                and records[tag]['server_log_sha256'] == digest
                and records[tag]['lines'] == [
                    '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                    '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
                ], 'effective non-speculative mode')


def pilot(data, baseline, tag, identity):
    rows = data['rows']
    argv = list(baseline['server']['argv'])
    argv[5] = lease(tag, data['lease'])
    require((data['source'], data['workspace'], data['binary']) == identity
            and data['server']['argv'] == argv and not data['server']['removed_environment']
            and data['server']['effective_q4t_environment'] == {}
            and all(data[k] == baseline[k] for k in ('runner', 'build_cache', 'evalscope',
                                                      'capacity', 'plan', 'exit')),
            'pilot build or options')
    RUN.OLD['cleanup'](data)
    require(data['quota']['peak_bytes'] <= baseline['quota']['peak_bytes']
            and len({r['response_id'] for r in rows}) == len(rows), 'pilot scope or peak')
    for r in rows:
        t = r['timing']
        require(r['success'] == r['released'] == 1 and r['outcome'] == 'success'
                and r['request_stream'] is True and r['response_id_valid'] is True
                and r['response_id'].startswith('chatcmpl-') and r['model'] == 'qwen4-35b-a3b'
                and t['within_client_boundaries'] is True
                and 0 < r['ttft'] < r['latency'] < math.inf
                and math.isclose(t['end_monotonic_seconds'] - t['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0,
                'pilot request')
    return rows


def pilots():
    JOINT['pilot']()
    baseline = PARENT.read('pilot-joint')
    standalone = pilot(RUN.read('pilot-prefetch'), baseline, 'pilot-prefetch', PREFETCH)
    combined = pilot(RUN.read('pilot-overlap'), baseline, 'pilot-overlap', OVERLAP)
    print('Standalone prompt result', single_decision(baseline['rows'], standalone))
    print('Combined HTTP pilot', combined_decision(baseline['rows'], combined, pilot=True))
    return [('pilot-prefetch', 520, standalone), ('pilot-overlap', 520, combined)]


CAPTURE = 'e28f77238267e694d8b6befc1c320f2a94a74e8eb71b7b892eef776f23c3b635'
QSA = '9ed0c7f401fb3ffbdabd76ce44a8e99be21bb2e23d38ab153e762c563f99d396'


def numeric(obs, parent, qsa):
    require(qsa == dict(binary=QSA,
                        result='35B QSA passed 3 seeds, 25 lengths, single and paired slots'),
            'QSA difference check')
    common = ['expert_decode=pass layers=3 lanes=6144',
              'layers=40 slots=2 first=11751 second=13 decode_equal=1']
    require(obs['binary'] == CAPTURE and parent['binary'] == JOINT['CAPTURE']
            and obs['capture'] == ['ordered_projection=pass cases=27', *common]
            and parent['capture'] == ['ordered_projection=pass cases=23', *common]
            and len(obs['captures']) == 45 and obs['captures'] == parent['captures']
            and obs['comparison'] == parent['comparison']
            and all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'ordered arithmetic or independent CPU reference')


def contracts():
    parent = (PARENT.HERE / 'contracts.txt').read_text().splitlines()
    require(len(set(parent[:-1])) == 61 and parent[-1] == '61 tests, 61 passed, 0 failed, 0 skipped'
            and (HERE / 'contracts.txt').read_text().splitlines() == parent, 'host contracts')
    numeric(RUN.read('numeric-overlap'), PARENT.read('numeric-joint'), RUN.read('qsa-overlap'))


def validation():
    manifest = RUN.OLD['read']('quality')
    # The wrapper binds the first server to its recorded port. Later
    # servers take fresh loopback ports after the previous one exits.
    require(RUN.read('small')['server']['argv'][5] == RUN.read('validation-lease')['command'][-1],
            'validation port')
    ordered = []
    for tag, tasks in [('small', manifest[:9]), ('long', manifest[9:])]:
        a, b = PARENT.http(tag, 'joint'), RUN.http(tag, 'overlap')
        require(RUN.OLD['quality'](a, tasks) == RUN.OLD['quality'](b, tasks), 'retrieval')
        require([r['id'] for r in a] == [r['id'] for r in b], 'retrieval order')
        ordered.extend(b)
    for tag in ('small', 'long', 'performance'):
        require(RUN.read(tag)['quota']['peak_bytes'] <= PARENT.read(tag)['quota']['peak_bytes'],
                'CUDA peak charge')
    before, after = PARENT.http('performance', 'joint'), RUN.http('performance', 'overlap')
    print('Five-tier comparison', combined_decision(before, after, pilot=False))
    return ordered + after


def natural(before, after):
    PARENT.reference_report(before)
    RUN.reference_report(after)
    STAGING['HC']['same_responses'](before['rows'], after['rows'])
    require(after['server']['quota']['peak_bytes'] <= before['server']['quota']['peak_bytes'],
            'natural CUDA peak charge')
    for n in ('1024', '4096', '16384'):
        a, b = before['q4t'][n], after['q4t'][n]
        require(b['first_s'] < a['first_s'] and b['elapsed_s'] < a['elapsed_s']
                and b['decode_tps'] >= 1.05 * a['decode_tps'], 'ordinary natural target')
    STAGING['plain']()
    return STAGING['plain_summary'](STAGING['RUN'].read('plain'), after)


def check_stop_boundary(folder):
    # The separate asynchronous copy study stopped before any numerical or
    # full-tier work. It cannot borrow results from the second program.
    require({path.name for path in folder.glob('*prefetch*.json')} == {
        'pilot-prefetch.json', 'pilot-prefetch-window.json'
    }, 'unexpected standalone evidence')


def verify():
    check_stop_boundary(HERE)
    stages = pilots()
    contracts()
    stages.append(('numeric-overlap', 600, []))
    stages.append(('validation', 4800, validation()))
    stages.append(('natural', 1200, []))
    schedule(stages)
    logs = {tag: RUN.read(tag)['server_log_sha256']
            for tag in ('pilot-prefetch', 'pilot-overlap', 'small', 'long', 'performance')}
    reference = RUN.read('natural')
    logs['natural'] = reference['server']['server_log']
    capabilities(RUN.read('capabilities'), logs)
    print('Plain vLLM targets by length and metric', natural(PARENT.read('natural'), reference))


if __name__ == '__main__':
    verify()
