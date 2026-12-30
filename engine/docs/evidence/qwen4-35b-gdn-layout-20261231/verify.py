"""Check the ordinary 35B GDN layout study against its measured parent."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
PARENT = runpy.run_path(str(HERE.parent / 'qwen4-35b-balance-20261231/verify.py'))
CHECK = PARENT['ARENA']['PREVIOUS']
ROUND = runpy.run_path(str(HERE.parent / 'qwen4-35b-rounding-20261231/verify.py'))
RUN = PARENT['RUN']
require = RUN.require
FIRST = 'pilot-gdnpack'
SECOND = 'pilot-gdnwide'
THIRD = 'pilot-gdnflow'
SOURCE = 'e9f8af5ef21752d04b00cce82f07fe42452a6081'
WORKSPACE = '9b7d866394761abe455f58955a7cbb01f5763ce6'
PROGRAM = '0237c257c1fa4ebeaaf21c30305b21ee469475c937dee42a477dcd5dbf675869'

IDENTITY = {
    FIRST: (SOURCE, WORKSPACE, PROGRAM),
    SECOND: ('431173487a8fcd36a6c42dff49d31f761d0a0793',
             '9cf10fbc80e6b67a21dd81c738dd4556a68a6766',
             'c17baf4bc2ef3bdd2f2ce3f1e4156402e48fe758a6011a15866f64e17ec5e3cf'),
    THIRD: ('aa22b49ddf09256d65671aca8baede4cc513c941',
            '800f7b8a8c166211b68fd6512fc795413fbcc613',
            '8aaf9063df99fea47ba0db203f1bac17515e5241006f4fbad1e3d844225cf2ac'),
}


def read(name):
    return json.loads((HERE / f'{name}.json').read_bytes())


def check_mode(data, info, tag):
    source, workspace, program = IDENTITY[tag]
    require(info['source'] == source and info['workspace'] == data['workspace'] == workspace
            and data['binary'] == program and info['server_log_sha256'] == data['server_log_sha256']
            and isinstance(data['server_log_sha256'], str)
            and re.fullmatch(r'[a-f0-9]{64}', data['server_log_sha256'])
            and info['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and sorted(info['projections']) == sorted(PARENT['ARENA']['PROJECTIONS'])
            and '--no-mtp' in data['server']['argv']
            and data['server']['effective_q4t_environment'] == {}, 'ordinary GDN pilot identity')


def monitor_session(lease, samples):
    # The shared reader can also open legacy one-shot records. These
    # experiments specifically required one reaped worker per lease.
    require(lease.get('nvml_worker_lifetime') == 'lease'
            and isinstance(lease.get('nvml_session'), dict), 'expected lease-scoped NVML')
    ROUND['NVML']['verify_lease_samples'](lease, samples)


def check_coverage(samples, servers):
    for pid, requests in servers:
        start = requests[0]['timing']['start_monotonic_seconds']
        end = requests[-1]['timing']['end_monotonic_seconds']
        owners = [s['pids'] for s in samples if start <= s['monotonic'] <= end]
        require(type(pid) is int and pid > 0 and end > start
                and (end - start <= 1 or owners) and all(p == [pid] for p in owners),
                'GPU PID inside HTTP window')


def check_lease(tag, rows, seconds, servers=()):
    lease = read(tag + '-lease')
    window = read(tag + '-window')
    raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    require(sha256(raw).hexdigest() == lease['retained_samples_sha256'], 'query digest')
    monitor_session(lease, samples)
    require(type(lease['child_returncode']) is int and lease['child_returncode'] == 0 and lease['external_lease'] is False
            and lease['performance_acceptance'] is False and lease['compute_backend'] == 'nvml'
            and lease['lock_path'] == 'gpu-exclusive.lock'
            and lease['poll_interval_seconds'] == 1.0
            and lease['retained_samples'] == len(samples) > 0, 'exclusive monitor')
    pids = [pid for pid, _ in servers] if servers else None
    ordered_pids(samples, window[0]['monotonic'], window[1]['monotonic'], pids)
    check_coverage(samples, servers)
    PARENT['JOINT']['check_window'](window, lease, seconds, rows)
    port = lease['command'][-1]
    require(port.isdecimal() and 0 < int(port) < 65536, 'command port')
    return lease['command'][:-1], port


def pilot(tag, before):
    parent = RUN.read(PARENT['PILOT'])
    data = read(tag)
    rows = data['rows']
    check_mode(data, read(tag + '-modes'), tag)
    cmd, port = check_lease(tag, rows, 520, [(read(tag + '-modes')['server_pid'], rows)])
    expected = CHECK['command'](tag)
    expected[-2] = CHECK['ROOT'] + '/balance/.q4t-work/pilot-balance/http/results.json'
    argv = list(parent['server']['argv'])
    argv[5] = port
    require(re.fullmatch(r'[0-9a-f]{64}', data['results_sha256'])
            and data['results_sha256'] != parent['results_sha256']
            and parent['server_log_sha256'] != data['server_log_sha256'], 'pilot log or results')
    require(cmd == expected and data['server'] == dict(parent['server'], argv=argv)
            and all(data[k] == parent[k] for k in
                    ('plan', 'build_cache', 'evalscope', 'runner', 'exit', 'capacity')),
            'pilot contract')
    RUN.OLD['cleanup'](data)
    require(PARENT['ARENA']['peak'](parent, data) <= 0
            and len({r['response_id'] for r in rows}) == 6, 'peak or repeated ID')
    for row in rows:
        t = row['timing']
        require(row['success'] == row['released'] == 1 and row['outcome'] == 'success'
                and row['request_stream'] is True and row['response_id_valid'] is True
                and row['response_id'].startswith('chatcmpl-') and row['model'] == 'qwen4-35b-a3b'
                and t['within_client_boundaries'] is True and 0 < row['ttft'] < row['latency'] < math.inf
                and math.isclose(t['end_monotonic_seconds'] - t['start_monotonic_seconds'],
                                 row['latency'], abs_tol=1e-6)
                and 0 <= row['scheduler_ms'] <= row['elapsed_ms'] and row['mem_available_gb'] > 0,
                'HTTP stream or timing')
    result = CHECK['decode_decision'](before, rows, [1024, 4096])
    require(json.loads(json.dumps(result, allow_nan=False)) == read(tag + '-result'),
            'pilot decision')
    return result['misses']


def distinct_stages():
    last = -math.inf
    logs, results, ids = set(), set(), set()
    for tag in IDENTITY:
        window = read(tag + '-window')
        require(last < window[0]['monotonic'], 'stage order')
        last = window[-1]['monotonic']
        data = read(tag)
        logs.add(data['server_log_sha256'])
        results.add(data['results_sha256'])
        ids.update(row['response_id'] for row in data['rows'])
    require(len(logs) == len(results) == len(IDENTITY) and len(ids) == 6 * len(IDENTITY),
            'duplicate records across candidates')


NUMERIC = 'numeric-gdnflow'
CANDIDATE = PARENT['STAGING']['HC']['rules']()
CANDIDATE.HERE = HERE
CANDIDATE.OLD['RUNNER'] = RUN.OLD['RUNNER']
CANDIDATE.PROGRAM.update(gdnflow=IDENTITY[THIRD][2], expert=IDENTITY[THIRD][2])
CANDIDATE.WORKSPACE['gdnflow'] = IDENTITY[THIRD][1]


def ordered_pids(samples, lower, upper, expected):
    """Check each sampled owner and the actual order across three servers."""
    result = []
    previous = lower
    require(samples[0]['pids'] == samples[-1]['pids'] == [], 'busy lease boundary')
    for sample in samples:
        pids = sample['pids']
        require(sample['device_count'] == 1 and previous < sample['monotonic'] <= upper
                and isinstance(pids, list) and len(pids) <= 1, 'time, device or concurrent clients')
        previous = sample['monotonic']
        if pids:
            pid = pids[0]
            require(type(pid) is int and pid > 0, 'GPU pid')
            if not result or result[-1] != pid:
                result.append(pid)
    require(result and len(set(result)) == len(result), 'no samples or repeated server')
    if expected is None:
        require(len(result) == 1, 'single model process')
    else:
        require(result == expected, 'observed server order')


def stage_command(tag, previous, seconds, rows, servers=()):
    script = {NUMERIC: 'check', 'validation': 'full', 'natural': 'natural'}[tag]
    command, port = check_lease(tag, rows, seconds, servers)
    root = CHECK['ROOT']
    home = f'{root}/gdnflow/.q4t-work/{tag}/isolated-home'
    expected = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                f'{root}/{script}-gdnflow.py']
    if tag != 'natural':
        expected.append(IDENTITY[THIRD][2])
    require(command == expected + ['--port'] and read(previous + '-window')[-1]['monotonic']
            < read(tag + '-window')[0]['monotonic'], 'stage sequence or command')
    return port


def numeric(data, parent):
    direct = data['direct']
    total = sum((2, 3, 4, 5, 127, 128, 129, 1006, 4096, 8192))
    require(direct == dict(layout_words=12352 * 2048 + 2048 * 4096, cases=32,
                          outputs=12352 + 12288 * total + 2048 * (total + 1), mismatches=0),
            'layout round trip, tail, single-row or batched differences')
    require(data['binary'] == '84f3927069dea2dac38fc2ae956a466e1ca25c87b8f856f8c7a5430308478286'
            and data['capture'] == ['ordered_projection=pass cases=24',
                                    'expert_decode=pass layers=3 lanes=6144',
                                    'layers=40 slots=2 first=11751 second=13 decode_equal=1']
            and data['probe'] == '3916b3cd5ab94fd2035efd58ebd2afae659ac243ff7fa24fe17016728515f279'
            and data['contracts'] == '27b8d272e2ce262243339d19f68ca231cf13891dca2048c6f473e6baf75db111'
            and data['reference_script'] ==
            '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f'
            and data['debug_weight'] ==
            'c9204928d55fb2dddd1763f9254460cb6037cdb36cf6c0ffe4f1308a3ae9813f'
            and data['driver'] == 'aaf10be88b6c83367343f27bb41cc886688dd604dc833b806eb962982fe68157',
            'numeric program, first QKV dump or real model contract')
    require(len(data['captures']) == 45 and data['captures'] == parent['captures']
            and data['comparison'] == parent['comparison']
            and all(0 <= data['comparison'][key] <= .15 for key in ('logits_l2', 'decode_l2')),
            'native capture or independent two-step CPU comparison')


def verify_numeric():
    stage_command(NUMERIC, THIRD, 600, [])
    numeric(read(NUMERIC), RUN.read(PARENT['NUMERIC']))
    require(sha256((HERE / 'layout-probe.cu.in').read_bytes()).hexdigest() ==
            '0724ced750a5babd59abb18c4666ee38d179ed86e12847254103935b655761c4'
            and (HERE / 'contracts.txt').read_bytes() == (RUN.HERE / 'contracts.txt').read_bytes(),
            'numeric probe or required-list result')


def validation():
    rows = []
    servers = []
    tiers = PARENT['JOINT']['TIERS']
    manifest = RUN.OLD['read']('quality')
    logs = set()
    for tag, tasks in [('small', manifest[:9]), ('long', manifest[9:]), ('performance', None)]:
        modes = read(tag + '-modes')
        parent, data = RUN.read(tag), read(tag)
        check_mode(data, modes, THIRD)
        logs.add(data['server_log_sha256'])
        require(PARENT['ARENA']['peak'](parent, data) <= 0
                and all(parent[key] == data[key] for key in
                        ('exit', 'build_cache', 'plan', 'capacity', 'runner', 'evalscope'))
                and data['server_log_sha256'] != parent['server_log_sha256']
                and re.fullmatch(r'[a-f0-9]{64}', data['results_sha256'])
                and data['results_sha256'] != parent['results_sha256'], 'validation conditions')
        old = RUN.http(tag, 'balance')
        new = CANDIDATE.http(tag, 'gdnflow')
        if tasks is not None:
            RUN.OLD['cache_paths'](old, quality=True)
            RUN.OLD['cache_paths'](new, quality=True)
            require(RUN.OLD['quality'](old, tasks) == RUN.OLD['quality'](new, tasks)
                    and [r['id'] for r in old] == [r['id'] for r in new], 'retrieval')
        servers.append((modes['server_pid'], new))
        rows.extend(new)
    port = stage_command('validation', NUMERIC, 4800, rows, servers)
    require(read('small')['server']['argv'][5] == port and len(logs) == len({pid for pid, _ in servers}) == 3
            and len(rows) == len({r['response_id'] for r in rows}) == 26, 'three servers')
    result = CHECK['decode_decision'](old, new, tiers)
    require(json.loads(json.dumps(result, allow_nan=False)) == read('validation-result'),
            'five-tier decision')
    return result['misses']


def check_scope(folder):
    stages = set(IDENTITY) | {NUMERIC, 'validation'}
    http = set(IDENTITY) | {'small', 'long', 'performance'}
    expected = {NUMERIC + '.json'}
    expected.update(tag + ending for tag in stages
                    for ending in ('-lease.json', '-window.json', '-queries.jsonl'))
    expected.update(tag + ending for tag in http for ending in ('.json', '-modes.json'))
    expected.update(tag + '-result.json' for tag in stages if tag != NUMERIC)
    actual = {p.name for p in folder.iterdir() if p.suffix in ('.json', '.jsonl')
              and p.name != 'change-validation.json'}
    require(actual == expected, 'unexpected stage or missing evidence')


def verify():
    check_scope(HERE)
    before = PARENT['pilot'](RUN.read('capabilities')[PARENT['PILOT']])
    first = pilot(FIRST, before)
    second = pilot(SECOND, before)
    third = pilot(THIRD, before)
    distinct_stages()
    require(first == [(4096, 'decode')], 'input-only stop reason')
    require(second == [(n, gate) for n in (1024, 4096)
                       for gate in ('decode', 'first total', 'median total')],
            'direct output stop reasons')
    require(not third, 'asynchronous pilot below threshold')
    verify_numeric()
    misses = validation()
    require((45056, 'first total') in misses, 'missing 44K cold-request guard')
    print('NO_GO', FIRST, first, SECOND, second, THIRD, misses)


if __name__ == '__main__':
    verify()
