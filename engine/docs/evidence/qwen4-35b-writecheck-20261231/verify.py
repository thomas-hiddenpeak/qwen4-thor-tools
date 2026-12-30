"""Replay three independent ordinary 35B studies on one fixed parent."""

from pathlib import Path
import math
import re
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
JOINT = runpy.run_path(str(HERE.parent / 'qwen4-35b-joint-20261230/verify.py'))
PARENT = JOINT['RUN']
RUN = JOINT['STAGING']['HC']['rules']()
RUN.HERE = HERE
ROOT = JOINT['ROOT']
TAG = 'pilot-writecheck'
HC = 'pilot-hcstream'
HEAD = 'pilot-headpair'
SOURCE = '647d7242068640175bce602cfd79c71703d76c5d'
WORKSPACE = '907b02b6301fe596168331a5d9e4e4cc3df5c224'
PROGRAM = 'e87cb6b5fba005b31795f23503e7ce3a4335f3c408510269e5c79fd1c417fac3'
TIERS = [1024, 4096, 8192, 45056]
IDENTITIES = {
    TAG: (SOURCE, WORKSPACE, PROGRAM),
    HC: ('c35eb1723237827de7f7a0f23a21b97812ff604b',
         '6e427e58674a261908bb4483921aec8de2024784',
         'd8b52d7c338b122debb8b15f04b0478c35154a29c05b82598d5844f0661b8598'),
    HEAD: ('47b285404b25a2fb584c6afe979bfd510cad6d34',
           '3d0d9717e4c86b71476de909cb893de3885b2585',
           'ac2498c02ba0faa316749c7248bbb08cc7cb0dc76268f40d26689c79840539b0'),
}
require = PARENT.require


def aligned_bytes(prefix):
    """TargetSessionStateRanges for the frozen 35B layout, no draft state."""
    qsa = [prefix * 2048, prefix * 256, (prefix // 4) * 256]
    gdn = [32 * 128 * 128 * 4, 8192 * 3 * 2]
    ple = [8192 * 3 * 3 * 2]
    rope = [prefix * 4] * 3
    ranges = qsa * 10 + gdn * 30 + ple + rope
    return sum((size + 4095) // 4096 * 4096 for size in ranges)


def charges(rows):
    # Bytes() reports the sum of max(logical, st_blocks * 512) per file.
    # Retain both exact snapshots, including a block difference at 8K.
    result, last = [], 0
    for row in rows:
        if row['length'] == 1024:
            continue
        event = row['cache'][1]
        charged = event['disk_bytes']
        require(charged - last >= aligned_bytes(event['prefix']) and charged % 512 == 0,
                'prefix disk accounting')
        result.append(charged)
        last = charged
    return result


def decision(before, after):
    """Never substitute a warm median for a first request."""
    for rows in (before, after):
        RUN.OLD['performance'](rows, TIERS, 1)
        RUN.OLD['cache_paths'](rows, quality=False)
    decode = RUN.OLD['comparison'](before, after, TIERS)
    misses, changes = [], {}
    for a, b in zip(before, after, strict=True):
        n = a['length']
        first = (b['ttft'] - a['ttft']) * 1000
        total = (b['latency'] - a['latency']) * 1000
        changes[n] = dict(first_ms=first, total_ms=total, decode_gain=decode[n])
        if n == 1024:
            continue  # No prefix save at the control tier.
        x, y = a['cache'][1], b['cache'][1]
        require(min(x['ms'], y['ms']) > 0, 'prefix duration')
        if x['disk_bytes'] != y['disk_bytes']:
            misses.append((n, 'disk charge'))
        changes[n]['save_reduction'] = 1 - y['ms'] / x['ms']
        if y['ms'] >= x['ms'] or (n == 45056 and y['ms'] > .8 * x['ms']):
            misses.append((n, 'save'))
        if first >= 0:
            misses.append((n, 'first'))
        if total >= 0:
            misses.append((n, 'total'))
    return dict(misses=misses, changes=changes, disk=(charges(before), charges(after)))


def command(tag):
    tiers = TIERS if tag == TAG else TIERS[:2]
    ref = 'validation/performance' if tag == TAG else 'pilot-joint/http'
    home = f"{ROOT}/{tag.removeprefix('pilot-')}/.q4t-work/{tag}/isolated-home"
    return ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3', '-B',
            'tools/evalscope/run_acceptance.py', '--mode', 'performance',
            '--perf-lengths', ','.join(map(str, tiers)), *JOINT['DEADLINE'],
            '--perf-repeats', '1' if tag == TAG else '3', '--binary', RUN.BUILD,
            '--model-dir', '$MODEL', '--qwen4-35b', '--output', f'.q4t-work/{tag}/http', '--fixtures',
            '$ENGINE/.q4t-work/q4-35b-perf-20261229/fixtures/performance', '--reference',
            f'{ROOT}/joint/.q4t-work/{ref}/results.json', '--port']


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


def modes(tag, obs, record):
    require((record['source'], obs['workspace'], obs['binary']) == IDENTITIES[tag]
            and record['server_log_sha256'] == obs['server_log_sha256']
            and re.fullmatch('[a-f0-9]{64}', obs['server_log_sha256'])
            and record['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ], 'source or effective execution mode')


def pilot(tag, parent, info):
    data = RUN.read(tag)
    records = RUN.read(tag + '-lease')
    window = RUN.read(tag + '-window')
    tiers, repeats, limit = (TIERS, 1, 420) if tag == TAG else (TIERS[:2], 3, 520)
    modes(tag, data, info)
    argv = list(parent['server']['argv'])
    argv[5] = lease(tag, records)
    template = PARENT.read('pilot-joint')
    plan = dict(template['plan'], lengths=tiers, repeats=repeats,
                requests=[dict(input_tokens=n, max_tokens=256, total_tokens=n + 256,
                               repeats=repeats) for n in tiers])
    require('--no-mtp' in argv and data['server'] == dict(parent['server'], argv=argv)
            and data['plan'] == plan
            and data['exit'] == dict(template['exit'], completed=len(tiers))
            and all(data[k] == parent[k] for k in ('runner', 'build_cache', 'evalscope', 'capacity'))
            and data['quota']['peak_bytes'] <= parent['quota']['peak_bytes'], 'pilot or peak')
    RUN.OLD['cleanup'](data)
    rows = data['rows']
    require(len({r['response_id'] for r in rows}) == len(rows), 'distinct responses')
    for r in rows:
        t = r['timing']
        require(r['success'] == r['released'] == 1 and r['outcome'] == 'success'
                and r['request_stream'] is True and r['response_id_valid'] is True
                and r['response_id'].startswith('chatcmpl-') and r['model'] == 'qwen4-35b-a3b'
                and t['within_client_boundaries'] is True and 0 < r['ttft'] < r['latency'] < math.inf
                and math.isclose(t['end_monotonic_seconds'] - t['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0,
                'HTTP stream or scheduler')
    JOINT['check_window'](window, records, limit, rows)
    return rows


def prefix_stop(before, after):
    result = decision(before, after)
    require(result['misses'] == [(8192, 'disk charge'), (45056, 'disk charge'),
                                 (45056, 'save')]
            and result['disk'] == ([161087488, 418934784, 1550819328],
                                   [161087488, 418930688, 1550815232])
            and 0 < result['changes'][45056]['save_reduction'] < .20,
            'prefix stop or original disk charges')
    return result


def decode_decision(before, after, tiers):
    gains = JOINT['QUAD']['pairs'](before, after, tiers)
    misses, changes = [], {}
    for n in tiers:
        a, b = ([r for r in seq if r['length'] == n] for seq in (before, after))
        first = [1000 * (y['ttft'] - x['ttft']) for x, y in zip(a, b, strict=True)]
        total = [1000 * (y['latency'] - x['latency']) for x, y in zip(a, b, strict=True)]
        reduction = 1 - median(r['latency'] for r in b) / median(r['latency'] for r in a)
        changes[n] = dict(decode_gain=gains[n], first_ms=first, total_ms=total,
                          median_reduction=reduction)
        if gains[n] < .02:
            misses.append((n, 'decode'))
        if total[0] >= 0:
            misses.append((n, 'first total'))
        if reduction <= 0:
            misses.append((n, 'median total'))
    return dict(misses=misses, changes=changes)


def check_scope(folder):
    expected = {'capabilities.json'}
    for tag in IDENTITIES:
        expected.update(tag + suffix for suffix in ('.json', '-lease.json', '-window.json'))
    # Replaying in a prepared evidence folder may precede receipt creation.
    files = {p.name for p in folder.glob('*.json')} - {'change-validation.json'}
    require(files == expected, 'unexpected or missing pilot evidence')


def verify():
    check_scope(HERE)
    JOINT['pilot']()
    first = PARENT.http('performance', 'joint')[:12:3]
    parents = {TAG: PARENT.read('performance'), HC: PARENT.read('pilot-joint'),
               HEAD: PARENT.read('pilot-joint')}
    info = RUN.read('capabilities')
    require(set(info) == set(IDENTITIES)
            and len({r['server_log_sha256'] for r in info.values()}) == len(info),
            'distinct server logs')
    end = 0
    for tag, parent in parents.items():
        after = pilot(tag, parent, info[tag])
        require(end <= RUN.read(tag + '-window')[0]['monotonic'], 'lease order')
        end = RUN.read(tag + '-lease')['finished']['monotonic']
        if tag == TAG:
            print(tag, 'NO_GO', prefix_stop(first, after))
        else:
            result = decode_decision(parent['rows'], after, TIERS[:2])
            decode_stop(tag, result)
            print(tag, 'NO_GO', result)


def decode_stop(tag, result):
    expected = {
        HC: [(1024, 'decode'), (4096, 'decode')],
        HEAD: [(1024, 'decode'), (1024, 'first total'), (1024, 'median total'),
               (4096, 'decode'), (4096, 'median total')],
    }
    c = result['changes']
    require(result['misses'] == expected[tag], 'recorded decode stop')
    if tag == HC:
        require(all(0 < v['decode_gain'] < .02 and max(v['total_ms']) < 0
                    for v in c.values()), 'HC outcome')
    else:
        require(c[1024]['decode_gain'] < 0 < c[4096]['decode_gain'] < .02
                and min(c[1024]['total_ms']) > 0 and c[4096]['total_ms'][2] > 0,
                'head outcome')


if __name__ == '__main__':
    verify()
