"""Replay the 35B paired input panels with no speculative decoding."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'qwen4-35b-prefix-area-20261231'
CONTROL = HERE.parent / 'qwen4-35b-kv-stride-20261231'
AREA = runpy.run_path(str(ORIGINAL / 'verify.py'))
ROUND, BASE, RUN, TILES = (AREA[k] for k in ('ROUND', 'BASE', 'RUN', 'TILES'))
require = AREA['require']
GDN = TILES['GDN']
FLAG = AREA['FLAG']
MARKERS = [
    '[study] prefix_panel=1 k=256 sample=16 tile=32x32 stages=1',
    '[study] prefix_panel=1 k=2048 sample=16 tile=128x64 stages=2',
    '[study] prefix_panel=1 k=4096 sample=16 tile=128x64 stages=2',
]
RANDOM = ('short', 'tail', 'tile', 'narrow', 'up_tail', 'out_tail')
PARENT = 'fc9f1e7e9d9131afd4d3f55afbb8363cde385de8'
SOURCE = '6f52ed02edf40f2dc0a63511fc59f62234ddc0f3'
WORKSPACE = '8617bd263f39c8451d4aff704f2189f175333484'
BINARY = '66fd8c37e3b329f61bd2de7ec47008906e387aed8b2bf0658d7794112cb00c36'
PROBE = '8c1d22e16b62fa790ccd962c891db5add6dd595e38629cb836a41ccf190d34fd'
MANIFEST = '6ab7b3cc2c893e46bf0258c87618aca2b747b1d84ca2571cda76f716852617ec'
CHANGES = {
    'include/q4t/model/linear.h':
        '8332d20bb2370db8707cc05fe2d7b694ef240d55047fc30cfbb225439f266ee8',
    'src/model/ordered_projection.cu':
        'acbbaf184172c5093a30ee0ed671d8058ed3b958af5f3772d234b63af8b17be4',
    'src/model/projection_area.cuh':
        '3e0cbc648f791cd917b9a3757aecea792b92820d773ecb10eac5bc89868cde60',
}
COSTS = {
    (2048, 'all'): [2080374784, 1824522240],
    (2048, 'random'): [1577058304, 1333788672],
    (256, 'all'): [58720256, 58720256],
    (256, 'random'): [25165824, 25165824],
    (4096, 'all'): [536870912, 704643072],
    (4096, 'random'): [201326592, 201326592],
}


def read(tag):
    return json.loads((HERE / f'{tag}.json').read_bytes())


def expect_command(tag, port):
    original = tag.replace('-panel', '-regarea')
    return [s.replace('regarea', 'panel') for s in AREA['expect_command'](original, port)]


def lease(tag, previous, pids, rows=(), child=None):
    record = read(tag + '-lease')
    start, stop = read(tag + '-window')
    raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    lo, hi = start['monotonic'], stop['monotonic']
    finished, port = record['finished'], record['command'][-1]
    seconds = {'pilot': 520, 'probe': 150}[tag.split('-')[0]]
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == finished['pid'] > 0
            and previous < lo < hi <= finished['monotonic'] <= lo + seconds
            and type(record['child_returncode']) is int and record['child_returncode'] == 0
            and stop['status'] == record['status'] == 'COMPLETED'
            and record['retained_samples_sha256'] == sha256(raw).hexdigest()
            and record['compute_backend'] == 'nvml' and record['external_lease'] is False
            and record['lock_path'] == 'gpu-exclusive.lock'
            and record['retained_samples'] == len(samples) > 0
            and record['performance_acceptance'] is False and record['poll_interval_seconds'] == 1
            and port.isdecimal() and 0 < int(port) < 65536
            and record['command'] == expect_command(tag, port), 'lease, sequence or outcome')
    GDN['monitor_session'](record, samples)
    GDN['ordered_pids'](samples, lo, hi, pids)
    if rows:
        GDN['check_coverage'](samples, [(pids[0], rows)])
        BASE['JOINT']['check_window']([start, stop], record, seconds, rows)
    if child is not None:
        first = min(s['monotonic'] for s in samples if s['pids'])
        require(child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] <= first and pids == [child['child_pid']],
                'probe process')
    return finished['monotonic'], port


def mode(data, log):
    require(log['source'] == SOURCE and log['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == BINARY
            and data['server_log_sha256'] == log['server_log_sha256']
            and log['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and log['study'] == MARKERS and '--no-mtp' in data['server']['argv']
            and data['server']['effective_q4t_environment'] == {FLAG: '1'}
            and sorted(log['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'source, mode or instrumentation')


def http(data, base, port):
    args = list(base['server']['argv'])
    args[5] = port
    require(data['server'] == dict(base['server'], argv=args, effective_q4t_environment={FLAG: '1'})
            and data['exit']['http_output_checks_passed'] is True
            and data['exit']['performance_acceptance'] is False, 'HTTP contract')
    TILES['check_plan'](data, base, False)
    for run in (base, data):
        rows = run['rows']
        RUN.OLD['cleanup'](run)
        RUN.OLD['performance'](rows, [1024, 4096], 3)
        RUN.OLD['cache_paths'](rows, quality=False)
        BASE['STAGING']['HC']['single_stream'](rows)
        TILES['check_streams'](rows)
    require(BASE['ARENA']['peak'](base, data) == 0
            and data['reservation'][-1]['plan_sha256'] == base['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA peak or cleanup')
    for row, ref in zip(data['rows'], base['rows'], strict=True):
        require(all(row[k] == ref[k] for k in ('length', 'actual_input', 'actual_output',
                                               'finish', 'prompt_sha256', 'output_sha256')),
                'input, emitted text and termination')
    misses = AREA['decide'](base['rows'], data['rows'])
    require(misses == [(1024, 'TTFT'), (4096, 'TTFT')], 'pilot outcome')
    print('NO_GO', misses)


def check_resources(kernels):
    depths = {'256', '2048', '4096'}
    require(kernels.keys() == depths | {k + '-trace' for k in depths}, 'specializations')
    for name, stats in kernels.items():
        short = name.startswith('256')
        traced = name.endswith('-trace') and not short
        expected = dict(REG=99 if short else 128 if traced else 122, LOCAL=0,
                        STACK=120 if traced else 0, SHARED=36100 if short else 40968,
                        HMMA=32 if short else 16, STL=49 if traced else 0, LDL=29 if traced else 0)
        require(stats == expected and all(type(x) is int for x in stats.values()), 'static resources')


def reads(case):
    """Return bytes fetched by the prior and paired schedules, including padding."""
    AREA['schedule'](case)
    k = case['k']
    tiles = case['tiles']
    if k == 256:
        size = len(tiles) * 64 * k * 2
        return size, size
    width = case['n'] // 64
    old = new = 0
    for i in range(0, len(tiles), 2 * width):
        for col in range(width):
            # Each half may fill up to four batches. The shorter half
            # participates in every load even when its own queue is empty.
            batches = [(tiles[j][1] + 255) // 256
                       for j in (i + col, i + col + width) if j < len(tiles)]
            old += 128 * (len(batches) + sum(batches))
            new += 192 * (1 + max(batches))
    return old * k * 2, new * k * 2


def costs(cases):
    by_k = {}
    for case in cases:
        old, new = reads(case)
        name = case['label']
        for group in ('all', 'random'):
            if group == 'random' and name not in RANDOM:
                continue
            sums = by_k.setdefault((case['k'], group), [0, 0])
            sums[0] += old
            sums[1] += new
    return by_k


def verify():
    path = HERE / 'SHA256SUMS'
    require(sha256(path.read_bytes()).hexdigest() == MANIFEST, 'manifest')
    pins = {n: h for h, n in (line.split('  ') for line in path.read_text().splitlines())}
    meta = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == pins.keys(), 'records')
    for name, digest in pins.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    for name in ('pilot-kvstride.json', 'pilot-kvstride-modes.json'):
        require(sha256((CONTROL / name).read_bytes()).hexdigest() == AREA['PINS'][name], name)
    for name in ('probe-regarea.json', 'probe.cu.in'):
        require(sha256((ORIGINAL / name).read_bytes()).hexdigest() == AREA['PINS'][name], name)
    require(pins['probe.cu.in'] == AREA['PINS']['probe.cu.in'], 'unmodified differential probe')
    base = json.loads((CONTROL / 'pilot-kvstride.json').read_bytes())
    ref = json.loads((CONTROL / 'pilot-kvstride-modes.json').read_bytes())
    data, log = read('pilot-panel'), read('pilot-panel-modes')
    mode(data, log)
    require(ref['source'] == 'c28b7c890cb05165d68af79f376fa8be10b3450f'
            and base['binary'] == '4feab92d9e0a14b13e51b9d74e1708c77fe04cf53dd8c9df2540d4dd2713d960'
            and ref['workspace'] == base['workspace'] and ref['lines'] == log['lines']
            and ref['server_log_sha256'] == base['server_log_sha256']
            and not base['server']['effective_q4t_environment'], 'ordinary control')
    end, port = lease('pilot-panel', 0, [log['pid']], data['rows'])
    http(data, base, port)
    require(len({x['response_id'] for r in (base, data) for x in r['rows']}) == 12, 'HTTP identity')
    probe = read('probe-panel')
    child = probe['child']
    lease('probe-panel', end, [child['child_pid']], child=child)
    require(probe['workspace'] == WORKSPACE and probe['program'] == PROBE
            and probe['study'] == [MARKERS[1], MARKERS[0], MARKERS[2]]
            and probe['cases'] == AREA['read']('probe-regarea')['cases'], 'original probe results')
    AREA['check_cases'](probe['cases'])
    for k in (256, 2048, 4096):
        for sign in (-1, 1):
            AREA['within_interval'](k, sign)
    observed = costs(probe['cases'])
    require(observed == COSTS, 'logical operand bytes')
    print('Logical operand bytes by K and fixture type', observed)
    static = read('static')
    require(static['binary'] == BINARY, 'disassembly source')
    check_resources(static['kernels'])


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    require(git('rev-parse', SOURCE + '^').decode().strip() == PARENT, 'parent')
    changes = set(git('diff', '--name-only', PARENT, SOURCE).decode().splitlines())
    require(changes == CHANGES.keys() | {'docs/STATUS.md', 'docs/log/2026-12-31.md'}, 'scope')
    for name, digest in CHANGES.items():
        require(sha256(git('show', SOURCE + ':' + name)).hexdigest() == digest, name)


def check_programs(root):
    folder = root / 'panel-program'
    for name, digest in [('q4t', BINARY), ('probe', PROBE)]:
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    require(AREA['project_resources'](folder / 'q4t') == read('static')['kernels'],
            'linked kernel resources')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path, help='retained program directory, requires cuobjdump')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
