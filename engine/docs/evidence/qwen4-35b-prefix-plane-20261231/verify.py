"""Replay the ordinary projection correction study with shared FP32 operands."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
QUEUE = runpy.run_path(str(HERE.parent / 'qwen4-35b-prefix-queue-20261231/verify.py'))
CHECK = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-store-20261231/verify.py'))['CHECK']
CONTROL, ROUND, RUN, BASE, TILES = (QUEUE[k] for k in ('CONTROL', 'ROUND', 'RUN', 'BASE', 'TILES'))
require = RUN.require
PARENT = '228ac3453a1622aab86766c22ffee2a00773cda9'
SRC = '4f593df164d4c9684812e2d33b9a0840f0ab8274'
WORK = 'ca4795529e1ea03ccf462cb54858ed5ded3cb543'
PROGRAM = '73ca15e88396f4c3d35eea05d72403418f548f9b24ca1416ca9b35037493bfa0'
OPERATOR = 'ed35cee2910e3e06697664fe0d2dff089576d746403fe57e5f633ee7c959d776'
PILOT, PROBE = 'pilot-peakplane', 'probe-peakplane'
MARKER = '[study] prefix_peak=1 k=2048 sample=16 tile=64 group=4 expand=32'
MISSES = [(1024, 'TTFT'), (1024, 'first'), (1024, 'total'),
          (4096, 'TTFT'), (4096, 'first'), (4096, 'total'),
          (1024, 'decode'), (4096, 'decode')]
PINS = {
    'pilot-peakplane-lease.json': '2b093ece17f614bb4f97ea3eb62effd516a0f6cb50c1b941282ce9f2aab7d18f',
    'pilot-peakplane-modes.json': '46f03f7b9d249c151ec4828690b9729296c677a727e21db7a9617918d2758572',
    'pilot-peakplane-queries.jsonl': '620ebc7e54cdb0a9ebb09d27334a8eb9f363c0ea5a9bcd04fbd2688eed45cff0',
    'pilot-peakplane-window.json': '9a067b5cf8939e188067331ab8bf7e3d10e72892c6bb1ffb3b15781216531c35',
    'pilot-peakplane.json': '63564c3ba4d1732ba4a4235f7d4a8737ba25394027e09e7ad569e8ccb509db11',
    'probe-peakplane-lease.json': '851e65173e382e25ae025708d3711049e35f56619c684a5460d22e615770f22c',
    'probe-peakplane-queries.jsonl': 'd44c64a7f31f0c586c6706b2bafb0091306cf1b535365cf3d95554a3f038abb6',
    'probe-peakplane-window.json': 'adc3bcacf10bb9f6e19b9c706fbf4cb78726989bd9ade1dd1451175d9f215c71',
    'probe-peakplane.json': '78de3016335ca1a71ba3dbc74dedeb54f9e1ecc8e8478bf4f7e0defc4d5f2ed6',
}


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    path = QUEUE['SOURCE']
    old = QUEUE['VERSIONS'][QUEUE['AFTER']][0]
    require(git('rev-parse', SRC + '^').decode().strip() == PARENT, 'study parent')
    require(git('diff', '--name-only', old, SRC, '--', 'src', 'include', 'CMakeLists.txt',
                'tools/verify', 'cmake').decode().splitlines() == [path], 'study scope')
    source = git('show', SRC + ':' + path)
    require(sha256(source).hexdigest() ==
            'cc3e2d49e71eb120cacb472cb7d68018a26c98751f10f7a279b2dc91184ac145', path)
    print('shared expansion source matches')


def layout(rows, pitch=9, threads=256):
    """Each strip has 128 input/weight rows and four 16-byte packs per row."""
    require(type(rows) is int and 1 <= rows <= 64 and pitch == 9, 'strip bounds')
    writes = {}
    for tid in range(threads):
        r, pack = divmod(tid, 4)
        for side in range(2):
            src = 0 if side == 0 and r >= rows else r
            for h in range(2):
                index = (64 * side + r) * pitch + pack * 2 + h
                require(index < 128 * pitch and index not in writes, 'strip alias')
                writes[index] = (side, src, 8 * pack + h * 4)
    for r in range(128):
        side, slot = divmod(r, 64)
        source = 0 if side == 0 and slot >= rows else slot
        for i in range(8):
            require(writes.get(r * pitch + i) == (side, source, 4 * i), 'unwritten quad')
    order = [8 * p + 4 * q + i for p in range(0, 256, 4)
             for q in range(8) for i in range(4)]
    require(order == list(range(2048)) and
            2 * 256 * 16 + 128 * pitch * 16 <= 2 * 128 * 9 * 16, 'storage or channel order')
    return len(writes)


def conversions(cases):
    """Logical expanded elements for the old per-group and new per-pass loads."""
    groups = scans = 0
    for case in cases:
        count, _, passes = QUEUE['schedule'](case)
        groups += count
        scans += passes
    return groups * 5 * 2048, scans * 128 * 2048


def traffic(cases):
    """Shared operand accesses before any hardware broadcast or reuse."""
    grouped, full = conversions(cases)
    # Original writes packed staging, then reads five BF16 vectors per group.
    # Expansion writes and reads staging and writes each FP32 operand once.
    # All four correction slots read FP32 weights even in incomplete groups.
    passes = full // (128 * 2048)
    return (2 * full + 2 * grouped, 8 * full + 4 * grouped,
            passes * 2 * 32, passes * 2 * 64)


def lease(tag, servers, previous):
    old = QUEUE['PROBE' if tag == PROBE else 'AFTER']
    rec, port = CHECK.exclusive(tag, 150 if tag == PROBE else 520, servers, previous)
    args = [x.replace('peakfixed', 'peakplane') for x in QUEUE['expected'](old, port)]
    require(rec['command'] == args, 'study command')
    if tag == PROBE:
        start, stop = read(tag + '-window')
        child = read(tag)['child']
        pid = child['child_pid']
        samples = (HERE / (tag + '-queries.jsonl')).read_bytes().splitlines()
        require(child['event'] == 'child_started' and child['pid'] == start['pid']
                and start['monotonic'] < child['monotonic'] < stop['monotonic']
                and type(pid) is int and pid > 0
                and all(json.loads(x)['pids'] in ([], [pid]) for x in samples), 'operator process')
    return rec['finished']['monotonic'], port


def performance(parent, data, meta):
    rows = data['rows']
    end, port = lease(PILOT, [(meta['pid'], rows)], 0)
    args = parent['server']['argv'].copy()
    args[5] = port
    require(meta['source'] == SRC and meta['workspace'] == data['workspace'] == WORK
            and data['binary'] == PROGRAM and data['server_log_sha256'] == meta['server_log_sha256']
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and meta['study'] == [MARKER] and '--no-mtp' in args
            and data['server'] == dict(parent['server'], argv=args,
                                       effective_q4t_environment={QUEUE['FLAG']: '1'}),
            'ordinary mode or source')
    TILES['check_plan'](data, parent, False)
    RUN.OLD['cleanup'](data)
    RUN.OLD['performance'](rows, [1024, 4096], 3)
    RUN.OLD['cache_paths'](rows, quality=False)
    BASE['STAGING']['HC']['single_stream'](rows)
    TILES['check_streams'](rows)
    require(BASE['ARENA']['peak'](parent, data) <= 0
            and data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256'],
            'allocation peak or plan')
    QUEUE['check_outputs'](QUEUE['AFTER'], rows, parent['rows'])
    require(len({r['response_id'] for r in parent['rows'] + rows}) == 12, 'duplicate requests')
    missed = ROUND['decisions'](parent['rows'], rows)
    for tier in (1024, 4096):
        a, b = (ROUND['metrics'](seq, tier) for seq in (parent['rows'], rows))
        if b['decode'] < a['decode']:
            missed.append((tier, 'decode'))
    require(missed == MISSES, 'HTTP verdict')
    print('HTTP misses', missed)
    return end


def verify():
    meta = {'README.md', 'SHA256SUMS', 'change-validation.json', 'verify.py', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == set(PINS), 'unexpected scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    for name in ('pilot-burst.json', 'pilot-burst-modes.json'):
        require(sha256((CONTROL / name).read_bytes()).hexdigest() ==
                QUEUE['PRIOR']['PINS'][name], name)
    for name in ('probe.cu.in', 'probe-peakfixed.json'):
        require(sha256((QUEUE['HERE'] / name).read_bytes()).hexdigest() == QUEUE['PINS'][name], name)
    CHECK.HERE = HERE
    parent = json.loads((CONTROL / 'pilot-burst.json').read_bytes())
    modes = read(PILOT + '-modes')
    control = json.loads((CONTROL / 'pilot-burst-modes.json').read_bytes())
    require(modes['lines'] == control['lines'] == [
        '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
        '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
    ] and control['workspace'] == parent['workspace'] and
            not parent['server']['effective_q4t_environment'], 'strict baseline')
    end = performance(parent, read(PILOT), modes)
    probe = read(PROBE)
    lease(PROBE, [], end)
    cases = probe['cases']
    require(probe['program'] == OPERATOR and probe['workspace'] == WORK
            and probe['study'] == [MARKER] and cases == QUEUE['read'](QUEUE['PROBE'])['cases'],
            'operator program, marker or tile counts')
    QUEUE['operators'](probe)
    for rows in range(1, 65):
        layout(rows)
    print('logical conversions', conversions(cases))
    require(traffic(cases) == (8467890176, 19150372864, 135168, 270336), 'shared access model')
    print('logical shared bytes and CTA barriers', traffic(cases))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        for file, digest in [('q4t', PROGRAM), ('probe', OPERATOR)]:
            path = args.programs / 'peakplane-program' / file
            require(sha256(path.read_bytes()).hexdigest() == digest, file)
        print('matching HTTP and operator programs')
