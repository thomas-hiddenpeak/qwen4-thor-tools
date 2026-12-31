"""Verify ordered HC, ordinary HTTP pilots and the five-tier decision."""

import argparse
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
PREV = runpy.run_path(str(HERE.parent / 'qwen4-35b-known-rows-20270101/verify.py'))
COMPACT = PREV['COMPACT']
PRIOR, require = COMPACT['PRIOR'], COMPACT['require']
PARENT = '062ec36826639fca51f4b17b73f3f9e3f92118cb'
SOURCE = '88c9f371c6cc8e4fa70dad7efcb43781dccf7f52'
WORKSPACE = 'd4db3243f77bdc1065227a63ae8a21740dbf1ddb'
BINARY = '706ed5e76638bdacfad4a1831ad215014c79760de8abe4b571e6eeda871f7f2b'
RUNNER = COMPACT['RUNNER']
JOINT = '28e83ad86a43d8f6b57569ebde471b268af0a215'
PAIRED = 'def2bfb2a59d9ed0bb8181e391a968db68d4e1f1'
PROGRAM = '090b024cf6ca9971bd9076d409b2511c21fac75766d8369e687fc00aa748ab3e'
LAYOUT = '4d9b59c8f99a0c11b3e46bf7ac6dd328cf5e719f'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def schedule(blocks=65, rounds=32, stride=65, lead=1):
    """Check logical addresses and barriers, without simulating GPU execution."""
    outputs = []
    for block in range(blocks):
        first = block * 4 if block != 64 else 0
        outputs.extend((block == 64, first + i) for i in range(4))
    require(outputs == [(False, i) for i in range(256)] + [(True, i) for i in range(4)],
            'projection destinations')
    ring = [{}, {}]

    def expand(r):
        slot = ring[r % 2]
        require(not slot, 'unretired slot')
        for plane in range(5):
            for lane in range(32):
                start = (32 * r + lane) * 8
                for half in range(2):
                    offset = plane * stride + half * 32 + lane
                    require(offset not in slot and offset < 5 * 65, 'plane address')
                    slot[offset] = (plane, start + 4 * half)

    expand(0)
    channels = []
    for r in range(rounds):
        slot = ring[r % 2]
        if r + 1 < rounds:
            expand(r + lead)
        for i in range(64):
            col = i // 2 + i % 2 * 32
            start = len(channels)
            for plane in range(5):
                require(slot.get(plane * stride + col) == (plane, start), 'dot order')
            channels.extend(range(start, start + 4))
        slot.clear()
    require(channels == list(range(8192)) and not any(ring), 'HC channel coverage')
    return len(outputs), len(channels)


NUMERIC, MATRIX = 'numeric-hcjoint', 'hcjoint-validation'
READ, BASE, RUN, TILES, GDN, TIERS, pinned = (
    PRIOR[k] for k in ('READ', 'BASE', 'RUN', 'TILES', 'GDN', 'TIERS', 'pinned'))


def expected_command(tag, port):
    variant = 'hcfeed' if tag == 'pilot-hcfeed' else 'hcjoint'
    old = PRIOR['expected_command'](tag.replace(variant, 'viewall'), port)
    return [s.replace('viewall', variant).replace(PRIOR['CAPS']['viewall'][2], PROGRAM)
            for s in old]


def lease(tag, after, seconds, servers=()):
    log = read(tag + '-lease')
    window = read(tag + '-window')
    start, stop = window
    lo, hi = start['monotonic'], stop['monotonic']
    finish = log['finished']
    port = log['command'][-1]
    raw = pinned(HERE / (tag + '-queries.jsonl'), log['retained_samples_sha256'])
    samples = [json.loads(line) for line in raw.splitlines()]
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == finish['pid'] > 0
            and after < lo < hi <= finish['monotonic'] <= lo + seconds
            and log['status'] == stop['status'] == 'COMPLETED'
            and type(log['child_returncode']) is int and log['child_returncode'] == 0
            and log['compute_backend'] == 'nvml' and log['lock_path'] == 'gpu-exclusive.lock'
            and log['external_lease'] is False and log['performance_acceptance'] is False
            and log['poll_interval_seconds'] == 1 and log['retained_samples'] == len(samples) > 0
            and port.isdecimal() and 0 < int(port) < 65536
            and log['command'] == expected_command(tag, port), 'lease or command')
    GDN['monitor_session'](log, samples)
    rows = [row for _, group in servers for row in group]
    BASE['JOINT']['check_window'](window, log, seconds, rows)
    if servers:
        BASE['STAGING']['HC']['single_stream'](rows)
        GDN['ordered_pids'](samples, lo, hi, [pid for pid, _ in servers])
        GDN['check_coverage'](samples, servers)
    else:
        require(tag == NUMERIC, 'missing HTTP records')
        READ['PARENT']['processes'](window, samples, read(tag)['processes'])
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def ordinary(lines, argv):
    require(lines == PRIOR['OLD']['MODES'] and argv.count('--no-mtp') == 1
            and not any(a == '--mtp' or a.startswith('--mtp-') for a in argv),
            'speculation or missing effective mode')


def model(data, meta, variant, count):
    ordinary(meta['lines'], data['server']['argv'])
    require(variant in ('hcfeed', 'hcjoint'), 'candidate name')
    source, workspace, program, layout = (
        (SOURCE, WORKSPACE, BINARY, 'viewbase') if variant == 'hcfeed'
        else (JOINT, PAIRED, PROGRAM, 'viewall'))
    require(meta['source'] == source and meta['workspace'] == data['workspace'] == workspace
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['binary'] == program and data['runner'] == RUNNER
            and data['build_cache'] == PRIOR['BUILD'] and data['evalscope'] == '1.12.0'
            and not meta['study']
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and meta['storage'] == PRIOR['read']('pilot-viewbase-modes')['storage']
            and meta['views'] == [PRIOR['marker'](layout)] * count, 'model and serving mode')
    COMPACT['capacity'](data)


def replay(folder, finish, seen, before):
    tag = 'pilot-' + folder
    after, meta = read(tag), read(tag + '-modes')
    model(after, meta, folder, 6)
    require(all(before[k] == after[k] for k in
                ('build_cache', 'evalscope', 'plan', 'exit', 'reservation', 'capacity'))
            and BASE['ARENA']['peak'](before, after) <= 0, 'schedule or capacity')
    args = before['server']['argv'][:]
    port = args[5] = after['server']['argv'][5]
    require(after['server'] == dict(before['server'], argv=args)
            and port.isdecimal() and 0 < int(port) < 65536, 'ordinary server')
    rows = after['rows']
    TILES['check_streams'](rows)
    READ['STORE']['record_ids'](rows, seen, 6)
    RUN.OLD['performance'](rows, [1024, 4096], 3)
    RUN.OLD['cache_paths'](rows, quality=False)
    for x, y in zip(before['rows'], rows, strict=True):
        require(all(x[k] == y[k] for k in ('length', 'actual_input', 'actual_output',
                                           'finish', 'prompt_sha256', 'output_sha256')),
                'content or prompt mismatch')

    finish, endpoint = lease(tag, finish, 520, [(meta['pid'], rows)])
    require(port == endpoint, 'pilot endpoint')
    gains, failed = COMPACT['decision'](before['rows'], rows)
    print(tag, gains, failed)
    return finish, failed


def pilots(seen):
    before, server, old_port = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    finish, port = PRIOR['lease']('pilot-viewbase', 0, 520, [server])
    require(port == old_port, 'control endpoint')
    COMPACT['capacity'](before)
    finish, failed = replay('hcfeed', finish, seen, before)
    require(failed == [(1024, 'decode'), (4096, 'decode')], 'single row stop')
    finish, failed = replay('hcjoint', finish, seen, before)
    require(len(seen) == 18, 'response count')
    return finish, failed


def http(tag, seen):
    data, meta = read(tag), read(tag + '-modes')
    quality = tag in ('small', 'long')
    count = {'small': 9, 'long': 2}.get(tag, 15)
    model(data, meta, 'hcjoint', 0 if quality else count)
    base = READ['read'](tag if quality else 'performance')
    port = data['server']['argv'][5]
    args = base['server']['argv'][:]
    args[0] = PRIOR['EXE']
    args[5], args[9] = port, '4096'
    require(data['server'] == dict(base['server'], argv=args)
            and not data['server']['effective_q4t_environment']
            and port.isdecimal() and 0 < int(port) < 65536, 'ordinary server argv')
    require(data['plan'] == base['plan'] and data['exit'] == base['exit'],
            'schedule or completion')
    rows = data['rows']
    TILES['check_streams'](rows)
    READ['STORE']['record_ids'](rows, seen, count)
    RUN.OLD['cache_paths'](rows, quality=quality)
    if quality:
        tasks = READ['PARENT']['retrievals'](lambda name: (HERE.parent / name).read_bytes())
        tasks = tasks[:9] if tag == 'small' else tasks[9:]
        require(RUN.OLD['quality'](rows, tasks) == RUN.OLD['quality'](base['rows'], tasks)
                and [r['id'] for r in rows] == [r['id'] for r in base['rows']], 'retrievals')
    else:
        RUN.OLD['performance'](rows, TIERS, 3)
    control = base if quality else PRIOR['read']('control')
    for old, new in zip(control['rows'], rows, strict=True):
        require(old['prompt_sha256'] == new['prompt_sha256'] and
                old['output_sha256'] == new['output_sha256'],
                'reference prompt or text')
    require(not (meta['waves'] or meta['layer_save'] or meta['preallocated']), 'prefix mode')
    PRIOR['check_early_write'](meta['early'], rows, tag)
    return data, (meta['pid'], rows), port


def numeric(after):
    finish, _ = lease(NUMERIC, after, 900)
    a, b = read(NUMERIC), PRIOR['read']('numeric-viewall')
    for k in ('mix_source', 'scan_source', 'capture_source', 'reference_script', 'hc', 'gdn',
              'captures', 'comparison', 'storage', 'score', 'score_source'):
        require(a[k] == b[k], k)
    require(a['capture'][:-1] == b['capture'][:-1] and a['views'] == [PRIOR['marker']('viewall')]
            and a['capture'][-1] == 'views=pass layers=30 words=754974720 raw=68565 '
            'projected=370560 capacity=30 logit_rows=42 vocab=248320 q_raw=0 z_raw=0',
            'real BF16 and logits')
    require(len(a['captures']) == 45 and a['gdn']['cases'] == 36
            and a['gdn']['mismatches'] == a['gdn']['nonfinite'] == 0, 'captures or scan')
    cpu = a['comparison']
    require(cpu['native_first'] == cpu['first'] == 11751
            and cpu['native_second'] == cpu['second'] == 13
            and all(0 <= cpu[k] <= .15 for k in ('logits_l2', 'decode_l2')), 'CPU comparison')
    READ['PARENT']['check_scores'](a['score'])
    pinned(PRIOR['HERE'] / 'score.cu.in', a['score_source'])
    pinned(PRIOR['HERE'] / 'contracts.txt',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    require(a['capture'][0] == 'ordered_projection=pass cases=24'
            and a['hc'] == 'hc_comparison=pass lanes=54876160', 'ordered HC outputs')
    print('45 captures, two greedy steps, 42 full logit comparisons, 61 contracts')
    return finish


def validation(after, seen):
    records, servers, ports = {}, [], []
    for tag in ('small', 'long', 'performance'):
        data, server, port = http(tag, seen)
        records[tag] = data
        servers.append(server)
        ports.append(port)
    finish, first = lease(MATRIX, after, 3600, servers)
    require(first == ports[0] and len(set(ports)) == len({pid for pid, _ in servers}) == 3,
            'validation endpoints')
    a, _, _ = PRIOR['http']('control', 'viewbase', seen)
    COMPACT['capacity'](a)
    require(a['results_sha256'] ==
            '3f5a4db4e86e53835e6e52e4291c9ee4e98ee65f52853e675b3c8c0ccf4c33ac',
            'control results')
    b = records['performance']
    require(all(a[k] == b[k] for k in ('plan', 'capacity', 'reservation', 'exit'))
            and BASE['ARENA']['peak'](a, b) <= 0, 'paired resources')
    before, current = a['rows'], b['rows']
    gains, failed = PRIOR['decide'](before, current, TIERS)
    # Reuse the exact 200K restore path checks. The separate 10% read
    # improvement target in that storage study is specific to its I/O change.
    reads = READ['check_hits'](before[-3:], current[-3:])
    print('11 retrievals, two ordinary 15-request matrices. 200K restores (ms)', reads['ms'])
    print('decode gains', gains, 'misses', failed)
    return finish, failed


def sources(engine):
    def rev(ref):
        return subprocess.check_output(['git', '-C', engine, 'rev-parse', '--verify', ref],
                                       text=True).strip()
    require(rev(SOURCE + '^') == PARENT, 'research parent')
    for name, expected in [('src', '1700c1c47d60ee707002cad6e09bc442f83f4157'),
                           ('include', '7bbf7f29e84c185cdf3ad49da13a01567a675888')]:
        require(rev(SOURCE + ':' + name) == expected, 'research sources')
    for item in ('src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify'):
        require(rev(PARENT + ':' + item) == rev(PRIOR['CAPS']['viewbase'][0] + ':' + item),
                'control source ' + item)
    paths = subprocess.check_output(['git', '-C', engine, 'diff', '--name-only', PARENT,
                                     SOURCE, '--', 'src', 'include', 'CMakeLists.txt',
                                     'cmake', 'tools/verify'], text=True).splitlines()
    require(paths == ['src/model/ordered_projection.cu'], 'runtime source changes')
    require(rev(JOINT + '^') == SOURCE and rev(JOINT + ':src') ==
            'd0e4c9515bd3e8096fa3740da51624b06e80a336' and rev(JOINT + ':include') ==
            '094f800bfc771a6d6f919288c9aae71798a380c3', 'combined source')
    layout = ['include/q4t/model/decoder_layer.h',
              'include/q4t/model/linear_attention.h',
              'include/q4t/model/model.h',
              'src/model/decoder_layer.cu',
              'src/model/gdn_storage.cuh',
              'src/model/gdn_storage_impl.cuh',
              'src/model/linear_attention.cu',
              'src/model/model.cu']
    changed = subprocess.check_output(['git', '-C', engine, 'diff', '--name-only', SOURCE,
                                       JOINT, '--', 'src', 'include', 'CMakeLists.txt',
                                       'cmake', 'tools/verify'], text=True).splitlines()
    require(changed == layout and all(rev(JOINT + ':' + item) == rev(LAYOUT + ':' + item)
                                      for item in layout), 'changed GDN view sources')


def programs(root):
    PRIOR['pinned'](root / 'hcjoint-program/q4t', PROGRAM)
    PRIOR['pinned'](root / 'hcfeed-program/q4t', BINARY)
    PRIOR['pinned'](root / 'viewbase-program/q4t', PRIOR['CAPS']['viewbase'][2])
    pinned(root / 'full-hcjoint.py',
           '2bc78228da77ffbdb7357a681cd03ac3b3f6dd5e84f0c4330149e6e29c21a202')
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('q4t_text_contracts', 'contracts'),
                      ('compare.cu', 'scan_source'), ('compare', 'scan_program'),
                      ('score', 'score_program')]:
        pinned(root / 'hcjoint-program' / name, numeric_run[key])
    pinned(root / 'verify-hcjoint.py', numeric_run['driver'])
    pinned(root / 'hcjoint-required.out',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    print('Retained artifacts verified')


def previous():
    # Reference records are from another lease. Recheck their pins and
    # keep its server coverage separate from the three new processes.
    path = PRIOR['HERE']
    names = PREV['manifest'](path, PRIOR['MANIFEST'])
    for name, digest in names.items():
        if (name.startswith(('pilot-viewbase', 'control', 'viewall-validation', 'probe-viewall'))
                or name in {'numeric-viewall.json', 'admission.json', 'score.cu.in',
                            'contracts.txt', 'small.json', 'long.json', 'performance.json',
                            'small-modes.json', 'long-modes.json', 'performance-modes.json'}):
            pinned(path / name, digest)
    probe = PRIOR['read']('probe-viewall')
    PRIOR['check_cases']('viewall', probe['cases'])
    require(probe['program'] == PRIOR['PROBES']['viewall']
            and probe['workspace'] == PRIOR['CAPS']['viewall'][1]
            and probe['split'] == ['split=pass layers=30 z=8,13,5,4 regions=5 guard=256'],
            'previous split and guard cases')
    probe_end, _ = PRIOR['lease']('probe-viewall', 0, 150)
    old = []
    ids = set()
    for tag in ('small', 'long', 'control', 'performance'):
        variant = 'viewbase' if tag == 'control' else 'viewall'
        old.append(PRIOR['http'](tag, variant, ids)[1])
    finish, _ = PRIOR['lease'](PRIOR['MATRIX'], probe_end, 4800, old)
    require(finish < read('pilot-hcfeed-window')[0]['monotonic'], 'control order')


def instructions(source, listing):
    require('Function : Independent' in listing and 'code for sm_110a' in listing
            and source.count('fma.rn.f32x2 ') == 1, 'compile-only fixture')
    ops = re.findall(r'\bFFMA\s+R(\d+), R(\d+), R(\d+), R(\d+) ;', listing)
    require(len(ops) == 2 and all(out == acc for out, _, _, acc in ops)
            and all(int(y) == int(x) + 1 for x, y in zip(*ops)), 'two scalar FMAs')


def checks():
    instructions((HERE / 'independent.cu.in').read_text(),
                 (HERE / 'independent.sass.txt').read_text())
    previous()
    require(schedule() == (260, 8192), 'paired HC schedule')
    seen = set()
    finish, failed = pilots(seen)
    require(not failed, 'joint pilot')
    return numeric(finish), seen


MANIFEST = '1ba8dd70243a545c70c0399c6b28808ef2377e152864d2cd8ac618a9e340a395'
FIVE_MISSES = [(45056, 'uncached first token')]


def verify():
    names = PREV['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    end, seen = checks()
    _, failed = validation(end, seen)
    require(len(seen) == 59 and failed == FIVE_MISSES, 'five-tier verdict')
    require(failed and not any('natural' in name for name in names), 'five-tier stop')
    print('Ordinary inference only. Five-tier stop. Strict runtime retained.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        sources(args.check_sources)
    if args.programs:
        programs(args.programs)
