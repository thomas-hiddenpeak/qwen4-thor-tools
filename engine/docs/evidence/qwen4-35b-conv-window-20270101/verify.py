"""Verify strict four-tap convolution windows and ordinary HTTP qualification."""

import argparse
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
HC = runpy.run_path(str(HERE.parent / 'qwen4-35b-hc-feed-20270101/verify.py'))
PRIOR, require, pinned = HC['PRIOR'], HC['require'], HC['pinned']
BASE, GDN, READ = HC['BASE'], HC['GDN'], HC['READ']
COMPACT, RUN, TILES, TIERS = (HC[k] for k in ('COMPACT', 'RUN', 'TILES', 'TIERS'))
PARENT = '4a1afe466e1c0bfcb5505aa7d32656fc47ddecfc'
SOURCE = '4e0c2b62525f3b4fa3d45da27bd96ecdccbfce8d'
WORKSPACE = 'a20737cb14e1037050c84b3934e24c1839863dff'
PROGRAM = 'd6b5861108884855d491361eee3ceab750875cf241aab06ded4e7dbfa5108172'
PILOT = 'pilot-conv8'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def windows(rows, tile=8, history=3, step=8):
    """Map one channel. Raw indices start at zero, prior rows at minus three."""
    require(128 <= rows <= 8192 and step > 0, 'prompt size')
    out = []
    for first in range(0, rows, step):
        head = tuple(range(-history, 0)) if first == 0 else tuple(range(first - history, first))
        raw = tuple(range(first, min(first + tile, rows)))
        available = head + raw
        for i, row in enumerate(raw):
            require(row == len(out) and available[i:i + 4] == tuple(range(row - 3, row + 1)),
                    'four taps in order')
            out.append(row)
    require(len(out) == rows, 'last output')
    return tuple(out[-3:])


def check_sources(root):
    def rev(spec):
        return subprocess.check_output(['git', '-C', root, 'rev-parse', '--verify', spec],
                                       text=True).strip()
    HC['sources'](root)
    require(rev(SOURCE + '^') == PARENT and rev(SOURCE + ':src') ==
            '6ba2276f7a82c7df0e9fb592d02b1809eb3d1397' and rev(SOURCE + ':include') ==
            rev(HC['JOINT'] + ':include'), 'candidate source')
    targets = ['src', 'include', 'tools/verify', 'cmake', 'CMakeLists.txt']
    require(all(rev(PARENT + ':' + path) == rev(HC['PARENT'] + ':' + path) for path in targets),
            'control runtime')
    diff = subprocess.check_output(['git', '-C', root, 'diff', '--name-only',
                                    HC['JOINT'], SOURCE, '--', *targets], text=True)
    require(diff.splitlines() == ['src/model/linear_attention.cu'], 'convolution difference')


def check_model(data, meta, count):
    HC['ordinary'](meta['lines'], data['server']['argv'])
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and data['runner'] == HC['RUNNER']
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['build_cache'] == PRIOR['BUILD'] and data['evalscope'] == '1.12.0'
            and meta['storage'] == PRIOR['read']('pilot-viewbase-modes')['storage']
            and meta['views'] == [PRIOR['marker']('viewall')] * count and not meta['study']
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'candidate identity and serving mode')
    COMPACT['capacity'](data)


def expected_command(tag, port):
    cmd = PRIOR['expected_command'](tag.replace('conv8', 'viewall'), port)
    return [a.replace('viewall', 'conv8').replace(PRIOR['CAPS']['viewall'][2], PROGRAM)
            for a in cmd]


NUMERIC, MATRIX = 'numeric-conv8', 'conv8-validation'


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


def pilot():
    HC['previous']()
    for n in (128, 129, 135, 136, 257, 1006, 4075, 4096, 8191, 8192):
        require(windows(n) == (n - 3, n - 2, n - 1), 'tail state')
    seen = set()
    before, server, endpoint = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    _, port = PRIOR['lease']('pilot-viewbase', 0, 520, [server])
    require(port == endpoint, 'control port')
    COMPACT['capacity'](before)
    names = HC['PREV']['manifest'](HC['HERE'], HC['MANIFEST'])
    name = 'hcjoint-validation-lease.json'
    finish = json.loads(pinned(HC['HERE'] / name, names[name]))['finished']['monotonic']
    tag = PILOT
    after, meta = read(tag), read(tag + '-modes')
    check_model(after, meta, 6)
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
    require(len(seen) == 12, 'pilot identities')
    return finish, seen, failed


def http(tag, seen):
    data, meta = read(tag), read(tag + '-modes')
    quality = tag in ('small', 'long')
    count = {'small': 9, 'long': 2}.get(tag, 15)
    check_model(data, meta, 0 if quality else count)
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
    for k in ('mix_source', 'capture_source', 'reference_script', 'hc', 'gdn',
              'captures', 'comparison', 'storage', 'score', 'score_source'):
        require(a[k] == b[k], k)
    require(a['capture'][:-1] == b['capture'][:-1] and a['views'] == [PRIOR['marker']('viewall')]
            and a['capture'][-1] == 'views=pass layers=30 words=754974720 raw=68565 '
            'projected=370560 capacity=30 logit_rows=42 vocab=248320 q_raw=0 z_raw=0',
            'real BF16 and logits')
    require(len(a['captures']) == 45 and a['gdn']['cases'] == 36
            and a['gdn']['mismatches'] == a['gdn']['nonfinite'] == 0, 'captures or scan')
    require(a['conv'] == 'conv35=pass cases=16 splits=6 outputs=427311104 states=540672 '
            'guard=32', 'device convolution, state and guards')
    pinned(HERE / 'compare.cu.in', a['scan_source'])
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
    print(a['conv'])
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


def programs(root):
    pinned(root / 'conv8-program/q4t', PROGRAM)
    pinned(root / 'viewbase-program/q4t', PRIOR['CAPS']['viewbase'][2])
    pinned(root / 'full-conv8.py', '3a92627deb894d5e86be21c2286e7b74cc220eb8fe047e2d472905cf0de295d8')
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('q4t_text_contracts', 'contracts'), ('compare.cu', 'scan_source'),
                      ('compare', 'scan_program'), ('score', 'score_program')]:
        pinned(root / 'conv8-program' / name, numeric_run[key])
    pinned(root / 'verify-conv8.py', numeric_run['driver'])
    pinned(root / 'conv8-required.out',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    print('Retained programs verified')


MANIFEST = '51c2bcdca6de3c7d1a0d66abe659ec8ea66b47de15644e3d3305e443e3f6fea3'
FIVE_MISSES = [(204800, 'uncached first token'),
               (204800, 'first total')]


def verify():
    names = HC['PREV']['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    finish, seen, failed = pilot()
    require(not failed, 'pilot')
    end, failed = validation(numeric(finish), seen)
    require(len(seen) == 53 and failed == FIVE_MISSES, 'five-tier decision')
    require(failed and not any('natural' in s for s in names), 'stop after five tiers')
    print('Ordinary HTTP five-tier stop')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        programs(args.programs)
