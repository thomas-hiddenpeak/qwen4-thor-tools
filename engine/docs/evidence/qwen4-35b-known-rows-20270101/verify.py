"""Offline verification of the ordinary GDN prompt recurrence study."""

import argparse
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
COMPACT = runpy.run_path(str(HERE.parent / 'qwen4-35b-compact-rows-20261231/verify.py'))
PRIOR = COMPACT['PRIOR']
require = PRIOR['require']
RUNNER = COMPACT['RUNNER']
PARENT = 'a46e7b6a2e3fd0939237fbb8e922b2e7f7fb155e'
SOURCE = '095b60d0223c622ad7580bd3910781972d5e5273'
WORKSPACE = '0e3eebeff96dfe6923865048f69568132243c934'
BINARY = '5fd521f4cb209a75c5e9c1078410079bb4253589ab79a1be87637d411799aee9'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def timeline():
    old = HERE.parent / 'qwen4-35b-qsa-order-20261231/timeline.json'
    data = PRIOR['pinned'](old, '643949e3044b160ab05068f69420bef6d1fce7268b7f0928e714d176b2c86668')
    first = json.loads(data)['stages']['first']
    total = sum(ns for _, ns in first.values())
    require(first['ProjectTile'] == [1688, 10186394592]
            and first['Gdn35PrefillScan'] == [120, 801933120]
            and total == 14651819229, 'historical activity totals')
    print('Previous 16K activity shares', {k: first[k][1] / total
                                           for k in ('ProjectTile', 'Gdn35PrefillScan')})


def check_rows(tokens, steps):
    """Check the data dependencies only, without assuming floating-point equality."""
    require(type(tokens) is int and tokens >= 1 and len(steps) == tokens, 'row count')
    carry = (0, 0)
    for t, (key, previous, query, updated, following) in enumerate(steps):
        require(carry == (key, previous) == (t, t), 'stale key or stale state')
        require((query, updated) == (t, t + 1), 'output must read the new state')
        require(following == (t + 1 if t + 1 < tokens else None), 'prompt boundary')
        carry = (following, updated)


def schedule(tokens):
    # State 0 enters this chunk. The terminal step cannot request another key.
    return [(t, t, t, t + 1, t + 1 if t < tokens - 1 else None) for t in range(tokens)]



NUMERIC, MATRIX = 'numeric-duo', 'duo-validation'
READ, BASE, RUN, TILES, GDN, TIERS, pinned = (
    PRIOR[k] for k in ('READ', 'BASE', 'RUN', 'TILES', 'GDN', 'TIERS', 'pinned'))


def expected_command(tag, port):
    old = PRIOR['expected_command'](tag.replace('duo', 'viewall'), port)
    return [s.replace('viewall', 'duo').replace(PRIOR['CAPS']['viewall'][2], BINARY)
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


def check_early_write(markers, rows, tag):
    # The 4K chunk boundary differs by one 4K page group from the old
    # 8192-token schedule. Only fully committed 8 MiB blocks may move.
    targets = [r for r in rows if r['length'] == 204800]
    if tag == 'small':
        require(not targets and not markers, 'unexpected early write')
        return
    prefix = 204799 if tag == 'long' else 204788
    total = 4916412416 + (10 * 6 * 4096 if tag == 'long' else 0)
    require(len(markers) == 1 and len(targets) == (1 if tag == 'long' else 3)
            and all(r['actual_input'] == prefix + 1 for r in targets), 'write scope')
    row, line = targets[0], markers[0]
    text = re.fullmatch(
        r'\[prefix-kv\] request=(\S+) prefix=(\d+) ready=(\d+) blocks=(\d+) '
        r'early_bytes=(\d+) tail_bytes=(\d+) early_ms=(\d+\.\d{3}) '
        r'tail_ms=(\d+\.\d{3}) saved=1', line)
    require(text and text[1] == row['response_id'], 'stage and request identity')
    length, ready, blocks, early, tail = (int(text[i]) for i in range(2, 7))
    work, final = map(float, (text[7], text[8]))
    size = 8 << 20
    kv, index, staged = COMPACT['staged'](length, ready)
    require(length == prefix and (kv, index) == (490, 60)
            and early == staged == blocks * size
            and 0 < tail < total == early + tail, 'staged extent coverage')
    save = row['cache'][-1]
    require(save['event'] == 'save' and save['prefix'] == length
            and save['layout'] == 'target' and save['source'] == 'shared'
            and save['disk_bytes'] >= total and save['error'] == 'none'
            and min(work, final) > 0 and abs(save['ms'] - work - final) < .0011,
            'transfer and pool accounting')
    return early, tail, work, final


def http(tag, seen):
    data, meta = read(tag), read(tag + '-modes')
    pilot = tag.startswith('pilot-')
    quality = tag in ('small', 'long')
    count = {'small': 9, 'long': 2}.get(tag, 6 if pilot else 15)
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['binary'] == BINARY and data['runner'] == RUNNER
            and data['build_cache'] == PRIOR['BUILD'] and data['evalscope'] == '1.12.0'
            and meta['lines'] == PRIOR['OLD']['MODES'] and not meta['study']
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and meta['storage'] == [
                '[35b] stored_vocab rows=248320 bytes=786929152 dense=1017118720 split=1']
            and meta['views'] == [PRIOR['marker']('viewall')] * (0 if quality else count),
            'model, workspace, storage or GDN mode')
    COMPACT['capacity'](data)
    base = READ['read'](tag if quality else 'performance')
    port = data['server']['argv'][5]
    args = base['server']['argv'][:]
    args[0] = PRIOR['EXE']
    args[5], args[9] = port, '4096'
    require(data['server'] == dict(base['server'], argv=args) and '--no-mtp' in args
            and not data['server']['effective_q4t_environment']
            and port.isdecimal() and 0 < int(port) < 65536, 'ordinary server argv')
    template = PRIOR['read']('pilot-viewbase') if pilot else base
    require(data['plan'] == template['plan'] and data['exit'] == template['exit'],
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
        RUN.OLD['performance'](rows, TIERS[:2] if pilot else TIERS, 3)
    control = base if quality else PRIOR['read']('pilot-viewbase' if pilot else 'control')
    for old, new in zip(control['rows'], rows, strict=True):
        require(old['prompt_sha256'] == new['prompt_sha256'] and
                old['output_sha256'] == new['output_sha256'],
                'reference prompt or text')
    if not pilot:
        require(not (meta['waves'] or meta['layer_save'] or meta['preallocated']), 'prefix mode')
        check_early_write(meta['early'], rows, tag)
    return data, (meta['pid'], rows), port


def pilot(seen):
    before, old_server, old_port = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    finish, port = PRIOR['lease']('pilot-viewbase', 0, 520, [old_server])
    require(port == old_port, 'control endpoint')
    tag = 'pilot-duo'
    after, server, port = http(tag, seen)
    finish, endpoint = lease(tag, finish, 520, [server])
    COMPACT['capacity'](before)
    require(port == endpoint and all(before[k] == after[k] for k in
            ('build_cache', 'evalscope', 'plan', 'exit', 'reservation', 'capacity'))
            and BASE['ARENA']['peak'](before, after) <= 0, 'schedule or capacity')
    gains, failed = COMPACT['decision'](before['rows'], after['rows'])
    print('pilot', gains, failed)
    require(len(seen) == 12 and not failed, 'pilot')
    return finish


def numeric(after):
    finish, _ = lease(NUMERIC, after, 900)
    a, b = read(NUMERIC), PRIOR['read']('numeric-viewall')
    for k in ('mix_source', 'capture_source', 'reference_script', 'hc', 'gdn', 'captures',
              'comparison', 'storage', 'score', 'score_source'):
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
    require(a['scan_source'] == '345fb2767c65f4e5afbffa7baa9ccfc356a1e325c2ada3d1ab0cd37af9174e06',
            'comparison kernel')
    host = (HERE / 'host.txt').read_text().splitlines()
    extra = (HERE / 'index.txt').read_text().splitlines()
    require(len(host) == 15 and all(s.startswith('PASS ') for s in host[:10])
            and host[10:14] == extra[:4] and extra[4:] == [
                '[PASS] committed_raw_index_with_shared_kv',
                '5 tests, 5 passed, 0 failed, 0 skipped'], 'host reports')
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
    for name, expected in [('src', 'db3f6e51865a0f65ec2710cbee87e81de1568d29'),
                           ('include', 'b960d88825aa94e2a7173e468afcc043cee5a00d')]:
        require(rev(SOURCE + ':' + name) == expected, 'research sources')
    for item in ('src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify'):
        require(rev(PARENT + ':' + item) == rev(PRIOR['CAPS']['viewbase'][0] + ':' + item),
                'control source ' + item)
    for item in ('src/model/gdn_storage.cuh', 'src/model/gdn_storage_impl.cuh'):
        require(rev(SOURCE + ':' + item) == rev(PRIOR['CAPS']['viewall'][0] + ':' + item),
                'reused layout probe ' + item)


def check_programs(root):
    pinned(root / 'duo-program/q4t', BINARY)
    pinned(root / 'viewbase-program/q4t', PRIOR['CAPS']['viewbase'][2])
    pinned(root / 'full-duo.py',
           '4ada41148a9c2f21c8b51e81efb8018a70eb99bc88c84594f5bc553c8ec01c11')
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('q4t_text_contracts', 'contracts'),
                      ('compare.cu', 'scan_source'), ('compare', 'scan_program'),
                      ('score', 'score_program')]:
        pinned(root / 'duo-program' / name, numeric_run[key])
    pinned(root / 'verify-duo.py', numeric_run['driver'])
    pinned(root / 'duo-required.out',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    print('Retained artifacts verified')


def manifest(folder, digest):
    raw = pinned(folder / 'SHA256SUMS', digest)
    names = {}
    for line in raw.decode().splitlines():
        checksum, name = line.split('  ')
        require(Path(name).name == name and name not in names, 'manifest member')
        names[name] = checksum
    return names


def previous():
    # Reference records are from another lease. Recheck their pins and
    # keep its server coverage separate from the three new processes.
    path = PRIOR['HERE']
    names = manifest(path, PRIOR['MANIFEST'])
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
    require(finish < read('pilot-duo-window')[0]['monotonic'], 'control order')


MANIFEST = '6b649642231dce01820f4a64a226e8344aa2bd7b94ece92a9d6ad986773c6b52'
FIVE_MISSES = [(4096, 'uncached first token'),
               (8192, 'uncached first token'),
               (45056, 'uncached first token'),
               (45056, 'first total'),
               (45056, '44K prefix save'),
               (204800, 'uncached first token'),
               (204800, 'first total')]


def verify():
    names = manifest(HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    timeline()
    for n in (1, 2, 127, 128, 129, 1006, 4074, 4095, 4096):
        check_rows(n, schedule(n))
    previous()
    seen = set()
    _, failed = validation(numeric(pilot(seen)), seen)
    require(failed == FIVE_MISSES and len(seen) == 53, 'five-tier verdict')
    require(failed and not any('natural' in name for name in names), 'five-tier stop')
    print('Five-tier stop. Strict runtime retained. No natural-text rerun.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
