"""Replay two prefill handoffs against strict and screened ordinary HTTP."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE.parent / 'qwen4-35b-hc-prefetch-20270101/verify.py'))
COST, STRICT, SPAN, HC, BASE, GDN = (P[k] for k in ('COST', 'STRICT', 'SPAN', 'HC', 'BASE', 'GDN'))
DUO = COST['DUO']
require, pinned, metrics = P['require'], P['pinned'], P['metrics']
PARENT = '22024eeb0c1cf718beb5a76d89634a4a0ef5e7ec'
HINT, PAIR = 'pilot-onebar', 'pilot-tri35'
SOURCES = {
    HINT: ('3f9fd16320e025ef6a328d6476679b1a4a949a3c',
           '50362b900e8e9a68c15786f6630ae5e7a8cc91dd',
           'c3a9aafc9927126df7d575a53eb5a964e25781da0520046f3c70248d9f5ebfa3'),
    PAIR: ('f7f859a881d53ec36b451bd7c75f743a0b69426d',
           '2369253109cd145ec9a37b334fae64ea6e96e27e',
           'cc3458709778d901ef1a99e07559fb20a8f43872c79993090c075570dd49f66b'),
}
PROBES = {
    'probe-onebar': '9a968f12399a4957cd5a80b53c8b9e8de0f4abee52372202d7b73e6987aba264',
    'probe-tri35': '5c3f90fc7572246f48ce975a90e2a188ad861125d80355a645ab32c76a359780',
}
MANIFEST = 'f5e39b2cf415fa4c462f80024be10d47599f8e4a4d10f6c5a0a23a3eb27c60eb'
WIDTHS = (12288, 8192, 1024)


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(repo):
    P['check_sources'](repo)

    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

    targets = ['src', 'include', 'tools/verify', 'cmake', 'CMakeLists.txt']
    path = 'src/model/gdn_pair_screen.cuh'
    require(not git('diff', '--name-only', P['PARENT'], PARENT, '--', *targets),
            'strict control changed')
    for tag, parent in ((HINT, PARENT), (PAIR, SOURCES[HINT][0])):
        commit = SOURCES[tag][0]
        require(git('rev-parse', commit + '^') == parent and
                git('diff', '--name-only', P['SOURCES'][P['PAIR']][0], commit,
                    '--', *targets) == path, 'candidate ancestry or scope')
    old, first, second = [git('show', s + ':' + path)
                          for s in (P['SOURCES'][P['PAIR']][0], SOURCES[HINT][0],
                                    SOURCES[PAIR][0])]
    require(first.count('__pipeline_wait_prior(0);') == 2 and
            'buffers=2' in first and 'buffers=3' in second and
            'return pack ^ ((row >> 1) & 3);' in second and
            'FetchScreen(tiles[slot ? slot - 1 : 2], panel, p + 2 * kSlice)' in second and
            '__pipeline_commit();  // Empty successor' in second and
            old.split('void Repair(', 1)[1].split('static const bool announced')[0] ==
            second.split('void Repair(', 1)[1].split('static const bool announced')[0],
            'wait, layout or ordered repair')


def ranges(swizzle=lambda row, k: k ^ ((row >> 1) & 3)):
    # Each producer writes a four-pack row of both operands. Check producer
    # and fragment addresses independently, including the 128-row offset.
    writes = {}
    for lane in range(512):
        row, k = divmod(lane, 4)
        for offset in (0, 128):
            target = (offset + row) * 4 + swizzle(row, k)
            writes[target] = (offset + row, k)
    require(sorted(writes) == list(range(1024)), 'missing or overlapping write')
    for row in range(0, 256, 8):
        for k in range(4):
            addresses = [r * 4 + swizzle(r, k) for r in range(row, row + 8)]
            require({n % 8 for n in addresses} == set(range(8)) and
                    [writes[n] for n in addresses] == [(r, k) for r in range(row, row + 8)],
                    'bank group or reader mismatch')


def schedule(depth, empty=True, refill=lambda i, depth: (i - 1) % depth):
    require(depth in (2, 3), 'stage count')
    # Model the least progress allowed by wait_prior(depth - 2).
    pending = list(range(depth - 1))
    slots = pending + [None]
    for i in range(64):
        require(len(pending) > depth - 2 and pending.pop(0) == i
                and slots[i % depth] == i, 'read before publication')
        next_slice = i + depth - 1
        if next_slice < 64:
            slot = refill(i, depth)
            require(0 <= slot < depth and slots[slot] is None, 'overwrite before barrier')
            slots[slot] = next_slice
            pending.append(next_slice)
        elif i < 63 and empty:
            pending.append(None)
        slots[i % depth] = None
    require(not any(s is not None for s in slots + pending), 'unfinished reads')


def instructions(path):
    """Inspect normal serving kernels. Trace specializations are probe-only."""
    def dump(*opts):
        return subprocess.run(['cuobjdump', *opts, path], check=True, text=True,
                              capture_output=True).stdout

    functions = re.findall(
        r' Function (\w+gdn_pair6(ScreenILb0E|RepairI)Li(\d+)E\w+):\n'
        r'  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',
        dump('--dump-resource-usage'))
    require(len(functions) == 6, 'expected three widths per serving kernel')
    listing = dump('--dump-sass', '--function', ','.join(x[0] for x in functions))
    report = {}
    for symbol, kind, width, *usage in functions:
        marker = 'Function : ' + symbol + '\n'
        require(listing.count(marker) == 1, 'ambiguous kernel')
        text = listing.split(marker)[1].split('Function : ')[0]
        ops = [m[1].strip() for m in re.finditer(r'/\*[0-9a-f]{4,6}\*/\s+([^;\n]+) ;', text)]
        name = kind[:6].lower() + width
        require(name not in report, 'duplicate width')
        waits = [o.split('SB0, ')[1] for o in ops if 'DEPBAR.LE SB0, ' in o]
        counts = Counter(re.sub(r'^@!?U?P\w*\s+', '', op).split(' ')[0] for op in ops)
        keys = ('BAR.SYNC.DEFER_BLOCKING', 'LDGDEPBAR', 'FFMA', 'HMMA.16816.F32.BF16')
        report[name] = dict(usage=list(map(int, usage)), waits=waits, length=len(ops),
                            opcodes={key: counts[key] for key in keys},
                            digest=sha256('\n'.join(ops).encode()).hexdigest())
    return report


def resources(records):
    for name, syncs, commits, first in [('warmpair', 2, 3, False),
                                        ('onebar', 1, 2, True), ('tri35', 1, 4, False)]:
        for width in WIDTHS:
            screen = records[name]['screen' + str(width)]
            repair = records[name]['repair' + str(width)]
            large = name == 'tri35'
            usage = [112 if width == 12288 else 111, 0, 50176, 0] if large else [113, 0, 41984, 0]
            require(screen['usage'] == usage and repair['usage'] == [63, 0, 46096, 0] and
                    screen['waits'] == repair['waits'] == ['0x0' if first else '0x1'] and
                    screen['opcodes'] == opcodes(syncs, commits, 0, 16) and
                    repair['opcodes'] == opcodes(5, 2 if first else 3, 64, 0),
                    'unexpected serving instructions')
            if large:
                require(repair == records['warmpair']['repair' + str(width)], 'repair changed')


def opcodes(syncs, commits, ffma, hmma):
    return {'BAR.SYNC.DEFER_BLOCKING': syncs, 'LDGDEPBAR': commits, 'FFMA': ffma,
            'HMMA.16816.F32.BF16': hmma}


def original_binary(engine, raw, expected, digest, captured):
    binary = expected['argv'][0]
    require(binary == '$ENGINE/.q4t-work/q4-35b-20261229/build/q4t' and
            raw['argv'][0] == str(engine / binary.removeprefix('$ENGINE/')) and
            captured.splitlines() == [digest], 'original executable or digest')


def launch_record(root, folder, data, lines, modes):
    raw = json.loads((folder / 'server-command.json').read_bytes())
    original_binary(root.resolve().parents[1], raw, data['server'], data['binary'],
                    (folder / 'binary.sha256').read_text())
    ordinary_launch(raw, data['server'], lines, modes)


def ordinary_launch(raw, expected, lines, modes):
    # Only the binary and model paths are redacted in these HTTP commands.
    argv = raw['argv'][:]
    HC['ordinary'](modes['lines'], argv)
    argv[0], argv[3] = expected['argv'][0], expected['argv'][3]
    require(dict(raw, argv=argv) == expected and
            [s for s in lines if s.startswith('[q4t][capabilities]')] == modes['lines'],
            'original HTTP command or effective mode')


def programs(root):
    for label, digest in [('warmpair', P['SOURCES'][P['PAIR']][2]),
                          ('onebar', SOURCES[HINT][2]), ('tri35', SOURCES[PAIR][2])]:
        path = root / (label + '-program') / 'q4t'
        pinned(path, digest)
        require(instructions(path) == read('resources')[label], label + ' SASS')
        if 'probe-' + label in PROBES:
            pinned(path.parent / 'probe', PROBES['probe-' + label])
    directories = [root / key / '.q4t-work' / ('pilot-' + key) / 'http'
                   for key in ('ordered35', 'warmpair')]
    for folder, control, name in zip(directories, (STRICT, P),
                                     (STRICT['PILOT'], P['PAIR']), strict=True):
        data = control['read'](name)
        log = pinned(folder / 'server.log', data['server_log_sha256']).decode().splitlines()
        launch_record(root, folder, data, log, control['read'](name + '-modes'))
    for tag in (*SOURCES, AUDIT, 'small', 'long', 'performance'):
        trial = 'onebar' if tag == HINT else 'tri35'
        work = root / trial / '.q4t-work'
        base = work / tag / 'http' if tag in (*SOURCES, AUDIT) else work / MATRIX / tag
        directories.append(base)
        data, modes = read(tag), read(tag + '-modes')
        pinned(base / 'results.json', data['results_sha256'])
        lines = pinned(base / 'server.log', data['server_log_sha256']).decode().splitlines()
        launch_record(root, base, data, lines, modes)
        require(all(sum(key in line for line in lines) == count
                    for key, count in modes['counts'].items())
                and [s for s in lines if 'server_destroyed' in s] == modes['destroyed']
                and [s for s in lines if s.startswith('[hc-up]')] == modes['up']
                and [s for s in lines if s.startswith('[hc-up-check]')] == modes['up_check']
                and [s for s in lines if s.startswith('[gdn-handoff]')] == modes['handoff']
                and int((base / 'server.pid').read_text()) == modes['pid'],
                tag + ' modes or final quota')
    path = root / 'tri35/.q4t-work' / NATURAL
    data = read('natural')
    server = data.pop('server')
    lines = pinned(path / 'server.log', server['server_log']).decode().splitlines()
    meta = read('natural-modes')
    require([s for s in lines if s.startswith('[q4t][capabilities]')] == meta['lines'] and
            [s for s in lines if s.startswith('[gdn-handoff]')] == meta['handoff'] and
            all(sum(key in line for line in lines) == count
                for key, count in meta['counts'].items()), 'natural markers')
    require(json.loads((path / 'receipt.json').read_bytes()) == server and
            json.loads((path / 'speeds.json').read_bytes()) == data, 'natural receipts')
    pinned(root / 'ordered35-program/q4t', STRICT['PROGRAM'])
    n = read(NUMERIC)
    P['local_weights'](root, directories, n['captures'])
    for filename, key in (('q4t_text_capture', 'binary'), ('q4t_capture_expanded', 'expanded'),
                          ('q4t_capture_expanded.cpp', 'capture_source'),
                          ('q4t_text_contracts', 'contracts'), ('score', 'score_program'),
                          ('compare', 'scan_program')):
        pinned(root / 'tri35-program' / filename, n[key])
    for name, digest in n['captures'].items():
        pinned(root / 'tri35/.q4t-work' / NUMERIC / 'native' / name, digest)


AUDIT = 'audit-tri35'
NUMERIC = 'numeric-tri35'
MATRIX = 'tri35-validation'
NATURAL = 'tri35-natural'
TIERS = [1024, 4096, 8192, 45056, 204800]


def stage_command(tag, port):
    if tag in SOURCES:
        return [arg.replace('warmpair', tag.removeprefix('pilot-'))
                for arg in P['expected_command'](P['PAIR'], port)]
    if tag in PROBES:
        args = DUO['expected_command'](DUO['TEST'], port)
        return [arg.replace('duo35', tag.removeprefix('probe-')) for arg in args]
    require(tag in (AUDIT, NUMERIC, MATRIX, NATURAL), 'stage')
    args = SPAN['expected_command'](tag.replace('tri35', 'span35'), port)
    return [arg.replace('span35', 'tri35').replace(SPAN['PROGRAM'], SOURCES[PAIR][2])
            .replace('b610a3b466a40ab699de3ca33cec4d62850b91b83129d82af46afb89434cf715',
                     STRICT['PROGRAM']) for arg in args]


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
            and log['command'] == stage_command(tag, port), 'lease or command')
    GDN['monitor_session'](log, samples)
    rows = [row for _, group in servers for row in group]
    BASE['JOINT']['check_window'](window, log, seconds, rows)
    if tag in PROBES:
        child = read(tag)['child']
        require(not servers and child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] < hi and child['child_pid'] > 0
                and all(s['monotonic'] >= child['monotonic'] for s in samples if s['pids']),
                'probe child')
        GDN['ordered_pids'](samples, lo, hi, [child['child_pid']])
    elif tag == NATURAL:
        GDN['ordered_pids'](samples, lo, hi, [read('natural-modes')['server_pid']])
        COST['READ']['B']['natural_window'](read('natural')['rows'], window)
    elif servers:
        BASE['STAGING']['HC']['single_stream'](rows)
        GDN['ordered_pids'](samples, lo, hi, [pid for pid, _ in servers])
        GDN['check_coverage'](samples, servers)
    else:
        require(tag == NUMERIC, 'missing HTTP records')
        COST['READ']['PARENT']['processes'](window, samples, read(tag)['processes'])
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def handoff(markers, depth):
    require(sorted(markers) == sorted(f'[gdn-handoff] width={w} slices=64 buffers={depth}'
                                       for w in WIDTHS), 'missing or wrong handoff')


def check_model(tag, data, meta):
    hint, audit = tag == HINT, tag == AUDIT
    ref = HINT if hint else PAIR
    source, workspace, binary = SOURCES[ref]
    HC['ordinary'](meta['lines'], data['server']['argv'])
    COST['ordinary'](meta['counts'])
    (line,) = meta['destroyed']
    P['clean_exit'](data['quota'], line)
    handoff(meta['handoff'], 2 if hint else 3)
    SPAN['single_modes'](meta, audit)
    SPAN['PREVIOUS']['check_study'](meta, audit)
    require(meta['up'] == ['[hc-up] k=256 width=8192 resident=64x128']
            and bool(meta['up_check']) == audit, 'up projection path')
    count = 0 if tag in ('small', 'long') else len(data['rows'])
    require(meta['source'] == source and meta['workspace'] == data['workspace'] == workspace
            and data['binary'] == binary and data['runner'] == HC['RUNNER']
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['build_cache'] == SPAN['PRIOR']['BUILD'] and data['evalscope'] == '1.12.0'
            and meta['storage'] == SPAN['PRIOR']['read']('pilot-viewbase-modes')['storage']
            and meta['views'] == [SPAN['PRIOR']['marker']('viewall')] * count
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'binary, layout, identity or serving mode')
    SPAN['COMPACT']['capacity'](data)


def compare_http(tag, seen):
    data, meta = read(tag), read(tag + '-modes')
    check_model(tag, data, meta)
    audit = tag == AUDIT
    quality = tag in ('small', 'long')
    pilot = tag in SOURCES or audit
    base = STRICT['read'](STRICT['PILOT'] if pilot else tag)
    args = base['server']['argv'][:]
    port = args[5] = data['server']['argv'][5]
    env = {SPAN['FLAG']: 'check' if audit else '1'}
    plan, exit_record = base['plan'], base['exit']
    controls = base['rows']
    if audit:
        plan = dict(plan, lengths=[4096], repeats=1, requests=[dict(plan['requests'][1], repeats=1)])
        exit_record = dict(exit_record, completed=1)
        controls = controls[3:4]
    require(data['server'] == dict(base['server'], argv=args, effective_q4t_environment=env)
            and port.isdecimal() and 0 < int(port) < 65536 and data['plan'] == plan
            and data['exit'] == exit_record and BASE['ARENA']['peak'](base, data) <= 0
            and all(data[k] == base[k] for k in ('reservation', 'capacity', 'build_cache')),
            'schedule, ordinary mode, capacity or cleanup')
    rows = data['rows']
    SPAN['TILES']['check_streams'](rows)
    COST['READ']['STORE']['record_ids'](rows, seen, len(controls))
    run = SPAN['RUN'].OLD
    run['cache_paths'](rows, quality=quality)
    if quality:
        tasks = COST['READ']['PARENT']['retrievals'](lambda name: (HERE.parent / name).read_bytes())
        tasks = tasks[:9] if tag == 'small' else tasks[9:]
        require(run['quality'](rows, tasks) == run['quality'](controls, tasks)
                and [r['id'] for r in rows] == [r['id'] for r in controls], 'retrieval quality')
    else:
        lengths = [4096] if audit else [1024, 4096] if pilot else TIERS
        run['performance'](rows, lengths, 1 if audit else 3)
    for old, new in zip(controls, rows, strict=True):
        require(all(old[k] == new[k] for k in ('actual_input', 'actual_output', 'finish',
                                               'prompt_sha256', 'output_sha256')),
                'reference input, finish or output mismatch')
    physical = STRICT['records'](meta, rows)
    if pilot:
        require(physical == {4074: 140513280} and not meta['early'], '4K prefix bytes')
    else:
        require(not meta['layer_save'] and not meta['preallocated'], 'cache mode')
        STRICT['staged'](meta['early'], rows, tag, physical)
    return data, (meta['pid'], rows), port


def cases(tag, items, controls):
    require(tag in PROBES and len(controls) == 45, 'wrong probe or control')
    if tag == 'probe-onebar':
        require(items == controls, 'two-slot differential')
    else:
        require(len(items) == 48, 'missing empty tail')
        for i, (width, size) in enumerate(zip(WIDTHS, (247816, 165384, 21128), strict=True)):
            start = 16 * i
            require(items[start:start + 15] == controls[i * 15:i * 15 + 15],
                    'three-slot differential')
            require(items[start + 15] == dict(
                label='empty_tail', m=129, k=2048, widths=controls[i * 15]['widths'],
                raw=[0, 0], redo=[0, 0], missed=[0, 0], flags=0, trace=0, batches=0,
                multi=0, scratch=size, guards=True, groups=[0] * (width // 64)),
                'unexpected empty tail')
    return sum(r['m'] * sum(r['widths']) for r in items)


def verdict(strict, previous, rows):
    misses = P['verdict'](strict, rows, P['PAIR'])
    for i, n in ((0, 1024), (3, 4096)):
        a = metrics(previous[i:i + 3], n)
        b = metrics(rows[i:i + 3], n)
        if b[0] > a[0] * .99:
            misses.append((n, 'incremental cold'))
        if b[2] >= a[2]:
            misses.append((n, 'incremental first'))
    return misses


def pilots():
    strict = STRICT['read'](STRICT['PILOT'])['rows']
    previous = P['read'](P['PAIR'])['rows']
    prior = P['read'](P['NATURAL'] + '-lease')['finished']['monotonic']
    seen = set()
    controls = [(STRICT['PILOT'], strict), (P['PAIR'], previous)]
    for _, rows in controls:
        COST['READ']['STORE']['record_ids'](rows, seen, 6)
    reference = DUO['read'](DUO['TEST'])['cases']
    require(DUO['cases'](reference, SPAN['read'](SPAN['TEST'])['cases']) ==
            (71586816, 24189018, 31393428, 8, 18015584256, 11345289216), 'reference cases')
    pinned(DUO['HERE'] / 'probe.cu.in',
           '7124cc185adb4d51855fde685a1712c8bd447b7880d64f9cda17f0b8a87c558d')
    for tag in (HINT, PAIR, AUDIT):
        data, group, port = compare_http(tag, seen)
        prior, endpoint = lease(tag, prior, 300 if tag == AUDIT else 520, [group])
        require(port == endpoint, 'port')
        if tag == AUDIT:
            break
        label = tag.removeprefix('pilot-')
        lines = (HERE / (label + '-fragments.txt')).read_text().splitlines()
        require(lines[:4] == (P['HERE'] / 'fragments.txt').read_text().splitlines()[:4],
                'tokenizer')
        rows = data['rows']
        SPAN['PREVIOUS']['check_fragments'](lines[4:], [*controls, (tag, rows)])
        failed = verdict(strict, previous, rows)
        expected = [(1024, 'incremental cold'), (4096, 'incremental cold'),
                    (4096, 'incremental first')]
        require(failed == (expected if tag == HINT else []), 'pilot gates')
        print(tag, [metrics(rows[i:i+3], n) for i, n in ((0, 1024), (3, 4096))], failed)
        probe = 'probe-' + label
        prior, _ = lease(probe, prior, 240)
        record = read(probe)
        require(record['program'] == PROBES[probe] and record['workspace'] == SOURCES[tag][1],
                'standalone candidate')
        total = cases(probe, record['cases'], reference)
        require(total == (71586816 if tag == HINT else 74360832), 'probe coverage')
        print(probe, total, 'BF16')
    audit = read(AUDIT + '-modes')
    total, counts, diff, bad, spot = SPAN['PREVIOUS']['verify_audit'](audit['audit'])
    single = SPAN['check_single'](audit['single_check'])
    require(total == 1501839360 and (diff, bad, spot) == (0, 0, 6)
            and counts == {8192: 96493422, 4096: 24901132}
            and single == {8192: 25083104, 1024: 15305618}
            and total + 500613120 + P['hc_audit'](audit['up_check']) == 4672389120
            and all(audit[k] == SPAN['read'](SPAN['AUDIT'] + '-modes')[k]
                    for k in ('audit', 'single_check')), 'strict input coverage')
    print('190 projections, 4672389120 BF16 values on the strict trajectory')
    return prior, seen


def numeric(after):
    a = read(NUMERIC)
    P['radix_snapshot'](a['captures'])
    finish, _ = lease(NUMERIC, after, 900)
    ref = STRICT['read'](STRICT['NUMERIC'])
    for k in ('conv', 'scan_source', 'mix_source', 'reference_script', 'hc', 'gdn', 'captures',
              'comparison', 'storage', 'score', 'score_source', 'views'):
        require(a[k] == ref[k], k)
    require(a['binary'] == '1151bdecf65d12c21c24329c11a777d51e9ce0678c3d5fd08e6574e7f6482991'
            and a['capture'] == ['ordered_projection=pass cases=25', *ref['capture'][1:]]
            and ref['capture'][0] == 'ordered_projection=pass cases=24'
            and len(a['captures']) == 45 and a['gdn']['cases'] == 36
            and a['gdn']['mismatches'] == a['gdn']['nonfinite'] == 0,
            'ordered HC, independent dot, scan or capture results')
    cpu = a['comparison']
    require(cpu['native_first'] == cpu['first'] == 11751
            and cpu['native_second'] == cpu['second'] == 13
            and all(0 <= cpu[k] <= .15 for k in ('logits_l2', 'decode_l2')), 'CPU comparison')
    COST['READ']['PARENT']['check_scores'](a['score'])
    pinned(HERE / 'score.cu.in', a['score_source'])
    pinned(STRICT['HERE'] / 'compare.cu.in', a['scan_source'])
    pinned(HERE / 'contracts.txt',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    print('25 ordered projections, 45 captures, 61 contracts and two CPU steps')
    return finish


def incremental(before, current):
    # Report the preceding study separately, with no new promotion gates.
    require(len(before) == len(current) == len(TIERS) * 3 and all(
        a[k] == b[k] for a, b in zip(before, current, strict=True)
        for k in ('actual_input', 'actual_output', 'prompt_sha256', 'output_sha256', 'finish')),
        'incremental five-tier identity')
    changes = {}
    for i, n in enumerate(TIERS):
        a, b = [metrics(rows[3 * i:3 * i + 3], n) for rows in (before, current)]
        changes[n] = dict(cold_pct=100 * (b[0] / a[0] - 1),
                          decode_pct=100 * (b[1] / a[1] - 1),
                          first_ms=1000 * (b[2] - a[2]), median_ms=1000 * (b[3] - a[3]))
    return changes


def matrix(after, seen):
    batches = [compare_http(tag, seen) for tag in ('small', 'long', 'performance')]
    servers = [b[1] for b in batches]
    finish, port = lease(MATRIX, after, 3600, servers)
    require(port == batches[0][2] and len({b[2] for b in batches}) == 3
            and len({server[0] for server in servers}) == 3, 'matrix endpoints')
    before, current = STRICT['read']('performance')['rows'], batches[2][0]['rows']
    gains, failed = STRICT['PRIOR']['decide'](before, current, TIERS)
    physical = STRICT['records'](read('performance-modes'), current)
    for prefix, length in ((45049, 45056), (204788, 204800)):
        if STRICT['size_miss'](physical, prefix, 85):
            failed.append((length, 'physical bytes'))
    reads = COST['READ']['check_hits'](before[-3:], current[-3:])
    print('11 retrievals, 15 performance requests, 200K restores (ms)', reads['ms'])
    print('five tiers', gains, 'misses', failed)
    changes = incremental(P['read']('performance')['rows'], current)
    for n, row in changes.items():
        print('vs previous', n, {k: round(v, 4) for k, v in row.items()})
    return finish, failed


def natural(end, seen):
    # Same original client prompts. Take all reference times from the
    # independent, non-speculative series.
    ref = COST['READ']
    staging = ref['STAGING']
    ref['PREV']['check_references'](lambda name: (HERE.parent / name).read_bytes())
    before, after = STRICT['read']('natural'), read('natural')
    lease(NATURAL, end, 900)
    previous = P['read']('natural')
    for data, binary in ((before, STRICT['PROGRAM']), (previous, P['SOURCES'][P['PAIR']][2]),
                         (after, SOURCES[PAIR][2])):
        rules = staging['HC']['rules']()
        rules.OLD['RUNNER'] = ref['PROGRAM'].OLD['RUNNER']
        rules.PROGRAM['expert'] = binary
        rules.reference_report(data)
        ref['PREV']['PRIOR']['natural_cache'](data, seen)
    staging['HC']['same_responses'](before['rows'], after['rows'])
    staging['HC']['same_responses'](previous['rows'], after['rows'])
    staging['plain']()
    plain = staging['RUN'].read('plain')
    matched = staging['plain_summary'](plain, after)
    isolated = ref['PARENT']['ordinary_comparison'](before, after, plain)
    require(isolated == read('ordinary') and all(isolated[str(k)]['meets_reference'] == v
                                                for k, v in matched.items()),
            'ordinary vLLM comparison')
    info, server = read('natural-modes'), after['server']
    HC['ordinary'](info['lines'], server['options'])
    COST['ordinary'](info['counts'])
    SPAN['PREVIOUS']['check_study'](info, False)
    SPAN['single_modes'](info)
    (line,) = info['destroyed']
    handoff(info['handoff'], 3)
    P['clean_exit'](server['quota'], line)
    require(info['up'] == read(PAIR + '-modes')['up'] and not info['up_check']
            and BASE['ARENA']['peak'](before['server'], server) <= 0
            and (info['source'], info['workspace'], server['binary']) == SOURCES[PAIR]
            and sorted(info['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and info['storage'] == read(PAIR + '-modes')['storage']
            and info['server_log_sha256'] == server['server_log']
            and info['views'] == [SPAN['PRIOR']['marker']('viewall')] * 15
            and not any(info[k] for k in ('early', 'layer_save', 'preallocated')),
            'natural server or peak')
    calls = [r['q4t'] for r in after['rows'] if r['q4t']['prompt_tokens'] != 1024]
    saves = [r for r in server['cache'] if r['event'] == 'save']
    require(len(calls) == len(saves) == len(info['packed']) == 10
            and len(info['waves']) == 5, 'natural snapshot count')
    charges = []
    for i, (q, save, line) in enumerate(zip(calls, saves, info['packed'], strict=True)):
        prefix = q['prompt_tokens'] - 1
        row = dict(response_id=q['request_id'], actual_input=prefix + 1, ttft=q['first_s'],
                   cache=[dict(save, prefix=int(save['prefix']), ms=float(save['ms']),
                               disk_bytes=int(save['disk_bytes']))])
        require(save['request'] == q['request_id'], 'natural cache request')
        charges.append(STRICT['dimensions'](prefix)[0])
        require(int(save['disk_bytes']) >= sum(charges[-8:]), 'natural cache undercharged')
        STRICT['records'](dict(packed=[line], waves=info['waves'][i:i + 1]), [row])
    misses = ref['PREV']['natural_gains'](before['q4t'], after['q4t'])
    prior_misses = ref['PREV']['natural_gains'](previous['q4t'], after['q4t'])
    require(prior_misses == [['1024', 'total'], ['1024', 'decode'], ['4096', 'decode'],
                             ['16384', 'decode']], 'incremental natural decision')
    require(len(seen) == 51 + 3 * 15 and misses == NATURAL_MISSES and len(isolated) == 3
            and all(len(v['meets_reference']) == 3 and not any(v['meets_reference'].values())
                    for v in isolated.values()), 'ordinary decision')
    print('natural regressions vs previous', prior_misses)
    print('natural protections', misses, 'vs ordinary vLLM', matched)


NATURAL_MISSES = []
FIVE_MISSES = []


def verify():
    for folder, digest in ((SPAN['HERE'], SPAN['MANIFEST']), (STRICT['HERE'], STRICT['MANIFEST']),
                           (COST['HERE'], COST['MANIFEST']), (P['HERE'], P['MANIFEST']),
                           (DUO['HERE'], DUO['MANIFEST']), (HERE, MANIFEST)):
        entries = HC['PREV']['manifest'](folder, digest)
        other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
        require({f.name for f in folder.iterdir()} - other == entries.keys(), 'receipt scope')
        for name, checksum in entries.items():
            pinned(folder / name, checksum)
    ranges()
    schedule(2)
    schedule(3)
    resources(read('resources'))
    end, seen = pilots()
    end, failed = matrix(numeric(end), seen)
    # Four six-call pilots, one strict trajectory, eleven retrievals and fifteen timed calls.
    require(len(seen) == 4 * 6 + 1 + 11 + 15 and failed == FIVE_MISSES, 'five-tier decision')
    natural(end, seen)
    print('ordinary prefill handoff verified', failed)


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
