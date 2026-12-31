"""Check ordinary decode HC hints, guarded reads and two bounded HTTP trials."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
COST = runpy.run_path(str(HERE.parent / 'qwen4-35b-strict-cost-20270101/verify.py'))
STRICT, SPAN, HC, BASE, GDN = (COST[k] for k in ('STRICT', 'SPAN', 'HC', 'BASE', 'GDN'))
require, pinned = COST['require'], COST['pinned']
PARENT = 'f143a4fa3264b9cc624184e75f35fe405f84ff19'
HINT, PAIR = 'pilot-leadup', 'pilot-warmpair'
SOURCES = {
    HINT: ('e03ee68b819634ed008ec147ac7348c7e3c9622f',
           '5b8e046d22ac8852f87f6ec7ee8c2934bbd57efa',
           '68cc6460c46a9f3e88f5f4ef4414e2619f7ee9e9f6946a95b6fa0d25083d7421'),
    PAIR: ('32c8ddf4082020b81ad35ff703a1084f0d1f31f5',
           '3c5fc15990084f38326a1bfb6c5a8ee1d808ff5e',
           '6b81128d6974d4645bfe8d962805f1e15c7f4f2ba7fc89f5c872d5352be7c82e'),
}
MANIFEST = 'e76cc91277bde43697dcdc7a0fe7265459e70afaaf3c1b545ea67e338c70a0e4'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(repo):
    COST['check_sources'](repo)

    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

    targets = ['src', 'include', 'tools/verify', 'cmake', 'CMakeLists.txt']
    changes = ['include/q4t/model/ordered_projection.h', 'src/model/hyperconnection.cu',
               'src/model/ordered_projection.cu', 'tools/verify/text_capture.cpp']
    first, second = SOURCES[HINT][0], SOURCES[PAIR][0]
    require(not git('diff', '--name-only', COST['PARENT'], PARENT, '--', *targets),
            'changed reference')
    for ref, parent, baseline in ((first, PARENT, PARENT), (second, first, COST['SOURCE'])):
        require(git('rev-parse', ref + '^') == parent and
                git('diff', '--name-only', baseline, ref, '--', *targets).splitlines() == changes,
                'unexpected model changes')
    old = git('show', first + ':src/model/ordered_projection.cu')
    new = git('show', second + ':src/model/ordered_projection.cu')
    require(old.replace('All single-row callers use K = 2048 or 4096, in complete bursts.',
                        'The shortest row (HC up, K = 256) still has four complete bursts.')
            .replace('(k == 2048 || k == 4096)', '(k == 2048 || k == 4096 || '
                     '(n == 8192 && k == 256))') == new, 'unexpected row or hint change')
    require(all(s in old for s in (
        'constexpr int kHcUpElements = 8192 * 256;',
        'const bool gate = blockIdx.x == 256 / kColumns;',
        'if (up && !gate && tid == kHcWarp)',
        'const auto* ptr = up + (r * blocks + blockIdx.x) * slice;',
        'cp.async.bulk.prefetch.L2.global [%0], %1;',
        'up.size() != kHcUpElements || !ValidInput(up.data())')), 'hint source')


def ranges(blocks=64, rounds=32, size=2048, width=8192, depth=256):
    # One producer lane per down block. The 65th block handles injection.
    require((blocks, rounds) == (256 // 4, 8192 // (8 * 32)), 'shape')
    high = 0
    for r in range(rounds):
        for block in range(blocks):
            start = (r * blocks + block) * size
            require(size > 0 and size % 16 == start % 16 == 0 and start == high
                    and start + size <= width * depth * 2, 'hint out of range')
            high = start + size
    require(high == width * depth * 2 == 4194304, 'matrix coverage')
    # For the four-burst up dot, a warp reads four rows at a time. Each
    # 16-byte pack of every 512-byte row has exactly one producer.
    offsets = [(lane // 8 + group * 4) * 32 + burst * 8 + lane % 8
               for burst in range(4) for group in range(8) for lane in range(32)]
    require(sorted(offsets) == list(range(1024)), 'cooperative row coverage')
    return high


def clean_exit(quota, line):
    prefix = '[q4t][cuda-quota] '
    require(line.startswith(prefix) and json.loads(line[len(prefix):]) == quota,
            'unmatched quota log')
    require(quota['event'] == 'server_destroyed' and quota['enabled'] is True
            and quota['poisoned'] is False and all(type(quota[k]) is int and quota[k] == 0
            for k in ('charged_bytes', 'live_bytes', 'pending_bytes', 'unknown_bytes',
                      'entries', 'byte_rejections', 'entry_rejections', 'stream_rejections',
                      'contract_failures', 'backend_failures')), 'unclean shutdown')


def metrics(rows, n):
    require(len(rows) == 3 and all(r['length'] == n and all(
        type(r[k]) in (int, float) and 0 < r[k] < math.inf
        for k in ('ttft', 'decode_tps', 'latency')) for r in rows), 'bad timing')
    cold = median(r['ttft'] for r in rows) if n == 1024 else rows[0]['ttft']
    return cold, median(r['decode_tps'] for r in rows), rows[0]['latency'], median(
        r['latency'] for r in rows)


def verdict(control, trial, tag, screen=False):
    require(tag in SOURCES and len(control) == len(trial) == 6
            and (not screen or tag == PAIR), 'unexpected comparison')
    missed = []
    for i, n in ((0, 1024), (3, 4096)):
        a = metrics(control[i:i + 3], n)
        b = metrics(trial[i:i + 3], n)
        if not screen and b[0] > a[0] * (0.95 if tag == PAIR else 1):
            missed.append((n, 'cold'))
        if (b[1] <= a[1] if screen else b[1] < 1.02 * a[1]):
            missed.append((n, 'decode'))
        if b[2] >= a[2]:
            missed.append((n, 'first'))
        if b[3] >= a[3]:
            missed.append((n, 'median'))
    return missed


def inspect(path):
    def dump(*opts):
        return subprocess.run(['cuobjdump', *opts, path], check=True,
                              capture_output=True, text=True).stdout

    (symbol, *usage), = re.findall(
        r' Function (\w+ProjectHcFeed\w+):\n  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',
        dump('--dump-resource-usage'))
    sass = dump('--dump-sass', '--function', symbol)
    marker = 'Function : ' + symbol + '\n'
    require(sass.count(marker) == 1, 'one HC kernel')
    chunk = sass.split(marker)[1].split('Function : ')[0]
    ops = [m[1].strip() for m in re.finditer(r'/\*[0-9a-f]{4,6}\*/\s+([^;\n]+) ;', chunk)]
    counts = Counter(re.sub(r'^@!?U?P\w*\s+', '', i).split(' ')[0] for i in ops)
    return dict(binary=sha256(path.read_bytes()).hexdigest(), instructions=len(ops),
                opcodes=dict(counts), usage=list(map(int, usage)),
                digest=sha256('\n'.join(ops).encode()).hexdigest())


def resources(records):
    for stage, binary, prefetch in [('ordered35', STRICT['PROGRAM'], 0),
                                    ('leadup', SOURCES[HINT][2], 1),
                                    ('warmpair', SOURCES[PAIR][2], 1)]:
        record = records[stage]
        op = record['opcodes']
        require(record['binary'] == binary and record['usage'][1:] == [0, 11424, 0]
                and op.get('UBLKPF.L2', 0) == prefetch and op['FFMA'] == 256
                and op['BAR.SYNC.DEFER_BLOCKING'] == 1 and op['STG.E.U16'] == 1
                and sum(op.values()) == record['instructions'], 'HC machine code')
    require(records['leadup']['digest'] == records['warmpair']['digest'], 'changed hint body')


def correction(original, fixed):
    marker = rb'\nmarkers='
    require(original.count(marker) == 1 and original.replace(marker, b'\nmarkers=') == fixed,
            'driver changes beyond line break')
    try:
        compile(original, 'original', 'exec')
    except SyntaxError as error:
        require(error.msg == 'unexpected character after line continuation character',
                'unexpected driver error')
    else:
        raise ValueError('failure did not reproduce')
    compile(fixed, 'corrected', 'exec')


def radix_snapshot(captures):
    path = HERE.parent / 'qwen4-35b-20261229/ordered.json'
    record = json.loads(pinned(
        path, '222e8d77f7dd78cfc5a68ca32166835d1ed479da0b2704ee72f9dd3eb4b64474'))
    require(record['model'] == 'RadixArk/Qwen4-35B-A3B-NVFP4'
            and record['revision'] == 'b5e5f103d0413640b83981af5b9cb932fd0e6d53'
            and len(record['shards']) == 11 and record['captures'] == captures,
            'RadixArk snapshot or captured values')
    return record['shards']


def common_directory(commands):
    require(len(commands) == 8, 'missing weight provenance')
    paths = set()
    for argv in commands:
        require(len(argv) > 3 and argv[1:3] == ['serve', '--model-dir']
                and sum(k.split('=', 1)[0] == '--model-dir' for k in argv) == 1
                and Path(argv[3]).is_absolute(), 'unverifiable model directory')
        paths.add(argv[3])
    require(len(paths) == 1, 'different RadixArk directories')
    return Path(paths.pop())


def local_weights(root, directories, captures):
    # Reuse the verified shard hashes. Check continuity on the original host
    # without claiming that each HTTP launch hashed all resident weights.
    model = common_directory([json.loads((base / 'server-command.json').read_bytes())['argv']
                              for base in directories])
    snapshot = radix_snapshot(captures)
    base = root.parent / 'q4-35b-20261229'
    log = base / 'radix.check'
    names = sorted(snapshot)
    require((base / 'radix.sha256').read_text().splitlines() ==
            [f'{snapshot[k]}  {k}' for k in names]
            and log.read_text().splitlines() == [f'{k}: OK' for k in names], 'shard checks')
    checked = log.stat().st_mtime_ns
    require(all((base / 'server-command.json').stat().st_mtime_ns > checked
                for base in directories), 'launch chronology')
    for name in names:
        shard = model / name
        require(shard.is_file() and not shard.is_symlink()
                and shard.stat().st_ctime_ns < checked, 'shard metadata changed')


def programs(root):
    for label in ('ordered35', 'leadup', 'warmpair'):
        actual = inspect(root / (label + '-program') / 'q4t')
        require(actual == read('resources')[label], label + ' SASS')
    directories = [root / key / '.q4t-work' / ('pilot-' + key) / 'http'
                   for key in ('ordered35', 'cost35')]
    for tag in (*SOURCES, AUDIT, 'small', 'long', 'performance'):
        trial = 'leadup' if tag == HINT else 'warmpair'
        work = root / trial / '.q4t-work'
        base = work / tag / 'http' if tag in (*SOURCES, AUDIT) else work / MATRIX / tag
        directories.append(base)
        data, modes = read(tag), read(tag + '-modes')
        pinned(base / 'results.json', data['results_sha256'])
        lines = pinned(base / 'server.log', data['server_log_sha256']).decode().splitlines()
        require(all(sum(key in line for line in lines) == count
                    for key, count in modes['counts'].items())
                and [s for s in lines if 'server_destroyed' in s] == modes['destroyed']
                and [s for s in lines if s.startswith('[hc-up]')] == modes['up']
                and [s for s in lines if s.startswith('[hc-up-check]')] == modes['up_check']
                and int((base / 'server.pid').read_text()) == modes['pid'],
                tag + ' modes or final quota')
    path = root / 'warmpair/.q4t-work' / NATURAL
    data = read('natural')
    server = data.pop('server')
    pinned(path / 'server.log', server['server_log'])
    require(json.loads((path / 'receipt.json').read_bytes()) == server and
            json.loads((path / 'speeds.json').read_bytes()) == data, 'natural receipts')
    pinned(root / 'cost35-program/q4t', COST['PROGRAM'])
    n = read(NUMERIC)
    local_weights(root, directories, n['captures'])
    for filename, key in (('q4t_text_capture', 'binary'), ('q4t_capture_expanded', 'expanded'),
                          ('q4t_capture_expanded.cpp', 'capture_source'),
                          ('q4t_text_contracts', 'contracts'), ('score', 'score_program'),
                          ('compare', 'scan_program')):
        pinned(root / 'warmpair-program' / filename, n[key])
    for name, digest in n['captures'].items():
        pinned(root / 'warmpair/.q4t-work' / NUMERIC / 'native' / name, digest)
    failure = read('parse-failure')
    correction(pinned(root / 'warmpair-before-numeric/verify-warmpair.py', failure['original']),
               pinned(root / 'verify-warmpair.py', failure['fixed']))


def expected_command(tag, port):
    require(tag in SOURCES, 'stage')
    args = COST['expected_command'](COST['PILOT'], port)
    return [x.replace('cost35', tag.removeprefix('pilot-')) for x in args
            if tag != HINT or x != 'Q4T_STUDY_GDN_PAIR=1']


AUDIT = 'audit-warmpair'
NUMERIC = 'numeric-warmpair'
MATRIX = 'warmpair-validation'
NATURAL = 'warmpair-natural'
TIERS = [1024, 4096, 8192, 45056, 204800]


def stage_command(tag, port):
    if tag in SOURCES:
        return expected_command(tag, port)
    require(tag in (AUDIT, NUMERIC, MATRIX, NATURAL), 'stage')
    args = SPAN['expected_command'](tag.replace('warmpair', 'span35'), port)
    return [arg.replace('span35', 'warmpair').replace(SPAN['PROGRAM'], SOURCES[PAIR][2])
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
    if tag == NATURAL:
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


def hc_audit(lines):
    require(lines == ['[hc-up-check] rows=4074 diff=0 nonfinite=0'] * 80,
            'HC up coverage or mismatch')
    return len(lines) * 4074 * 8192


def check_model(tag, data, meta):
    hint, audit = tag == HINT, tag == AUDIT
    ref = HINT if hint else PAIR
    source, workspace, binary = SOURCES[ref]
    HC['ordinary'](meta['lines'], data['server']['argv'])
    COST['ordinary'](meta['counts'])
    (line,) = meta['destroyed']
    clean_exit(data['quota'], line)
    if hint:
        require(not any(meta[k] for k in ('study', 'single', 'single_check', 'audit',
                                         'up', 'up_check')), 'unexpected screening')
    else:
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
    env = {} if tag == HINT else {SPAN['FLAG']: 'check' if audit else '1'}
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


def pilots():
    strict = STRICT['read'](STRICT['PILOT'])['rows']
    screen = COST['read'](COST['PILOT'])['rows']
    prior = COST['read'](COST['TEST'] + '-lease')['finished']['monotonic']
    seen = set()
    seq = [(STRICT['PILOT'], strict), (COST['PILOT'], screen)]
    for _, rows in seq:
        COST['READ']['STORE']['record_ids'](rows, seen, 6)
    for tag in (HINT, PAIR, AUDIT):
        data, group, port = compare_http(tag, seen)
        prior, endpoint = lease(tag, prior, 300 if tag == AUDIT else 520, [group])
        require(port == endpoint, 'port')
        if tag != AUDIT:
            seq.append((tag, data['rows']))
    lines = (HERE / 'fragments.txt').read_text().splitlines()
    require(lines[:4] == (COST['HERE'] / 'fragments.txt').read_text().splitlines()[:4],
            'tokenizer')
    SPAN['PREVIOUS']['check_fragments'](lines[4:], seq)
    ordered, combined = seq[2][1], seq[3][1]
    failed = verdict(strict, ordered, HINT)
    require(failed == [(1024, 'cold'), (4096, 'cold'), (4096, 'decode')], 'hint decision')
    require(not verdict(strict, combined, PAIR) and not verdict(screen, combined, PAIR, True),
            'combination gates')
    for tag, items in seq:
        print(tag, [metrics(items[i:i+3], n) for i, n in ((0, 1024), (3, 4096))])
    audit = read(AUDIT + '-modes')
    total, counts, diff, bad, spot = SPAN['PREVIOUS']['verify_audit'](audit['audit'])
    single = SPAN['check_single'](audit['single_check'])
    require(total == 1501839360 and (diff, bad, spot) == (0, 0, 6)
            and counts == {8192: 96493422, 4096: 24901132}
            and single == {8192: 25083104, 1024: 15305618}
            and total + 500613120 + hc_audit(audit['up_check']) == 4672389120
            and all(audit[k] == SPAN['read'](SPAN['AUDIT'] + '-modes')[k]
                    for k in ('audit', 'single_check')), 'strict input coverage')
    print('190 projections, 4672389120 BF16 values on the strict trajectory')
    return prior, seen


def numeric(after):
    error = read('parse-failure')
    a = read(NUMERIC)
    radix_snapshot(a['captures'])
    start, stop = error['window']
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and error['status'] == stop['status'] == 'COMMAND_FAILED' and error['exit'] == 1
            and error['error'] == 'unexpected character after line continuation character'
            and len(error['samples']) == 3 and start['pid'] == stop['pid']
            and all(s['status'] == 'OK' and s['pids'] == []
                    and start['monotonic'] < s['monotonic'] < stop['monotonic']
                    for s in error['samples']) and after < start['monotonic'] < stop['monotonic']
            and error['original'] != error['fixed'] == a['driver'], 'driver correction')
    finish, _ = lease(NUMERIC, stop['monotonic'], 890)
    require(finish - start['monotonic'] <= 900, 'numeric total limit')
    ref = STRICT['read'](STRICT['NUMERIC'])
    for k in ('conv', 'scan_source', 'mix_source', 'reference_script', 'hc', 'gdn', 'captures',
              'comparison', 'storage', 'score', 'score_source', 'views'):
        require(a[k] == ref[k], k)
    require(a['binary'] == '0d132734992840f66bd43350f28ad9c1dfed81c604414f9ac3402ff16c3bad07'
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
    return finish, failed


def natural(end, seen):
    # Same original client prompts. Take all reference times from the
    # independent, non-speculative series.
    ref = COST['READ']
    staging = ref['STAGING']
    ref['PREV']['check_references'](lambda name: (HERE.parent / name).read_bytes())
    before, after = STRICT['read']('natural'), read('natural')
    lease(NATURAL, end, 900)
    for data, binary in ((before, STRICT['PROGRAM']), (after, SOURCES[PAIR][2])):
        rules = staging['HC']['rules']()
        rules.OLD['RUNNER'] = ref['PROGRAM'].OLD['RUNNER']
        rules.PROGRAM['expert'] = binary
        rules.reference_report(data)
        ref['PREV']['PRIOR']['natural_cache'](data, seen)
    staging['HC']['same_responses'](before['rows'], after['rows'])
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
    clean_exit(server['quota'], line)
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
    require(len(seen) == 81 and misses == NATURAL_MISSES, 'ordinary decision')
    print('natural protections', misses, 'vs ordinary vLLM', matched)


NATURAL_MISSES = []
FIVE_MISSES = []


def verify():
    for folder, digest in ((SPAN['HERE'], SPAN['MANIFEST']), (STRICT['HERE'], STRICT['MANIFEST']),
                           (COST['HERE'], COST['MANIFEST']), (HERE, MANIFEST)):
        entries = HC['PREV']['manifest'](folder, digest)
        other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
        require({f.name for f in folder.iterdir()} - other == entries.keys(), 'receipt scope')
        for name, checksum in entries.items():
            pinned(folder / name, checksum)
    ranges()
    resources(read('resources'))
    end, seen = pilots()
    end, failed = matrix(numeric(end), seen)
    require(len(seen) == 51 and failed == FIVE_MISSES, 'five-tier decision')
    natural(end, seen)
    print('ordinary HC verdict verified', failed)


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
