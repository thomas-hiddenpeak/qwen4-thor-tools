"""Replay combined ordinary GDN inference and its strict 4K comparison."""

import argparse
import json
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
CONV = runpy.run_path(str(HERE.parent / 'qwen4-35b-conv-window-20270101/verify.py'))
HC, PRIOR, require, pinned = (CONV[k] for k in ('HC', 'PRIOR', 'require', 'pinned'))
BASE, GDN, READ = HC['BASE'], HC['GDN'], HC['READ']
COMPACT, RUN, TILES, TIERS = (HC[k] for k in ('COMPACT', 'RUN', 'TILES', 'TIERS'))
PARENT = 'c036099e2605e2afbc0df1ce2dee81342b91bcfe'
SOURCE = 'ec044d0ba0ff55a857ca2d1c20e84bd7921f721a'
WORKSPACE = '2c6bb43e2ceff198d6df35eeebb2998602fb322b'
PROGRAM = '6c4277c31e222a31dd29efeb1a18a41f072942e3396a3d6971e54ef91a922316'
SCREEN = '32dd70e840ce2e6da3079b09473cdeecb8877f76'
PILOT, AUDIT = 'pilot-pairfeed', 'audit-pairfeed'
STUDY = '[study] gdn_pair=1 k=2048 qkv=8192 z=4096 tile=128x128 sample=16'
FLAG = 'Q4T_STUDY_GDN_PAIR'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(root):
    CONV['check_sources'](root)

    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args], text=True).strip()

    def rev(spec):
        return git('rev-parse', '--verify', spec)

    check = 'src/model/gdn_pair_check.cuh'
    screen = 'src/model/gdn_pair_screen.cuh'
    require(rev(SOURCE + '^') == PARENT and rev(SOURCE + ':src') ==
            '11c60ccd211fac0fa8cdca7ddf40dd3ba480b411' and
            rev(SOURCE + ':' + screen) == rev(SCREEN + ':' + screen),
            'study or paired screen source')
    targets = ['src', 'include', 'tools/verify', 'cmake', 'CMakeLists.txt']
    require(not git('diff', '--name-only', CONV['PARENT'], PARENT, '--', *targets),
            'changed control sources')
    changes = git('diff', '--name-only', CONV['SOURCE'], SOURCE, '--', *targets)
    require(changes.splitlines() == [check, screen, 'src/model/linear_attention.cu'],
            'scope beyond paired study')


def expected_command(tag, port):
    alias = PILOT if tag == AUDIT else tag
    cmd = PRIOR['expected_command'](alias.replace('pairfeed', 'viewall'), port)
    cmd = [s.replace('viewall', 'pairfeed').replace(PRIOR['CAPS']['viewall'][2], PROGRAM)
           for s in cmd]
    if tag == AUDIT:
        cmd = [s.replace(PILOT, AUDIT) for s in cmd]
        cmd[cmd.index('--perf-lengths') + 1] = '4096'
        cmd[cmd.index('--perf-repeats') + 1] = '1'
    cmd.insert(4, FLAG + ('=check' if tag == AUDIT else '=1'))
    return cmd


def pilot_decision(before, after):
    gains, misses = COMPACT['decision'](before, after)
    for n in (1024, 4096):
        a, b = ([row['ttft'] for row in rows if row['length'] == n]
                for rows in (before, after))
        cold = median if n == 1024 else lambda x: x[0]
        if cold(b) > .95 * cold(a):
            misses.append((n, 'cold reduction'))
    return gains, misses


def check_study(meta, diagnostic):
    require(meta['study'] == [STUDY] and bool(meta['audit']) == diagnostic,
            'wrong mode or diagnostics mixed into timing')


def check_model(data, meta, count, *, audit=False):
    HC['ordinary'](meta['lines'], data['server']['argv'])
    check_study(meta, audit)
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and data['runner'] == HC['RUNNER']
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['build_cache'] == PRIOR['BUILD'] and data['evalscope'] == '1.12.0'
            and meta['storage'] == PRIOR['read']('pilot-viewbase-modes')['storage']
            and meta['views'] == [PRIOR['marker']('viewall')] * count
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'candidate identity and serving mode')
    COMPACT['capacity'](data)


NUMERIC, MATRIX = 'numeric-pairfeed', 'pairfeed-validation'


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
        require(CONV['windows'](n) == (n - 3, n - 2, n - 1), 'tail state')
    seen = set()
    before, server, endpoint = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    _, port = PRIOR['lease']('pilot-viewbase', 0, 520, [server])
    require(port == endpoint, 'control port')
    COMPACT['capacity'](before)
    names = HC['PREV']['manifest'](CONV['HERE'], CONV['MANIFEST'])
    name = 'conv8-validation-lease.json'
    finish = json.loads(pinned(CONV['HERE'] / name, names[name]))['finished']['monotonic']
    tag = PILOT
    after, meta = read(tag), read(tag + '-modes')
    check_model(after, meta, 6)
    require(all(before[k] == after[k] for k in
                ('build_cache', 'evalscope', 'plan', 'exit', 'reservation', 'capacity'))
            and BASE['ARENA']['peak'](before, after) <= 0, 'schedule or capacity')
    args = before['server']['argv'][:]
    port = args[5] = after['server']['argv'][5]
    require(after['server'] == dict(before['server'], argv=args,
                                    effective_q4t_environment={FLAG: '1'})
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
    gains, failed = pilot_decision(before['rows'], rows)
    print(tag, gains, failed)
    require(len(seen) == 12, 'pilot identities')
    return finish, seen, failed


def audit_rows(lines):
    """Cover every GDN layer, both matrices, and the prior missed QKV lane."""
    layers = [i for i in range(40) if i % 4 != 3]
    require(len(lines) == 2 * len(layers), 'audit coverage')
    counts = {8192: 0, 4096: 0}
    different = bad = compared = 0
    witness = None
    shape = re.compile(
        r'\[gdn-pair-check\] layer=(\d+) rows=(\d+) cols=(\d+) selected=(\d+) '
        r'diff=(\d+) selected_diff=(\d+) nonfinite=(\d+) first=(-?\d+) witness=(\d+)')
    for i, line in enumerate(lines):
        match = shape.fullmatch(line)
        require(match is not None, 'audit field')
        layer, rows, cols, selected, diff, marked, invalid, first, spot = (
            int(x) for x in match.groups())
        require((layer, rows, cols) == (layers[i // 2], 4074, (8192, 4096)[i % 2]),
                'audit layout')
        total = rows * cols
        require(0 < selected < total and 0 <= marked <= min(selected, diff)
                and diff - marked <= total - selected and invalid <= total
                and (first == -1 if not diff else 0 <= first <= total - diff),
                'audit counts')
        if cols == 8192:
            changed = marked if spot & 2 else diff - marked
            require(4 <= spot <= 7 and (not (spot & 1) or changed > 0),
                    'observed QKV coordinate')
            if layer == 30:
                witness = spot
        else:
            require(spot == 0, 'unexpected witness')
        counts[cols] += selected
        compared += total
        different += diff
        bad += invalid
    require(compared == 1501839360 and witness is not None, 'comparison coverage')
    return compared, counts, different, bad, witness


def verify_audit(lines):
    total, counts, diff, bad, spot = audit_rows(lines)
    require((diff, bad, spot) == (0, 0, 6), 'strict comparison or prior witness')
    return total, counts, diff, bad, spot


def audit(previous, seen):
    old_path = HERE.parent / 'qwen4-35b-rounding-20261231'
    old = json.loads((old_path / 'strict-4k.json').read_bytes())['rows'][0]
    prior = (old_path / 'observe.txt').read_text().splitlines()
    require('[gdn-observe] 30 4074 8192 35209 936280 1 1693439 0 3034860 0 26545312 0'
            in prior and divmod(26545312, 8192) == (3240, 3232), 'prior missed coordinate')
    base = read(PILOT)
    data, meta = read(AUDIT), read(AUDIT + '-modes')
    check_model(data, meta, 1, audit=True)
    options = base['server']['argv'][:]
    port = options[5] = data['server']['argv'][5]
    plan = dict(base['plan'], lengths=[4096], repeats=1,
                requests=[dict(base['plan']['requests'][1], repeats=1)])
    require(data['plan'] == plan and data['exit'] == dict(base['exit'], completed=1)
            and all(data[k] == base[k] for k in
                    ('build_cache', 'evalscope', 'capacity', 'reservation'))
            and BASE['ARENA']['peak'](base, data) <= 0, 'diagnostic resources')
    require(data['server'] == dict(base['server'], argv=options,
                                   effective_q4t_environment={'Q4T_STUDY_GDN_PAIR': 'check'}),
            'diagnostic flag')
    rows = data['rows']
    TILES['check_streams'](rows)
    READ['STORE']['record_ids'](rows, seen, 1)
    RUN.OLD['performance'](rows, [4096], 1)
    RUN.OLD['cache_paths'](rows, quality=False)
    control = PRIOR['read']('pilot-viewbase')['rows'][3]
    require(all(rows[0][k] == old[k] == control[k] for k in
                ('prompt_sha256', 'output_sha256', 'actual_input', 'actual_output', 'finish')),
            'strict 4K prompt or answer')
    finish, endpoint = lease(AUDIT, previous, 300, [(meta['pid'], rows)])
    require(port == endpoint, 'audit port')
    total, counts, diff, bad, spot = verify_audit(meta['audit'])
    print('Strict 4K', total, counts, 'different', diff, 'nonfinite', bad, 'witness', spot)
    return finish, (diff, bad, spot)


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
    require(data['server'] == dict(base['server'], argv=args, effective_q4t_environment={FLAG: '1'})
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


def check_fragments(lines, records):
    """Compare reported SSE byte-rank digests. Raw databases stay local."""
    rows = [(name, i, r) for name, items in records for i, r in enumerate(items)]
    require(len(lines) == len(rows), 'fragment count')
    per_length = {}
    for record, (tag, index, row) in zip(lines, rows, strict=True):
        fields = record.split()
        require(len(fields) == 7 and fields[:-1] == [
            tag, str(index), str(row['length']), row['response_id'], row['output_sha256'], '256']
            and re.fullmatch('[a-f0-9]{64}', fields[-1]) and row['actual_output'] == 256
            and row['finish'] == ['length'], 'fragment record')
        sample = row['prompt_sha256'], row['output_sha256'], fields[-1]
        require(per_length.setdefault(row['length'], sample) == sample,
                'fragment rank or content mismatch')
    return per_length


def fragments():
    lines = (HERE / 'fragments.txt').read_text().splitlines()
    require(lines[:4] == [
        'matched byte ranks 248044 reserved 33',
        'tokenizer-compat/tokenizer.json '
        'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e',
        'tokenizer-compat/vocab.json '
        'af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42',
        'tiktoken.model 0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315'],
        'tokenizer files')
    data = [(tag, PRIOR['read'](tag)['rows']) for tag in ('pilot-viewbase', 'control')]
    data.extend((tag, read(tag)['rows']) for tag in (PILOT, AUDIT, 'performance'))
    samples = check_fragments(lines[4:], data)
    require(len(lines) == 47 and set(samples) == set(TIERS), 'fragment coverage')
    print('43 client records with matching per-tier fragment ranks')


def weight_bytes(groups_with_tail):
    """Selected weights once per ordinary step, after all 30 views exist."""
    gdn = 30 * 2048 * (8192 + 4096)
    groups = gdn // 256
    require(0 <= groups_with_tail <= groups // 16, 'GDN overflow')
    stored = groups * (384 + 4) + 128 * groups_with_tail
    # Include output projections, full attention, HC, shared experts,
    # router, 8 active experts per layer with scales and full vocabulary.
    projections = 30 * 2048 * 4096 + 10 * 2048 * (8192 + 2 * 512 + 4096)
    hc = 40 * 2 * 2 * 8192 * 256
    shared = 40 * 3 * 2048 * 512
    router = 40 * 2048 * 256
    experts = 40 * 8 * 3 * 2048 * 512 // 16 * 9
    return stored + 2 * (projections + hc + shared + router) + experts + 786929152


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
    require(weight_bytes(68565) == 4519460992 and
            a['storage'][0].startswith('[35b] stored_vocab rows=248320 bytes=786929152 '),
            'selected weight budget')
    require(len(a['captures']) == 45 and a['gdn']['cases'] == 36
            and a['gdn']['mismatches'] == a['gdn']['nonfinite'] == 0, 'captures or scan')
    require(a['conv'] == 'conv35=pass cases=16 splits=6 outputs=427311104 states=540672 '
            'guard=32', 'device convolution, state and guards')
    pinned(CONV['HERE'] / 'compare.cu.in', a['scan_source'])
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
    pinned(root / 'pairfeed-program/q4t', PROGRAM)
    pinned(root / 'viewbase-program/q4t', PRIOR['CAPS']['viewbase'][2])
    pinned(root / 'full-pairfeed.py', 'a43d0055c07ddfebfcc3c1d5ea491cf2cf1a62d3f219f77a9282db4aebc6dcf6')
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('q4t_text_contracts', 'contracts'), ('compare.cu', 'scan_source'),
                      ('compare', 'scan_program'), ('score', 'score_program')]:
        pinned(root / 'pairfeed-program' / name, numeric_run[key])
    pinned(root / 'verify-pairfeed.py', numeric_run['driver'])
    pinned(root / 'pairfeed-required.out',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    print('Retained programs verified')


MANIFEST = '4903d6d2afb83435e2711b624cf3b6cc485f86fc6613921e766de9aa9aa305ff'
FIVE_MISSES = [(4096, 'uncached first token'),
               (4096, 'first total')]


def verify():
    names = HC['PREV']['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    fragments()
    finish, seen, failed = pilot()
    require(not failed, 'pilot')
    finish, result = audit(finish, seen)
    require(len(seen) == 13 and result == (0, 0, 6), 'strict comparison or prior witness')
    end, failed = validation(numeric(finish), seen)
    require(len(seen) == 54 and failed == FIVE_MISSES, 'five-tier decision')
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
