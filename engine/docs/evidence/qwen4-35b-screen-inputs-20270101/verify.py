"""Check the ordinary 35B QSA and shared expert projection experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / 'qwen4-35b-bf16-prefix-20270101/verify.py'))
PAIR = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-pair-20270101/verify.py'))
BASE, GDN, READ, HC = (OLD[k] for k in ('BASE', 'GDN', 'READ', 'HC'))
require, pinned = OLD['require'], OLD['pinned']
BASELINE, COMPACT, RUN, TILES, TIERS = (OLD[k] for k in (
    'BASELINE', 'COMPACT', 'RUN', 'TILES', 'TIERS'))
PRIOR, PREVIOUS, FLAG = (OLD[k] for k in ('PRIOR', 'PREVIOUS', 'FLAG'))
records, size_miss, dimensions = (OLD[k] for k in ('records', 'size_miss', 'dimensions'))

PARENT = '35b8a326f8e5281dbde20786fb456ffccb08d28f'
SOURCE = 'af01fa66d69e9d55d23be6f4c1a13d1432cfb780'
WORKSPACE = '2b2c9b0c89a97e95dc904ad93aad511de41723f9'
PROGRAM = '4a9ba05d6d597731b36a8fbaf998422b79e3fc003ed233ca766d80b4c3216832'
PROBE = 'df114767e532ade24f2dbaef14bbc795c35aab767510a96bcfb27dcbe892e533'
PILOT, TEST = 'pilot-span35', 'probe-span35'
AUDIT, NATURAL = 'audit-span35', 'span35-natural'
PANELS = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-panels-20270101/verify.py'))


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def expected_command(tag, port):
    if tag == TEST:
        command = PAIR['expected_command'](PAIR['TEST'], port)
        return [a.replace('twinproj', 'span35') for a in command]
    command = OLD['expected_command'](tag.replace('span35', 'bfstore'), port)
    return [s.replace('bfstore', 'span35').replace(OLD['PROGRAM'], PROGRAM) for s in command]


def check_sources(repo):
    OLD['check_sources'](repo)

    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

    affected = ['include/q4t/model/ordered_projection.h', 'src/model/full_attention.cu',
                'src/model/gdn_pair_check.cuh', 'src/model/gdn_pair_screen.cuh',
                'src/model/linear_attention.cu', 'src/model/moe.cu']
    targets = ['src', 'include', 'cmake', 'CMakeLists.txt', 'tools/verify']
    require(git('rev-parse', SOURCE + '^') == PARENT
            and git('rev-parse', SOURCE + ':src') == 'd560d2c819cec1fa424e3a2419ec06b5f9b34935'
            and git('rev-parse', SOURCE + ':include') == '186b5a4bfc801112475493b577066fe28ceb4803'
            and git('diff', '--name-only', OLD['SOURCE'], SOURCE,
                    '--', *targets).splitlines() == affected
            and not git('diff', '--name-only', OLD['PARENT'], PARENT, '--', *targets),
            'source history or runtime scope')


def single_modes(meta, audit=False):
    require(sorted(meta['single']) == [
        f'[single-screen] k=2048 width={width} tile=128x128' for width in (1024, 8192)
    ] and bool(meta['single_check']) == audit, 'single modes or unexpected audit')


def check_single(lines):
    """Check the strict trajectory in layer order, including every QSA projection."""
    expected = [(layer, width) for layer in range(40)
                for width in ([8192, 1024] if layer % 4 == 3 else [1024])]
    selected = {8192: 0, 1024: 0}
    total = 0
    for (layer, width), line in zip(expected, lines, strict=True):
        pattern = (rf'\[single-check\] layer={layer} rows=4074 cols={width} '
                   r'selected=(\d+) diff=0 selected_diff=0 nonfinite=0 first=-1')
        match = re.fullmatch(pattern, line)
        require(match and 0 < int(match[1]) < width * 4074, '4K single projection')
        selected[width] += int(match[1])
        total += width * 4074
    require(total == 500613120, '50 single matrices')
    return selected


def check_previous(after):
    """Preserve the previous research identity and its independent HTTP comparison."""
    _, seen, failed = OLD['pilot']()
    require(not failed and len(seen) == 12, 'previous research pilot')
    before = OLD['read'](OLD['PILOT'])
    meta = OLD['read'](OLD['PILOT'] + '-modes')
    argv = before['server']['argv'][:]
    argv[5] = after['server']['argv'][5]
    require(after['server'] == dict(before['server'], argv=argv)
            and all(before[key] == after[key] for key in
                    ('build_cache', 'evalscope', 'plan', 'capacity', 'reservation', 'exit'))
            and BASE['ARENA']['peak'](before, after) <= 0, 'incremental comparison schedule')
    require(not seen.intersection(r['response_id'] for r in after['rows']),
            'reused response IDs')
    for x, y in zip(before['rows'], after['rows'], strict=True):
        require(all(x[k] == y[k] for k in ('length', 'actual_input', 'actual_output',
                                           'finish', 'prompt_sha256', 'output_sha256')),
                'content or prompt mismatch')
    require(records(meta, before['rows']) ==
            records(read(PILOT + '-modes'), after['rows']), '4K snapshot layout')
    misses = PANELS['incremental'](before['rows'], after['rows'])
    require(not misses, 'incremental cold or first-request stop condition')


def check_model(data, meta, count, *, audit=False):
    single_modes(meta, audit)
    HC['ordinary'](meta['lines'], data['server']['argv'])
    PREVIOUS['check_study'](meta, audit)
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and data['runner'] == HC['RUNNER']
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['build_cache'] == PRIOR['BUILD'] and data['evalscope'] == '1.12.0'
            and meta['storage'] == PRIOR['read']('pilot-viewbase-modes')['storage']
            and meta['views'] == [PRIOR['marker']('viewall')] * count
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'candidate identity and serving mode')
    COMPACT['capacity'](data)


NUMERIC, MATRIX = 'numeric-span35', 'span35-validation'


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
    if tag == NATURAL:
        GDN['ordered_pids'](samples, lo, hi, [read('natural-modes')['server_pid']])
        READ['B']['natural_window'](read('natural')['rows'], window)
    elif tag == TEST:
        child = read(tag)['child']
        require(not servers and child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] < hi and child['child_pid'] > 0
                and all(s['monotonic'] >= child['monotonic'] for s in samples if s['pids']),
                'probe child')
        GDN['ordered_pids'](samples, lo, hi, [child['child_pid']])
    elif servers:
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
        require(PREVIOUS['CONV']['windows'](n) == (n - 3, n - 2, n - 1), 'tail state')
    seen = set()
    before, server, endpoint = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    _, port = PRIOR['lease']('pilot-viewbase', 0, 520, [server])
    require(port == endpoint, 'control port')
    COMPACT['capacity'](before)
    names = HC['PREV']['manifest'](PANELS['HERE'], PANELS['MANIFEST'])
    name = 'probe-panel35-lease.json'
    finish = json.loads(pinned(PANELS['HERE'] / name, names[name]))['finished']['monotonic']
    tag = PILOT
    after, meta = read(tag), read(tag + '-modes')
    check_model(after, meta, 6)
    check_previous(after)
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
    require(not meta['early'], 'unexpected prior KV blocks')
    stored = records(meta, rows)
    gains, failed = BASELINE['pilot_decision'](before['rows'], rows)
    if size_miss(stored, 4074, 92):
        failed.append((4096, 'physical bytes'))
    print(tag, gains, failed)
    require(len(seen) == 12, 'pilot identities')
    return probe(finish), seen, failed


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
    require(not meta['early'], 'unexpected prior KV blocks')
    require(records(meta, rows) == records(read(PILOT + '-modes'), base['rows']),
            'diagnostic storage path')
    total, counts, diff, bad, spot = PREVIOUS['verify_audit'](meta['audit'])
    selected = check_single(meta['single_check'])
    require(total == 1501839360 and meta['audit'] == OLD['read'](OLD['AUDIT'] + '-modes')['audit'],
            'GDN control projection replay')
    print('Single projections, 500613120 ordered outputs. Repairs', selected)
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
    physical = records(meta, rows)
    print(tag, 'actual aligned bytes by prefix', physical)
    require(not (meta['layer_save'] or meta['preallocated']), 'prefix mode')
    PRIOR['check_early_write'](meta['early'], rows, tag)
    return data, (meta['pid'], rows), port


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
    samples = PREVIOUS['check_fragments'](lines[4:], data)
    require(len(lines) == 47 and set(samples) == set(TIERS), 'fragment coverage')
    print('43 client records with matching per-tier fragment ranks')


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
    require(PREVIOUS['weight_bytes'](68565) == 4519460992 and
            a['storage'][0].startswith('[35b] stored_vocab rows=248320 bytes=786929152 '),
            'selected weight budget')
    require(len(a['captures']) == 45 and a['gdn']['cases'] == 36
            and a['gdn']['mismatches'] == a['gdn']['nonfinite'] == 0, 'captures or scan')
    require(a['conv'] == 'conv35=pass cases=16 splits=6 outputs=427311104 states=540672 '
            'guard=32', 'device convolution, state and guards')
    pinned(PREVIOUS['CONV']['HERE'] / 'compare.cu.in', a['scan_source'])
    cpu = a['comparison']
    require(cpu['native_first'] == cpu['first'] == 11751
            and cpu['native_second'] == cpu['second'] == 13
            and all(0 <= cpu[k] <= .15 for k in ('logits_l2', 'decode_l2')), 'CPU comparison')
    READ['PARENT']['check_scores'](a['score'])
    pinned(PRIOR['HERE'] / 'score.cu.in', a['score_source'])
    pinned(HERE / 'score.cu.in', a['score_source'])
    pinned(HERE / 'contracts.txt',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    require(a['capture'][0] == 'ordered_projection=pass cases=24'
            and a['hc'] == 'hc_comparison=pass lanes=54876160', 'ordered HC outputs')
    print(a['conv'])
    print('45 captures, two greedy steps, 42 full logit comparisons, 61 contracts')
    return finish


def validation(after, seen):
    batches, servers, ports = {}, [], []
    for tag in ('small', 'long', 'performance'):
        data, server, port = http(tag, seen)
        batches[tag] = data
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
    b = batches['performance']
    require(all(a[k] == b[k] for k in ('plan', 'capacity', 'reservation', 'exit'))
            and BASE['ARENA']['peak'](a, b) <= 0, 'paired resources')
    before, current = a['rows'], b['rows']
    gains, failed = PRIOR['decide'](before, current, TIERS)
    physical = records(read('performance-modes'), current)
    if size_miss(physical, 45049, 85):
        failed.append((45056, 'physical bytes'))
    # Reuse the exact 200K restore path checks. The separate 10% read
    # improvement target in that storage study is specific to its I/O change.
    reads = READ['check_hits'](before[-3:], current[-3:])
    print('11 retrievals, two ordinary 15-request matrices. 200K restores (ms)', reads['ms'])
    print('decode gains', gains, 'misses', failed)
    return finish, failed


def check_cases(cases):
    require(len(cases) == 30 and cases[:10] == PAIR['read'](PAIR['TEST'])['cases'],
            'previous GDN controls')
    total = PAIR['check_cases'](cases[:10])
    return total + single_cases(cases)


def single_cases(cases):
    total = 0
    for first, n in [(10, 8192), (20, 1024)]:
        for old, row in zip(cases[:10], cases[first:first + 10], strict=True):
            label, m = old['label'], old['m']
            tiles = (n // 128) * ((m + 127) // 128)
            require((row['label'], row['m']) == (label, m)
                    and row['k'] == 2048 and row['widths'] == [n, 0]
                    and row['guards'] is True
                    and row['scratch'] == ((n + m + 1) & ~1) * 4 + m * n // 8
                    and row['flags'] == row['trace'] == 0 and row['missed'] == [0, 0],
                    'single projection dimensions or correctness')
            raw, unused = row['raw']
            redo, empty = row['redo']
            require(0 < raw <= redo <= m * n and unused == empty == 0,
                    'single projection differences or work')
            multi, batches = row['multi'], row['batches']
            require(0 <= multi <= tiles and max(1, 2 * multi) <= batches <= tiles + 7 * multi,
                    'single repair queue')
            if label in ('signed', 'grouped', 'shifted', 'repeated'):
                require(raw == redo == m * n and multi == tiles and batches == tiles * 8,
                        'dense single repairs')
            total += m * n
        print(n, 'ordered comparisons', sum(row['m'] * n for row in cases[first:first + 10]))
    return total


def probe(finish):
    end, _ = lease(TEST, finish, 240)
    run = read(TEST)
    require(run['workspace'] == WORKSPACE and run['program'] == PROBE
            and check_cases(run['cases']) == 38578176, 'projection cases')
    print('30 probes, 38578176 ordered BF16 comparisons')
    return end


def programs(root):
    pinned(root / 'bfstore-program/q4t', OLD['PROGRAM'])
    pinned(root / 'span35-program/q4t', PROGRAM)
    pinned(root / 'span35-program/probe', PROBE)
    pinned(root / 'span35-probe.cu', sha256((HERE / 'probe.cu.in').read_bytes()).hexdigest())
    pinned(root / 'viewbase-program/q4t',
           'b610a3b466a40ab699de3ca33cec4d62850b91b83129d82af46afb89434cf715')
    pinned(root / 'full-span35.py',
           'fa5acd3bc5b7fe10922d90a460d33f2461d0d57131c9b524e228caef796a782f')
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('q4t_text_contracts', 'contracts'), ('compare.cu', 'scan_source'),
                      ('compare', 'scan_program'), ('score', 'score_program')]:
        pinned(root / 'span35-program' / name, numeric_run[key])
    pinned(root / 'verify-span35.py', numeric_run['driver'])
    pinned(root / 'span35-required.out',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    pinned(root / 'qwen4_reference_quad.py',
           '62d8719cee3bd4e5f978dcdb4a153ad9a0d83b9f00754090e2395e31f531e3b3')
    pinned(root / 'natural-span35.py',
           'f5876eb0e94f3420d1e0d9ce05f857510d020c7221bd43eb038d75584ceaa918')
    pinned(root / 'span35-stage-natural.py',
           '478e2acf2307df56099a981579dc1f8ce2a0519662d50607aca1c4a5c3764724')
    print('Retained programs verified')


def ordinary_deltas(before, after):
    """Report marginal latency separately from the gap to ordinary vLLM."""
    lengths = ('1024', '4096', '16384')
    require(set(before) == set(after) == set(lengths), 'ordinary input lengths')
    results = {}
    for n in lengths:
        a, b = before[n], after[n]
        require(all(a[key] == b[key] for key in ('previous_q4t', 'vllm_without_speculation')),
                'different strict or ordinary vLLM reference')
        current = b['candidate_q4t']

        def latency_ms(row):
            return row['first_s'] * 1000, 1000 / row['decode_tps'], row['elapsed_s'] * 1000

        def delta(reference):
            return tuple(x - y for x, y in zip(latency_ms(current), latency_ms(reference),
                                               strict=True))

        results[n] = (delta(a['candidate_q4t']), delta(b['vllm_without_speculation']))
    return results


def prior_activity():
    """Keep the previous profile separate from the new HTTP records."""
    folder = PANELS['HERE']
    names = HC['PREV']['manifest'](folder, PANELS['MANIFEST'])
    trace = json.loads(pinned(folder / 'timeline.json', names['timeline.json']))
    PANELS['validate_timeline'](trace)
    steady = trace['stages']['steady']
    kernels = {'Input[386,1,1]': 30, 'ProjectWide': 42, 'ProjectHcFeed': 80,
               'ProjectStored': 1}
    steps = len(trace['windows']) - 31
    require(steps == 225 and all(steady[k][0] == steps * n for k, n in kernels.items()),
            'previous profile coverage')
    print('Earlier diagnostic only, average activity ms per step',
          {k: steady[k][1] / steps / 1e6 for k in kernels})


def natural(previous, seen):
    # The old speculative archive supplies the client prompts. Only the
    # separate, pinned non-speculative vLLM run supplies reference times.
    staging = READ['STAGING']
    READ['PREV']['check_references'](lambda name: (HERE.parent / name).read_bytes())
    before, after = READ['read']('natural'), read('natural')
    manifest = HC['PREV']['manifest'](READ['HERE'], READ['MANIFEST'])
    pinned(READ['HERE'] / 'natural.json', manifest['natural.json'])
    lease(NATURAL, previous, 900)
    parent = staging['HC']['rules']()
    parent.OLD['RUNNER'] = READ['PROGRAM'].OLD['RUNNER']
    parent.PROGRAM['expert'] = READ['CANDIDATE'][2]
    parent.reference_report(before)
    candidate = staging['HC']['rules']()
    candidate.OLD['RUNNER'] = READ['PROGRAM'].OLD['RUNNER']
    candidate.PROGRAM['expert'] = PROGRAM
    candidate.reference_report(after)
    staging['HC']['same_responses'](before['rows'], after['rows'])
    staging['plain']()
    plain = staging['RUN'].read('plain')
    matched = staging['plain_summary'](plain, after)
    isolated = READ['PARENT']['ordinary_comparison'](before, after, plain)
    require(isolated == read('ordinary') and
            all(isolated[str(k)]['meets_reference'] == v for k, v in matched.items()),
            'ordinary vLLM comparison')
    info, server = read('natural-modes'), after['server']
    HC['ordinary'](info['lines'], server['options'])
    PREVIOUS['check_study'](info, False)
    single_modes(info)
    require(BASE['ARENA']['peak'](before['server'], server) <= 0
            and info['source'] == SOURCE and info['workspace'] == WORKSPACE
            and sorted(info['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and info['storage'] == read(PILOT + '-modes')['storage']
            and info['server_log_sha256'] == server['server_log']
            and info['views'] == [PRIOR['marker']('viewall')] * 15
            and not any(info[k] for k in ('early', 'layer_save', 'preallocated')),
            'natural server or peak')
    # Each input is unique. The ninth and tenth saves evict older entries.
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
        charges.append(dimensions(prefix)[0])
        require(int(save['disk_bytes']) >= sum(charges[-8:]), 'natural cache undercharged')
        records(dict(packed=[line], waves=info['waves'][i:i + 1]), [row])
    for data in (before, after):
        READ['PREV']['PRIOR']['natural_cache'](data, seen)
    misses = READ['PREV']['natural_gains'](before['q4t'], after['q4t'])
    prior_activity()
    print('Ordinary latency in ms (first token, step, total) vs previous and vs vLLM',
          ordinary_deltas(OLD['read']('ordinary'), isolated))
    print('Natural misses', misses, 'vs plain vLLM', matched)
    return misses


MANIFEST = 'd4b1ffaa05047b3b011115b147f0c40385a30aa8484c4556b6204f85bd468273'
FIVE_MISSES = []
NATURAL_MISSES = []


def verify():
    names = HC['PREV']['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    previous = HC['PREV']['manifest'](OLD['HERE'], OLD['MANIFEST'])
    for filename, digest in previous.items():
        if filename.startswith(('pilot-bfstore', 'cache-')) or filename in (
                'audit-bfstore-modes.json', 'performance.json', 'performance-modes.json',
                'ordinary.json', 'numeric-bfstore.json'):
            pinned(OLD['HERE'] / filename, digest)
    OLD['host']()
    fragments()
    finish, seen, failed = pilot()
    require(not failed, 'pilot')
    finish, result = audit(finish, seen)
    require(len(seen) == 13 and result == (0, 0, 6), 'strict comparison or prior witness')
    end, failed = validation(numeric(finish), seen)
    require(len(seen) == 54 and failed == FIVE_MISSES, 'five-tier decision')
    require(not failed, 'ineligible for ordinary cross-reference')
    misses = natural(end, seen)
    require(len(seen) == 84 and misses == NATURAL_MISSES, 'natural text decision')
    print('Local natural text protections', 'stop' if misses else 'passed')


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
