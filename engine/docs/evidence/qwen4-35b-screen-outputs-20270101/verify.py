"""Verify the isolated 4096-channel output study against two ordinary controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
SPAN = runpy.run_path(str(HERE.parent / 'qwen4-35b-screen-inputs-20270101/verify.py'))
BASE, GDN, READ, HC = (SPAN[k] for k in ('BASE', 'GDN', 'READ', 'HC'))
require, pinned = SPAN['require'], SPAN['pinned']
BASELINE, COMPACT, RUN, TILES = (SPAN[k] for k in (
    'BASELINE', 'COMPACT', 'RUN', 'TILES'))
PRIOR, PREVIOUS, FLAG = (SPAN[k] for k in ('PRIOR', 'PREVIOUS', 'FLAG'))
records, size_miss = SPAN['records'], SPAN['size_miss']

PARENT = '1ef10a23da030c5a1709442deb262ed0fb4815bc'
SOURCE = '37b641f90b306b7d780987c3437708170bcbcb16'
WORKSPACE = '5e022a93963c0e6aa7ac51c4270faa598d6683d3'
PROGRAM = 'e4fb1df9085a50b9680d024a5f552dc47dec6a09cd1672c7eef07feeeef913bf'
PROBE = '4ad316d9a596eaf81de7646581826297094835d8acf71372f8a60ab45534e9de'
PILOT, TEST, AUDIT = 'pilot-out35', 'probe-out35', 'audit-out35'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def expected_command(tag, port):
    args = SPAN['expected_command'](tag.replace('out35', 'span35'), port)
    return [a.replace('span35', 'out35').replace(SPAN['PROGRAM'], PROGRAM) for a in args]


def check_sources(repo):
    SPAN['check_sources'](repo)

    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

    affected = ['include/q4t/model/ordered_projection.h', 'src/model/full_attention.cu',
                'src/model/gdn_pair_check.cuh', 'src/model/gdn_pair_screen.cuh',
                'src/model/linear_attention.cu']
    targets = ['src', 'include', 'cmake', 'CMakeLists.txt', 'tools/verify']
    require(git('rev-parse', SOURCE + '^') == PARENT
            and git('rev-parse', SOURCE + ':src') == 'f045cffc7ba58ad84685d1dbc8af150ee744f644'
            and git('rev-parse', SOURCE + ':include') == '1921715461667947c5dfe4be540df72f959c1f03'
            and git('diff', '--name-only', SPAN['SOURCE'], SOURCE,
                    '--', *targets).splitlines() == affected
            and not git('diff', '--name-only', SPAN['PARENT'], PARENT, '--', *targets),
            'source history or runtime scope')


def check_modes(meta, audit=False):
    SPAN['single_modes'](meta, audit)
    require(meta['output'] == ['[output-screen] k=4096 width=2048 tile=128x128 group=7']
            and bool(meta['output_check']) == audit, 'output screen mode or unexpected check')


def batch_limits(rows, group):
    """Return max batches and multi-batch tiles for a 2048-column output."""
    full, tail = divmod(rows, 128)
    groups = (128 + group - 1) // group
    passes = (128 * groups + 511) // 512
    last = (tail * groups + 511) // 512
    return 16 * (full * passes + last), 16 * (full + int(last > 1))


def output_counts(lines):
    """Aggregate counts only from the fixed, strictly propagated 4K check."""
    total = {'GDN': [0, 0, 0], 'QSA': [0, 0, 0]}
    extent = 4074 * 2048
    max_four, _ = batch_limits(4074, 4)
    max_seven, _ = batch_limits(4074, 7)
    require(len(lines) == 40, 'output projection coverage')
    for layer, line in enumerate(lines):
        found = re.fullmatch(
            rf'\[output-check\] layer={layer} rows=4074 k=4096 cols=2048 selected=(\d+) '
            r'diff=0 selected_diff=0 nonfinite=0 first=-1 four=(\d+) seven=(\d+)', line)
        require(found is not None, 'layer, shape or ordered output differs')
        selected, four, seven = map(int, found.groups())
        require(0 < selected <= extent and 0 < seven <= four <= max_four
                and seven <= max_seven and four <= 2 * seven
                and four <= selected <= four * 512 * 4 and selected <= seven * 512 * 7,
                'selection or repair batches outside bounds')
        counts = total['QSA' if layer % 4 == 3 else 'GDN']
        counts[0] += selected
        counts[1] += four
        counts[2] += seven
    return total


def output_cases(cases):
    require(len(cases) == 40, 'missing projection cases')
    require(cases[:30] == SPAN['read'](SPAN['TEST'])['cases'], 'prior probe replay')
    return SPAN['check_cases'](cases[:30]) + check_queue(cases[:10], cases[30:])


def check_queue(controls, outputs):
    require(len(controls) == len(outputs) == 10, 'output case count')
    total = 0
    for old, case in zip(controls, outputs, strict=True):
        m, label = old['m'], old['label']
        n = 2048
        length = m * n
        tiles = ((m + 127) // 128) * (n // 128)
        max_batches, max_multi = batch_limits(m, 7)
        require((case['m'], case['label']) == (m, label)
                and case['k'] == 4096 and case['widths'] == [n, 0]
                and case['scratch'] == ((m + n + 1) & ~1) * 4 + length // 8
                and case['guards'] is True and case['missed'] == [0, 0]
                and case['flags'] == case['trace'] == 0, 'output dimensions or arithmetic')
        raw, unused = case['raw']
        selected, extra = case['redo']
        multi, batches = case['multi'], case['batches']
        require(0 <= raw <= selected <= length and selected > 0 and unused == extra == 0
                and 0 <= multi <= max_multi and 2 * multi <= batches <= max_batches
                and 1 <= batches <= tiles + 4 * multi
                and batches <= selected <= batches * 7 * 512, 'output repair volume')
        if label in ('signed', 'grouped', 'shifted', 'repeated'):
            require(raw == selected == length and multi == max_multi
                    and batches == max_batches,
                    'dense output batches')
        total += length
    return total


def check_previous(after):
    """Preserve the previous research identity and its independent HTTP comparison."""
    _, seen, failed = SPAN['pilot']()
    require(not failed and len(seen) == 12, 'previous research pilot')
    before = SPAN['read'](SPAN['PILOT'])
    meta = SPAN['read'](SPAN['PILOT'] + '-modes')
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
    misses = SPAN['PANELS']['incremental'](before['rows'], after['rows'])
    return misses


def check_model(data, meta, count, *, audit=False):
    check_modes(meta, audit)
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
    if tag == TEST:
        child = read(tag)['child']
        require(not servers and child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] < hi and child['child_pid'] > 0
                and all(s['monotonic'] >= child['monotonic'] for s in samples if s['pids']),
                'probe child')
        GDN['ordered_pids'](samples, lo, hi, [child['child_pid']])
    else:
        require(tag in (PILOT, AUDIT) and len(servers) == 1, 'single HTTP server')
        BASE['STAGING']['HC']['single_stream'](rows)
        GDN['ordered_pids'](samples, lo, hi, [pid for pid, _ in servers])
        GDN['check_coverage'](samples, servers)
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
    names = HC['PREV']['manifest'](SPAN['HERE'], SPAN['MANIFEST'])
    name = 'span35-natural-lease.json'
    finish = json.loads(pinned(SPAN['HERE'] / name, names[name]))['finished']['monotonic']
    tag = PILOT
    after, meta = read(tag), read(tag + '-modes')
    check_model(after, meta, 6)
    incremental = check_previous(after)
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
    print(tag, gains, failed, 'incremental misses', incremental)
    require(len(seen) == 12, 'pilot identities')
    return probe(finish), seen, failed, incremental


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
    selected = SPAN['check_single'](meta['single_check'])
    count = output_counts(meta['output_check'])
    control = SPAN['read'](SPAN['AUDIT'] + '-modes')
    require(meta['single_check'] == control['single_check'], 'single input replay')
    print('Output projections, 333742080 ordered results, selected and batches', count)
    require(total == 1501839360 and meta['audit'] == control['audit'],
            'GDN control projection replay')
    print('Single projections, 500613120 ordered outputs. Repairs', selected)
    print('Strict 4K', total, counts, 'different', diff, 'nonfinite', bad, 'witness', spot)
    return finish, (diff, bad, spot)


def probe(finish):
    end, _ = lease(TEST, finish, 240)
    run = read(TEST)
    require(run['workspace'] == WORKSPACE and run['program'] == PROBE
            and output_cases(run['cases']) == 42252288, 'projection cases')
    print('40 probes, 42252288 ordered BF16 comparisons')
    return end


def programs(root):
    pinned(root / 'span35-program/q4t', SPAN['PROGRAM'])
    pinned(root / 'out35-program/q4t', PROGRAM)
    pinned(root / 'out35-program/probe', PROBE)
    pinned(root / 'out35-probe.cu', sha256((HERE / 'probe.cu.in').read_bytes()).hexdigest())
    pinned(root / 'viewbase-program/q4t',
           'b610a3b466a40ab699de3ca33cec4d62850b91b83129d82af46afb89434cf715')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])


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
    data = [('pilot-viewbase', PRIOR['read']('pilot-viewbase')['rows']),
            (SPAN['PILOT'], SPAN['read'](SPAN['PILOT'])['rows']),
            (PILOT, read(PILOT)['rows']), (AUDIT, read(AUDIT)['rows'])]
    samples = PREVIOUS['check_fragments'](lines[4:], data)
    require(len(lines) == 23 and set(samples) == {1024, 4096}, 'fragment coverage')
    print('19 client records with matching per-tier fragment ranks')


MANIFEST = 'e7f2b08c5d6b23ec9bf2cce116e7ad92af47ab74e601f0445a83cd3e053928c1'
INCREMENTAL_MISSES = [(1024, 'cold'), (1024, 'first total'),
                      (4096, 'cold'), (4096, 'first total')]


def verify():
    names = HC['PREV']['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    previous = HC['PREV']['manifest'](SPAN['HERE'], SPAN['MANIFEST'])
    for filename, digest in previous.items():
        if filename.startswith(('pilot-span35', 'probe-span35')) or filename in (
                'audit-span35-modes.json', 'span35-natural-lease.json'):
            pinned(SPAN['HERE'] / filename, digest)
    fragments()
    finish, seen, failed, incremental = pilot()
    require(not failed and incremental == INCREMENTAL_MISSES, 'pilot decision')
    _, result = audit(finish, seen)
    require(len(seen) == 13 and result == (0, 0, 6), 'strict comparison or prior witness')
    print('Stop after HTTP pilot and diagnostics. No five-tier or reference claim.')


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
