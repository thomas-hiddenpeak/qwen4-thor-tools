"""Replay the ordinary 35B panel scheduling comparison and preceding diagnosis."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import sqlite3
from statistics import median
import subprocess


HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / 'qwen4-35b-bf16-prefix-20270101/verify.py'))
PAIR = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-pair-20270101/verify.py'))
BASE, GDN, READ, HC = (OLD[k] for k in ('BASE', 'GDN', 'READ', 'HC'))
require, pinned = OLD['require'], OLD['pinned']
PARENT = '57195045ded4c0dd011fec1ebb2db29662d59250'
SOURCE = 'bc116b4a50e535391929393c21e20a78384231ea'
WORKSPACE = '8fdcde4cece776da3ab4e9306c263068249d3958'
PROGRAM = 'e03365b974e3aaea3f51be0369827e03b04461a3dd2d7ededff186f1f0a5d8ef'
DIAG, PILOT, TEST = 'profile-panel35', 'pilot-panel35', 'probe-panel35'
GRID = '[gdn-grid] columns=8 matrices=2 weights=4194304'
TRACE = '3e540cd5c390432f703206ab736d3bc5071019329f76a220c2e236647bea1f8b'
PID = 598782


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def expected_command(tag, port):
    if tag == DIAG:
        root = READ['ROOT']
        home = root + '/bfstore/.q4t-work/' + tag + '/isolated-home'
        return ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                f'XDG_STATE_HOME={home}/.local/state', OLD['FLAG'] + '=1',
                '$ENGINE/tools/evalscope/.venv/bin/python', '-IB',
                root + '/profile-panel35.py', '--port', port]
    if tag == TEST:
        command = PAIR['expected_command'](PAIR['TEST'], port)
        return [a.replace('twinproj', 'panel35') for a in command]
    command = OLD['expected_command'](tag.replace('panel35', 'bfstore'), port)
    return [s.replace('bfstore', 'panel35').replace(OLD['PROGRAM'], PROGRAM) for s in command]


def source_check(repo):
    OLD['check_sources'](repo)

    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

    path = 'src/model/gdn_pair_screen.cuh'
    targets = ['src', 'include', 'cmake', 'CMakeLists.txt', 'tools/verify']
    require(git('rev-parse', SOURCE + '^') == PARENT
            and git('rev-parse', SOURCE + ':' + path) ==
            '55e25a1bdd94a76437d2f3494b32ac074513bce8'
            and git('diff', '--name-only', OLD['SOURCE'], SOURCE, '--', *targets) == path
            and not git('diff', '--name-only', OLD['PARENT'], PARENT, '--', *targets),
            'source history or runtime scope')


def profile_samples(samples, events, pid, lo, hi, next_sample):
    # The final diagnostic poll still saw the instrumented process. Keep
    # that fact separate from the idle boundaries of the acceptance runs.
    require([s['pids'] for s in samples] == [[]] * 5 + [[PID]] * 39
            and [p['event'] for p in events] == ['preflight'] + ['monitor'] * 43,
            'diagnostic owners or polling')
    for sample, event in zip(samples, events, strict=True):
        require(sample['device_count'] == 1 and event['pid'] == pid
                and lo < sample['monotonic'] <= event['monotonic'] < hi
                and not event['conflicts'] and not event['unreadable_processes']
                and not event['retired_owned_contexts'], 'diagnostic isolation')
        lo = event['monotonic']
    require(next_sample['monotonic'] > hi and next_sample['pids'] == [],
            'next pilot did not start idle')
    print('Diagnostic last poll still owned. Subsequent pilot starts idle.')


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
    if tag == DIAG:
        polls = [json.loads(line) for line in (HERE / 'profile-polls.jsonl').read_text().splitlines()]
        first = json.loads((HERE / (PILOT + '-queries.jsonl')).read_text().splitlines()[0])
        profile_samples(samples, polls, start['pid'], lo, hi, first)
        require(read('trace-run')['rows'][0]['q4t']['elapsed_s'] < hi - lo, 'trace window')
    elif servers:
        BASE['STAGING']['HC']['single_stream'](rows)
        GDN['ordered_pids'](samples, lo, hi, [pid for pid, _ in servers])
        GDN['check_coverage'](samples, servers)
    else:
        child = read(tag)['child']
        require(tag == TEST and child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] < hi and child['child_pid'] > 0
                and all(s['monotonic'] >= child['monotonic'] for s in samples if s['pids']),
                'probe child')
        GDN['ordered_pids'](samples, lo, hi, [child['child_pid']])
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


WARNINGS = [
    'CUDA device 0: Unified Memory trace is not supported by the current driver version or configuration.',
    'Not all CUDA events might have been collected.',
    'CUDA hardware tracing is not supported on this system. A legacy (software instrumented) trace was collected instead.',
]


def window(start, end, activities):
    """Deduplicate overlapping activities across all streams."""
    idle = large = 0
    cursor = start
    count, time = Counter(), Counter()
    prior = start
    for a, b, name in activities:
        require(a >= prior, 'unsorted CUDA activities')
        prior = a
        require(start <= a < b <= end, 'activity crosses vocabulary anchor')
        gap = max(0, a - cursor)
        idle += gap
        if gap > 10_000:
            large += gap
        cursor = max(cursor, b)
        count[name] += 1
        time[name] += b - a
    require(cursor == end and count['ProjectStored'] == 1 and
            any(b == end and name == 'ProjectStored' for _, b, name in activities),
            'missing anchor')
    return [end - start, end - start - idle, idle, large], count, time


def extract(path):
    """Recompute the public breakdown from the retained private database."""
    require(sha256(path.read_bytes()).hexdigest() == TRACE, 'unrecognized export')
    rows = []
    url = path.resolve().as_uri() + '?immutable=1&mode=ro'
    with closing(sqlite3.connect(url, uri=True)) as db:
        warnings = [r[4] for r in db.execute('SELECT * FROM DIAGNOSTIC_EVENT ORDER BY 1')
                    if r[4] in WARNINGS]
        require(warnings == WARNINGS, 'collector warnings')
        for table in ('KERNEL', 'MEMCPY', 'MEMSET'):
            query = 'SELECT k.start,k.end,'
            if table == 'KERNEL':
                query += 's.value,k.gridX,k.gridY,k.gridZ'
            else:
                query += f"'{table}',0,0,0"
            query += ',k.globalPid,k.deviceId,k.contextId FROM CUPTI_ACTIVITY_KIND_' + table + ' k'
            if table == 'KERNEL':
                query += ' JOIN StringIds s ON k.shortName=s.id'
            for a, b, name, x, y, z, pid, dev, ctx in db.execute(query):
                require(((pid >> 24) & 0xffffff, dev, ctx) == (PID, 0, 1), 'CUDA context')
                if name in ('Input', 'Store', 'SparseAttentionKernel', 'ProjectGdn'):
                    name += f'[{x},{y},{z}]'
                rows.append((a, b, name))
    rows.sort()
    ends = [b for _, b, name in rows if name == 'ProjectStored']
    require(len(ends) == 256, 'vocabulary projections')
    slices = []
    off = 0
    for i, end in enumerate(ends):
        start = rows[0][0] if not i else ends[i - 1]
        first = off
        while off < len(rows) and rows[off][0] < end:
            off += 1
        slices.append(window(start, end, rows[first:off]))
    names = {}
    for stage, subset in [('first', slices[:1]), ('build', slices[1:31]),
                          ('steady', slices[31:])]:
        counts, times = Counter(), Counter()
        for _, count, duration in subset:
            counts.update(count)
            times.update(duration)
        names[stage] = {k: [counts[k], times[k]] for k in sorted(counts)}
    return dict(warnings=warnings, after=[name for _, _, name in rows[off:]],
                windows=[r[0] for r in slices],
                layers=[[c['Input[386,1,1]'], c['ProjectGdn[386,1,1]'], c['Store[4096,1,1]'],
                         c['Store[8192,1,1]'], c['SparseAttentionKernel[1,2,1]']]
                        for _, c, _ in slices], stages=names)


def validate_timeline(trace):
    windows = trace['windows']
    require(len(windows) == len(trace['layers']) == 256 and trace['warnings'] == WARNINGS
            and trace['after'] == ['ArgmaxBf16ChunkKernel', 'ArgmaxBf16ReduceKernel', 'MEMCPY'],
            'trace extent or warnings')
    for i, (times, layers) in enumerate(zip(windows, trace['layers'], strict=True)):
        elapsed, covered, idle, gaps = times
        views, store = min(i, 30), int(0 < i <= 30)
        require(elapsed == covered + idle and covered > 0 and idle >= gaps >= 0
                and layers == [views, 30 - views, store, store, 10 if not i else 0],
                'decode window')
    for phase, lo, hi in [('first', 0, 1), ('build', 1, 31), ('steady', 31, 256)]:
        ops = trace['stages'][phase]
        names = ['Input[386,1,1]', 'ProjectGdn[386,1,1]', 'Store[4096,1,1]',
                 'Store[8192,1,1]', 'SparseAttentionKernel[1,2,1]']
        for i, op in enumerate(names):
            require(ops.get(op, [0])[0] == sum(row[i] for row in trace['layers'][lo:hi]),
                    'activity counts')
        require(ops['ProjectStored'][0] == hi - lo
                and all(n > 0 and ns > 0 for n, ns in ops.values())
                and sum(ns for _, ns in ops.values()) >= sum(row[1] for row in windows[lo:hi]),
                'incomplete activity accounting')
        for name, count in [('ProjectTile', 1448), ('Screen', 120), ('Repair', 120),
                            ('Measure', 120), ('QsaPrefillPipeline', 40), ('Gdn35PrefillScan', 120)]:
            require(ops.get(name, [0])[0] == (count if lo == 0 else 0), name)
    print('16K diagnostic, first window (ms)', windows[0][0] / 1e6,
          'ordered, screen, repair', [trace['stages']['first'][k][1] / 1e6
                                     for k in ('ProjectTile', 'Screen', 'Repair')])


def diagnostic():
    manifest = HC['PREV']['manifest'](OLD['HERE'], OLD['MANIFEST'])
    for name in ['bfstore-natural-lease.json', 'natural.json', 'pilot-bfstore.json']:
        pinned(OLD['HERE'] / name, manifest[name])
    ref = OLD['read']('natural')
    raw = read('trace-run')
    require(raw['workspace'] == OLD['WORKSPACE'] and raw['source'] == OLD['SOURCE']
            and raw['binary'] == OLD['PROGRAM'] and raw['trace'] == TRACE and raw['pid'] == PID
            and raw['driver'] == '2e99e5e87d9bc14ecc7a3b546575be4b7c152573358374bee1a424b8b1ebc3be'
            and raw['shutdown'] == {'launcher': 0, 'shutdown': 0} and raw['exit'] == 0
            and all(raw[k] == ref['server'][k] for k in ('options', 'tool', 'reservation'))
            and BASE['ARENA']['peak'](ref['server'], raw) <= 0, 'diagnostic identity')
    modes = raw['modes']
    HC['ordinary'](modes[:2], raw['options'])
    require(len(modes) == 5 and modes[2] == PAIR['STUDY']
            and modes[-1] == OLD['PRIOR']['marker']('viewall')
            and OLD['snapshot'](modes[3], 16383, False) == 359591936, 'diagnostic modes')
    row, = raw['rows']
    reply = row['q4t']
    control = ref['rows'][12]
    strict = READ['read']('natural')['rows'][12]
    require((row['length'], row['index'], row['kind']) == (16384, 2, 'measure')
            and set(row) == {'q4t', 'entry', 'length', 'index', 'kind', 'input_sha256',
                             'source_sha256'}, 'natural sample')
    require(all(row[k] == control[k] == strict[k] for k in row if k != 'q4t')
            and all(reply[k] == control['q4t'][k] == strict['q4t'][k]
                    for k in ('input_sha256', 'output_sha256', 'prompt_tokens',
                              'completion_tokens', 'finish'))
            and reply['request_id'] not in {r['q4t']['request_id'] for r in ref['rows']}
            and 0 < reply['first_s'] < reply['last_s'] <= reply['elapsed_s'] < math.inf
            and math.isclose(reply['decode_tps'], 255 / (reply['last_s'] - reply['first_s'])),
            'diagnostic natural input and output')
    end, = raw['requests']
    require(end['id'] == reply['request_id'] and end['outcome'] == 'success'
            and end['released'] == '1' and raw['cache'][-1]['disk_bytes'] == '452706304',
            'diagnostic request release')
    READ['PREV']['PRIOR']['natural_cache'](dict(rows=[row], server=raw), set())
    validate_timeline(read('timeline'))
    before = OLD['read']('bfstore-natural-lease')['finished']['monotonic']
    return lease(DIAG, before, 520)[0]


def incremental(before, current):
    failures = []
    for n in (1024, 4096):
        a, b = ([r for r in rows if r['length'] == n] for rows in (before, current))
        require(len(a) == len(b) == 3, 'incremental sample count')

        def cold(rows):
            return median(r['ttft'] for r in rows) if n == 1024 else rows[0]['ttft']

        if cold(b) > cold(a) * .98:
            failures.append((n, 'cold'))
        if b[0]['latency'] >= a[0]['latency']:
            failures.append((n, 'first total'))
    return failures


def pilot(finish):
    _, seen, failed = OLD['pilot']()
    require(not failed and len(seen) == 12, 'previous pilot')
    seen.add(read('trace-run')['rows'][0]['q4t']['request_id'])
    before = OLD['read'](OLD['PILOT'])
    after, meta = read(PILOT), read(PILOT + '-modes')
    HC['ordinary'](meta['lines'], after['server']['argv'])
    OLD['PREVIOUS']['check_study'](meta, False)
    OLD['COMPACT']['capacity'](after)
    require(meta['grid'] == [GRID] and not meta['early']
            and meta['source'] == SOURCE and meta['workspace'] == after['workspace'] == WORKSPACE
            and meta['server_log_sha256'] == after['server_log_sha256']
            and after['binary'] == PROGRAM and after['runner'] == HC['RUNNER']
            and meta['views'] == [OLD['PRIOR']['marker']('viewall')] * 6
            and meta['storage'] == OLD['read'](OLD['PILOT'] + '-modes')['storage']
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'pilot identity, projection group or capability')
    args = before['server']['argv'][:]
    port = args[5] = after['server']['argv'][5]
    require(after['server'] == dict(before['server'], argv=args)
            and all(before[k] == after[k] for k in
                    ('build_cache', 'evalscope', 'plan', 'capacity', 'reservation', 'exit'))
            and BASE['ARENA']['peak'](before, after) <= 0, 'pilot resources or schedule')
    rows = after['rows']
    OLD['TILES']['check_streams'](rows)
    READ['STORE']['record_ids'](rows, seen, 6)
    OLD['RUN'].OLD['performance'](rows, [1024, 4096], 3)
    OLD['RUN'].OLD['cache_paths'](rows, quality=False)
    for x, y in zip(before['rows'], rows, strict=True):
        require(all(x[k] == y[k] for k in ('length', 'actual_input', 'actual_output',
                                           'finish', 'prompt_sha256', 'output_sha256')),
                'content or prompt mismatch')
    finish, endpoint = lease(PILOT, finish, 520, [(meta['pid'], rows)])
    require(port == endpoint and len(seen) == 19, 'pilot endpoint or request reuse')
    stored = OLD['records'](meta, rows)
    strict = OLD['PRIOR']['read']('pilot-viewbase')
    gains, failures = OLD['BASELINE']['pilot_decision'](strict['rows'], rows)
    require(not failures and not OLD['size_miss'](stored, 4074, 92),
            'strict pilot protections')
    misses = incremental(before['rows'], rows)
    require(misses == [(1024, 'cold'), (1024, 'first total'),
                       (4096, 'cold'), (4096, 'first total')], 'incremental decision')
    print('Gains vs strict', gains, 'stop vs previous', misses)
    return finish


def probe(finish):
    lease(TEST, finish, 240)
    tiles = sum(96 * ((m + 127) // 128) for m in range(128, 8193))
    require((HERE / 'mapping.txt').read_text() == f'Mapping 8065 lengths {tiles} tiles\n',
            'mapping coverage')
    run = read(TEST)
    require(run['workspace'] == WORKSPACE
            and run['program'] == '77972d60e0a4e3654ff6a42f5a34d69690faa9287e4685b5421974783b9afdfa'
            and PAIR['check_cases'](run['cases']) == 22044672
            and run['cases'] == PAIR['read'](PAIR['TEST'])['cases'], 'projection cases')
    print('All shapes, ten probes, 22044672 ordered BF16 comparisons')


def programs(root):
    pinned(root / 'bfstore-program/q4t', OLD['PROGRAM'])
    pinned(root / 'panel35-program/q4t', PROGRAM)
    pinned(root / 'panel35-program/probe', read(TEST)['program'])
    pinned(root / 'panel35-probe.cu', sha256((HERE / 'probe.cu.in').read_bytes()).hexdigest())
    trace = read('trace-run')
    pinned(root / 'profile-panel35.py', trace['driver'])
    folder = root / 'bfstore/.q4t-work/profile-panel35'
    pinned(folder / 'server.log', trace['server_log'])
    pinned(folder / 'trace.nsys-rep', trace['capture'])
    require(extract(folder / 'trace.sqlite') == read('timeline'), 'raw timeline')
    print('Local programs and private trace replayed')


MANIFEST = '49e65f4578dc7102df01c314ef28cc7c581af906a055aef24b883741b918a7d3'


def verify():
    names = HC['PREV']['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    probe(pilot(diagnostic()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        source_check(args.check_sources)
    if args.programs:
        programs(args.programs)
