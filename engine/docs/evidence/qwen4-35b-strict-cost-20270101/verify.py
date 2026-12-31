"""Replay strict 16K CUDA costs and the isolated HC up pilot stop decision."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
import sqlite3
import subprocess

HERE = Path(__file__).resolve().parent
DUO = runpy.run_path(str(HERE.parent / 'qwen4-35b-repair-rows-20270101/verify.py'))
STRICT, SPAN, BASE, GDN, HC = (DUO[k] for k in ('STRICT', 'SPAN', 'BASE', 'GDN', 'HC'))
PANELS, READ = SPAN['PANELS'], SPAN['READ']
require, pinned = DUO['require'], DUO['pinned']
PARENT = '71a7f0d6bea16a62a151c9b2e3860f25ef532aa0'
SOURCE = '7ee7dd1c92af1ae5c0913dbedb15bb0f8d5e27be'
WORKSPACE = '8dc3ca49118cf385de84335ff05bf746f3844d97'
PROGRAM = 'd60292655c8745204934c7649025a2eb6dd2959c7db9f96b22d85b6b5a64157e'
PROBE = '1ccf106acab05866801c1acbf6f257e236d471c86b51fe7067906e92b5b585b8'
MANIFEST = '80de639c59483c7d69772b3a154d4f77938b669314583524354b08126f0e0a76'
TRACE = 'e72426c4ae91bc157ec550e8f3d45641716e337ccccee1778cb7b6ac3d4c0b13'
PID = 676558
DIAG, PILOT, TEST = 'profile-cost35', 'pilot-cost35', 'probe-cost35'
WARNINGS, window = PANELS['WARNINGS'], PANELS['window']


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def ordinary(counts, diagnostic=False):
    expected = {'mtp_workspace=0 ': 1, '[prediction]': 0, '[mtp-accept]': 0}
    if diagnostic:
        expected.update({'[study]': 0, '[gdn-pair-check]': 0})
    require(counts == expected and all(type(x) is int for x in counts.values()),
            'ordinary mode counts')


def probe_cases(cases):
    fixtures = [('full', 128), ('tail', 129), ('one_short', 255), ('half_ulp', 128),
                ('signed', 257), ('inside', 193), ('zeros', 191), ('units', 192),
                ('chunk', 1025)]
    require([(c['label'], c['m']) for c in cases] == fixtures, 'HC probe input')
    total = direct = selected = 0
    for c in cases:
        size = c['m'] * 8192
        peak, redo = c['peak'], c['selected']
        require(c['n'] == 8192 and c['k'] == 256 and c['guards'] is True
                and c['missed'] == 0 and 0 <= c['raw'] <= redo <= size
                and 0 <= peak <= min(8192, redo)
                and redo <= 64 * ((c['m'] + 63) // 64) * peak, 'HC probe outputs')
        if c['label'] in ('zeros', 'signed'):
            require(redo == size and peak == 8192, 'sixteen repair batches')
        elif c['label'] == 'units':
            require(redo == peak == 0, 'empty queue')
        else:
            require(0 < c['raw'] <= redo < size, 'partial repair')
        total += size
        direct += c['raw']
        selected += redo
    return total, direct, selected


def check_sources(repo):
    STRICT['check_sources'](repo)
    SPAN['check_sources'](repo)

    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

    targets = ['src', 'include', 'cmake', 'CMakeLists.txt', 'tools/verify']
    require(git('rev-parse', SOURCE + '^') == PARENT and
            git('rev-parse', SOURCE + ':src') == 'e4843f746f444c77ac3fa7c26318d26a2c1b0a54'
            and git('rev-parse', SOURCE + ':include') == 'fc2003fe1de60484b0cc55d2c3a9b03b80bef88a'
            and not git('diff', '--name-only', STRICT['CORRECTED'], PARENT, '--', *targets)
            and git('diff', '--name-only', PARENT, SOURCE, '--', *targets).splitlines() == [
                'include/q4t/model/ordered_projection.h', 'src/model/full_attention.cu',
                'src/model/gdn_pair_check.cuh', 'src/model/gdn_pair_screen.cuh',
                'src/model/hc_up_resident.cuh', 'src/model/hyperconnection.cu',
                'src/model/linear_attention.cu', 'src/model/moe.cu']
            and git('diff', '--name-only', SPAN['SOURCE'], SOURCE, '--', *targets).splitlines()
            == ['include/q4t/model/ordered_projection.h', 'include/q4t/server/session_cache.h',
                'src/model/hc_up_resident.cuh', 'src/model/hyperconnection.cu',
                'src/model/linear_attention.cu', 'src/server/chat_generation.cpp',
                'src/server/session_cache.cpp'], 'HC and prior cache scope')


def resources(path):
    result = subprocess.check_output(['cuobjdump', '-res-usage', path], text=True)
    rows = re.findall(r'Function \w+5hc_up2UpILb([01])E\w+:\n *REG:(\d+) STACK:(\d+) '
                      r'SHARED:(\d+) LOCAL:(\d+)', result)
    require(sorted(r[0] for r in rows) == ['0', '1'], 'HC up variants')
    return {flag: list(map(int, counts)) for flag, *counts in rows}


def short_probe(child, samples, owner, lo, hi):
    # This one-second probe finished between polls. Empty samples give
    # no independent observation of the child or its CUDA work.
    require(child['event'] == 'child_started' and child['pid'] == owner
            and lo < child['monotonic'] < hi and child['child_pid'] > 0
            and len(samples) == 3 and all(q['pids'] == [] for q in samples)
            and lo < samples[0]['monotonic'] < child['monotonic']
            < samples[1]['monotonic'] < samples[-1]['monotonic'] < hi,
            'short probe coverage')
    print('Standalone child unseen in three polls. No sampled owner claim.')


def expected_command(tag, port):
    if tag == DIAG:
        root = '$ENGINE/.q4t-work/short-35-20261230'
        home = root + '/ordered35/.q4t-work/' + tag + '/isolated-home'
        return ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                f'XDG_STATE_HOME={home}/.local/state',
                '$ENGINE/tools/evalscope/.venv/bin/python', '-IB',
                root + '/profile-cost35.py', '--port', port]
    require(tag in (PILOT, TEST), 'stage')
    args = DUO['expected_command'](tag.replace('cost35', 'duo35'), port)
    return [s.replace('duo35', 'cost35') for s in args]


def compare_base_stream(lines):
    prior = (STRICT['HERE'] / 'fragments.txt').read_text().splitlines()
    require(lines[:4] == prior[:4], 'tokenizer')
    old = [s for s in prior if s.startswith('pilot-viewbase ')]
    SPAN['PREVIOUS']['check_fragments'](
        old, [('pilot-viewbase', SPAN['PRIOR']['read']('pilot-viewbase')['rows'])])

    def key(s):
        fields = s.split()
        return fields[1:3] + fields[4:]

    expect = list(map(key, old))
    require(len(expect) == 6 and len(lines) == 22 and
            all(list(map(key, lines[i:i + 6])) == expect for i in (4, 10, 16)),
            'four-way stream ranks')


def projections():
    """Sequence of 128-column grids for a 4096-row chunk."""
    hc = [('hc_down', 2), ('hc_up', 64)]
    for layer in range(40):
        if layer == 1:
            yield from [('ple_key', 64), ('ple_value', 16)]
        yield from hc
        if layer % 4 == 3:
            yield from [('qsa_q_gate', 64), ('qsa_key', 4), ('qsa_value', 4),
                        ('qsa_index_query', 4), ('qsa_out', 16)]
        else:
            yield from [('gdn_qkv', 64), ('gdn_z', 32), ('gdn_out', 16)]
        yield from hc
        yield from [('router', 2), ('shared_in', 8), ('shared_out', 16)]


def validate_grids(grids, total):
    expected = list(projections()) * 4
    require(len(grids) == len(expected) == 1688, 'four complete project sequences')
    sums = Counter()
    for (x, y, z, ns), (op, width) in zip(grids, expected, strict=True):
        require((x, y, z) == (32, width, 1) and type(ns) is int and ns > 0,
                'unexpected projection grid')
        sums[op] += ns
    require(sum(sums.values()) == total, 'projection sum')
    return sums


def extract(path):
    """Recompute the public breakdown from the retained private database."""
    require(sha256(path.read_bytes()).hexdigest() == TRACE, 'unrecognized export')
    rows = []
    grids = []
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
                if name == 'ProjectTile':
                    grids.append((a, x, y, z, b - a))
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
    require(all(a < ends[0] for a, *_ in grids), 'late prefill projection')
    return dict(grids=[list(row[1:]) for row in sorted(grids)],
                warnings=warnings, after=[name for _, _, name in rows[off:]],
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
        for name, count in [('ProjectTile', 1688), ('Screen', 0), ('Repair', 0),
                            ('Measure', 0), ('QsaPrefillPipeline', 40), ('Gdn35PrefillScan', 120)]:
            require(ops.get(name, [0])[0] == (count if lo == 0 else 0), name)
    sums = validate_grids(trace['grids'], trace['stages']['first']['ProjectTile'][1])
    print('First window (ms)', windows[0][0] / 1e6,
          'ordered HC up', sums['hc_up'] / 1e6)
    for name, count in [('ProjectHcFeed', 80), ('ProjectWide', 42),
                        ('ProjectQsa', 10), ('ProjectMoe', 40)]:
        for phase, steps in (('build', 30), ('steady', 225)):
            require(trace['stages'][phase][name][0] == count * steps, name)


def diagnostic():
    ref = STRICT['read']('natural')
    raw = read('trace-run')
    require(raw['workspace'] == STRICT['WORKSPACE'] and raw['source'] == STRICT['SOURCE']
            and raw['binary'] == STRICT['PROGRAM'] and raw['trace'] == TRACE and raw['pid'] == PID
            and raw['driver'] == '6d54ccee3ec008e62ddc7ec0aa55448e51caf290b1ded348da7961511b68dde5'
            and raw['wrapper'] == '32c0f2eb72503a060eac4b84cc68d9a840e21feb6010bef7ecd80dc5a2be5ca9'
            and raw['shutdown'] == {'launcher': 0, 'shutdown': 0} and raw['exit'] == 0
            and all(raw[k] == ref['server'][k] for k in ('options', 'tool', 'reservation'))
            and BASE['ARENA']['peak'](ref['server'], raw) <= 0, 'diagnostic identity')
    modes = raw['modes']
    HC['ordinary'](modes[:2], raw['options'])
    ordinary(raw['counts'], True)
    require(len(modes) == 4
            and modes[-1] == PANELS['OLD']['PRIOR']['marker']('viewall')
            and PANELS['OLD']['snapshot'](modes[2], 16383, False) == 359591936, 'diagnostic modes')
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
    before = DUO['read'](DUO['TEST'] + '-lease')['finished']['monotonic']
    return lease(DIAG, before, 520)[0]


def profile_samples(samples, events, pid, lo, hi, next_sample):
    # The final diagnostic poll still saw the instrumented process. Keep
    # that fact separate from the idle boundaries of the acceptance runs.
    require([s['pids'] for s in samples] == [[]] * 5 + [[PID]] * 40
            and [p['event'] for p in events] == ['preflight'] + ['monitor'] * 44,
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
        require(tag == TEST, 'probe command')
        short_probe(read(tag)['child'], samples, start['pid'], lo, hi)
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def pilot(previous):
    _, seen, failed = SPAN['pilot']()
    _, strict_ids, strict_failed = STRICT['pilot']()
    require(not failed and not strict_failed and len(seen | strict_ids) == 18, 'controls')
    seen |= strict_ids
    view = SPAN['PRIOR']['read']('pilot-viewbase')
    research = SPAN['read'](SPAN['PILOT'])
    strict = STRICT['read'](STRICT['PILOT'])
    data, meta = read(PILOT), read(PILOT + '-modes')
    ordinary(meta['counts'])
    require(meta['up'] == ['[hc-up] k=256 width=8192 resident=64x128']
            and not meta['up_check'], 'resident trial mode')
    old = SPAN['read'](SPAN['PILOT'] + '-modes')
    SPAN['single_modes'](meta)
    SPAN['PREVIOUS']['check_study'](meta, False)
    HC['ordinary'](meta['lines'], data['server']['argv'])
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and data['runner'] == HC['RUNNER']
            and meta['server_log_sha256'] == data['server_log_sha256']
            and all(old[k] == meta[k] for k in ('storage', 'views', 'lines', 'packed'))
            and sorted(meta['projections']) == sorted(old['projections']) and not meta['early'],
            'candidate identity and study modes')
    SPAN['COMPACT']['capacity'](data)
    rows = data['rows']
    SPAN['TILES']['check_streams'](rows)
    SPAN['READ']['STORE']['record_ids'](rows, seen, 6)
    SPAN['RUN'].OLD['performance'](rows, [1024, 4096], 3)
    SPAN['RUN'].OLD['cache_paths'](rows, quality=False)
    port = data['server']['argv'][5]
    for control in (view, research, strict):
        args = control['server']['argv'][:]
        args[5] = port
        require(data['server'] == dict(control['server'], argv=args,
                                        effective_q4t_environment={SPAN['FLAG']: '1'})
                and all(data[k] == control[k] for k in ('build_cache', 'evalscope', 'plan',
                                                       'exit', 'reservation', 'capacity'))
                and BASE['ARENA']['peak'](control, data) <= 0, 'controls or capacity')
        for x, y in zip(control['rows'], rows, strict=True):
            require(all(x[k] == y[k] for k in ('length', 'actual_input', 'actual_output',
                                               'finish', 'prompt_sha256', 'output_sha256')),
                    'content or prompt mismatch')
    lines = (HERE / 'fragments.txt').read_text().splitlines()
    require(lines[:4] == (STRICT['HERE'] / 'fragments.txt').read_text().splitlines()[:4]
            and len(seen) == 24, 'tokenizer or ids')
    SPAN['PREVIOUS']['check_fragments'](lines[4:], [
        (STRICT['PILOT'], strict['rows']), (SPAN['PILOT'], research['rows']), (PILOT, rows)])
    stored = STRICT['records'](meta, rows)
    require(stored == STRICT['records'](old, research['rows']) == {4074: 140513280}
            and not SPAN['size_miss'](stored, 4074, 92), 'physical savings')
    compare_base_stream(lines)
    finish, endpoint = lease(PILOT, previous, 520, [(meta['pid'], rows)])
    require(port == endpoint, 'pilot endpoint')
    failed = DUO['decisions'](view['rows'], research['rows'], strict['rows'], rows)
    require(failed == ([], [], [(1024, 'decode'), (4096, 'decode'),
                                (4096, 'median total')]), 'stop rule')
    print('stop', failed)
    return finish


def programs(root):
    STRICT['programs'](root)
    for name, expected in {
            'span35-program/q4t': '4a9ba05d6d597731b36a8fbaf998422b79e3fc003ed233ca766d80b4c3216832',
            'cost35-program/q4t': 'd60292655c8745204934c7649025a2eb6dd2959c7db9f96b22d85b6b5a64157e',
            'cost35-program/probe': '1ccf106acab05866801c1acbf6f257e236d471c86b51fe7067906e92b5b585b8',
            'cost35-probe.cu': 'a836867e2fef54832f33109fcb143ab206aa33efaf971c9b048b41a105bf0c44',
            'cost35-pair.sh': '3975e168279dd224ac0a6c654df28730f275adc4dc1a6c7c4c5d255c45518d5b',
            'cost35-stream.py': '109b211c17774108502c8faa2b2d920fec555dc415ea336fb6dc89a022b4872c',
            'cost35-collect.py': 'bc9e972e13fb221baff765226b1c94604407cc97d67ce807bb452ab6b0c26b0f',
            'run-cost35.sh': 'ee10bb60f5d39468f52feae5916f59b62cdb49a5c49f39a0e3aef5f7f1a5e9ac',
            'profile-cost35.py': '6d54ccee3ec008e62ddc7ec0aa55448e51caf290b1ded348da7961511b68dde5',
            'run-cost35-trace.sh': '32c0f2eb72503a060eac4b84cc68d9a840e21feb6010bef7ecd80dc5a2be5ca9',
            'qwen4_reference_quad.py': '62d8719cee3bd4e5f978dcdb4a153ad9a0d83b9f00754090e2395e31f531e3b3',
    }.items():
        pinned(root / name, expected)
    require(resources(root / 'cost35-program/q4t') == read('resources'), 'compiled HC up')
    profile = root / 'ordered35/.q4t-work' / DIAG
    raw = read('trace-run')
    pinned(profile / 'trace.nsys-rep', raw['capture'])
    for directory, tag, digest, counts in (
            (profile, DIAG, raw['server_log'], raw['counts']),
            (root / 'cost35/.q4t-work' / PILOT / 'http', PILOT,
             read(PILOT)['server_log_sha256'], read(PILOT + '-modes')['counts'])):
        lines = pinned(directory / 'server.log', digest).decode().splitlines()
        require(all(sum(key in line for line in lines) == count
                    for key, count in counts.items()), tag + ' local modes')
    require(extract(profile / 'trace.sqlite') == read('timeline'), 'CUDA export')


def verify():
    for folder, digest in ((SPAN['HERE'], SPAN['MANIFEST']),
                           (STRICT['HERE'], STRICT['MANIFEST']),
                           (DUO['HERE'], DUO['MANIFEST']), (HERE, MANIFEST)):
        entries = HC['PREV']['manifest'](folder, digest)
        other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
        require({f.name for f in folder.iterdir()} - other == entries.keys(), 'receipt scope')
        for name, checksum in entries.items():
            pinned(folder / name, checksum)
    finish = pilot(diagnostic())
    lease(TEST, finish, 240)
    probe = read(TEST)
    require(probe['workspace'] == WORKSPACE and probe['program'] == PROBE, 'probe identity')
    require(probe_cases(probe['cases']) == (20463616, 2237765, 4585955), 'HC case totals')
    require(read('resources') == {'0': [66, 0, 2064, 0], '1': [102, 0, 2064, 0]},
            'register, stack or static shared memory counts')
    print('cases 9 BF16 20463616 direct 2237765 selected 4585955')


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
