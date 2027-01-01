"""Check that the ordered repair queue can share a slice between batches."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import math
import sqlite3
import json
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
PRE = runpy.run_path(str(HERE.parent / 'qwen4-35b-prefill-handoff-20270101/verify.py'))
P, COST, STRICT, SPAN, BASE, HC, GDN, DUO = (
    PRE[k] for k in ('P', 'COST', 'STRICT', 'SPAN', 'BASE', 'HC', 'GDN', 'DUO'))
require, pinned, metrics = PRE['require'], PRE['pinned'], PRE['metrics']
PARENT = '335f1ba34bd66ffb76cad6d1b82f579a394c0db4'
SOURCE = '09af39018cace9da9d0e79a84ab1d74dbb4166d4'
WORKSPACE = '3d434f9a84a7528935eca5ae5a06b1d6291fd5d9'
BINARY = 'e690b129ae3747f601a24a7066850d3133cfa6d536f7c71bf4e49769fa5f4be2'
PROBE = 'c870006ecf8dff042f63c04a5d6b3bb753a55ff560fd12035f08040cc819b63b'
PILOT, TEST = 'pilot-reuse35', 'probe-reuse35'
MANIFEST = '26299f3131168f1673899eca7cbf918ddb2dc0bef78bf957a6b10a28fee57554'
WIDTHS = PRE['WIDTHS']
READ, PANELS = COST['READ'], COST['PANELS']
WARNINGS, window = COST['WARNINGS'], COST['window']
TRACE = 'c35071a8d022b18aed55e6271fb45767c4e3a79588719c4503ca8c84e6fd86b2'
PID = 735727
DIAG = 'profile-reuse35'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(repo):
    PRE['check_sources'](repo)

    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

    targets = ['src', 'include', 'tools/verify', 'cmake', 'CMakeLists.txt']
    path = 'src/model/gdn_pair_screen.cuh'
    prior = PRE['SOURCES'][PRE['PAIR']][0]
    require(git('rev-parse', SOURCE + '^') == PARENT
            and not git('diff', '--name-only', PRE['PARENT'], PARENT, '--', *targets)
            and git('diff', '--name-only', prior, SOURCE, '--', *targets) == path,
            'unexpected source or control')
    old, new = (git('show', ref + ':' + path) for ref in (prior, SOURCE))
    begin = 'void Screen('
    end = '// Each row producer'
    require(old.split(begin)[1].split(end)[0] ==
            new.split(begin)[1].split('// The third slot')[0], 'screen changes')
    require(all(key in new for key in (
        'struct alignas(16) RepairCell {\n  uint2 entry;\n  int count;\n  unsigned spare;\n};',
        'using RepairTile = RepairCell[2 * kSide][kSlice];',
        'constexpr int kSide = 128;', 'constexpr int kSlice = 4;',
        'static_assert(3 * sizeof(RepairTile) == 48 * 1024)',
        'int& count = tiles[2][kSide][0].count;',
        'const int total = count;', 'Queued(tiles[2], begin - batch)',
        'active ? Queued(tiles[2], tid)', 'Operand(tile, row, u)',
        'Operand(tile, kSide + c[i], u)', 'memcpy(&result, &tile[row][ScreenPack(row, offset)]',
        'repair=3')), 'repair code missing')


def placement(row, pack):
    return (row * 4 + (pack ^ ((row >> 1) & 3))) * 16


# 128 rows of four 16-byte cells, then the uint2 before RepairCell::count.
COUNT_OFFSET = 128 * 4 * 16 + 8


def reuse(groups, *, count_offset=COUNT_OFFSET, entry_stride=16, publish=True, retire=True):
    # Byte ranges for the queue and count in slot 2. Even the final partial
    # batch participates in every producer barrier. No work for an empty tile.
    require(type(groups) is int and 0 <= groups <= 4096, 'queue bounds')
    entries = {entry_stride * t + k for t in range(512) for k in range(8)}
    counter = set(range(count_offset, count_offset + 4))
    require(len(entries) == 4096 and entry_stride % 8 == count_offset % 4 == 0 and
            entries.isdisjoint(counter) and min(entries | counter) >= 0 and
            max(entries | counter) < 16384, 'overlapping or misaligned queue')
    require(entry_stride == 16 and count_offset == 8200, 'unexpected RepairCell layout')
    total = consumed = 0
    free = True
    for start in range(0, groups, 512):
        require(free, 'queue before final operand read')
        n = min(groups - start, 512)
        total += n
        free = False
        # Before the first slot-2 refill all queue consumers, including the
        # last warp, must have become independent of both shared fields.
        if publish:
            consumed += n
        require(consumed == total, 'queue overwritten before consumption')
        PRE['schedule'](3)
        free = retire
    require(total == consumed == groups, 'lost groups')
    return (groups + 511) // 512


def probe(record):
    previous = PRE['read']('probe-tri35')
    require(record['workspace'] == WORKSPACE and record['program'] == PROBE and
            record['cases'] == previous['cases'], 'probe identity or changed results')
    controls = DUO['read'](DUO['TEST'])['cases']
    count = PRE['cases']('probe-tri35', record['cases'], controls)
    require(count == 74360832 and len(record['cases']) == 48, 'coverage')
    shapes = {v for c in record['cases'] for v in c['groups']}
    passes = {reuse(g) for g in shapes}
    require({0, 1, 2, 8} <= passes, 'missing repair cases')
    print('48 probes,', count, 'BF16 results, batch counts', sorted(passes))



def validate_grids(grids, total):
    expected = [(op, w) for op, w in COST['projections']()
                if op not in ('gdn_qkv', 'gdn_z', 'qsa_q_gate', 'shared_in', 'hc_up')] * 4
    require(len(grids) == len(expected) == 928, 'four complete project sequences')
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
                if name in ('Input', 'Store', 'SparseAttentionKernel', 'ProjectGdn',
                            'Screen', 'Repair', 'Measure'):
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
        expected = {'ProjectTile': 928, 'Up': 320, 'Norms': 320, 'QsaPrefillPipeline': 40,
                    'Gdn35PrefillScan': 120}
        for name in ('Screen', 'Repair'):
            for width, n in ((96, 120), (64, 40), (8, 160)):
                expected[f'{name}[{width},32,1]'] = n
        for width, n in ((12287, 10), (12288, 30), (16383, 30), (16384, 90),
                         (5119, 40), (5120, 120)):
            expected[f'Measure[{width},1,1]'] = n
        for name, count in expected.items():
            require(ops.get(name, [0])[0] == (count if lo == 0 else 0), name)
    sums = validate_grids(trace['grids'], trace['stages']['first']['ProjectTile'][1])
    print('First window (ms)', windows[0][0] / 1e6,
          'ordered projections (ms)', {k: ns / 1e6 for k, ns in sums.items()})
    for name, count in [('ProjectHcFeed', 80), ('ProjectWide', 123),
                        ('ProjectQsa', 10), ('ProjectMoe', 40)]:
        for phase, steps in (('build', 30), ('steady', 225)):
            require(trace['stages'][phase][name][0] == count * steps, name)


def diagnostic(after, seen):
    ref = PRE['read']('natural')
    raw = read('trace-run')
    require((raw['source'], raw['workspace'], raw['binary']) == PRE['SOURCES'][PRE['PAIR']]
            and raw['trace'] == TRACE and raw['pid'] == PID
            and raw['driver'] == 'e8628f6b40362d9803d9b9196610ea95a2de9ddea45a9cc173ef4acd149e4a56'
            and raw['wrapper'] == 'a5709c38147d46e5da18d1e7e9281a822f732c9f440a11e40a59bb7a3e46391e'
            and raw['shutdown'] == {'launcher': 0, 'shutdown': 0} and raw['exit'] == 0
            and all(raw[k] == ref['server'][k] for k in ('options', 'tool', 'reservation'))
            and BASE['ARENA']['peak'](ref['server'], raw) <= 0, 'diagnostic identity')
    modes = raw['modes']
    HC['ordinary'](modes[:2], raw['options'])
    ref_modes = PRE['read']('natural-modes')
    keys = ('mtp_workspace=0 ', '[prediction]', '[mtp-accept]')
    COST['ordinary']({k: raw['counts'][k] for k in keys})
    require(len(modes) == 5 and raw['counts']['[study]'] == 1
            and raw['counts']['[gdn-pair-check]'] == 0 and [modes[2]] == raw['study']
            and all(sorted(raw[k]) == sorted(ref_modes[k])
                    for k in ('up', 'single', 'handoff', 'study'))
            and modes[-1] == PANELS['OLD']['PRIOR']['marker']('viewall')
            and PANELS['OLD']['snapshot'](modes[3], 16383, False) == 359591936, 'diagnostic modes')
    row, = raw['rows']
    reply = row['q4t']
    control = ref['rows'][12]
    strict = STRICT['read']('natural')['rows'][12]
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
    READ['PREV']['PRIOR']['natural_cache'](dict(rows=[row], server=raw), seen)
    validate_timeline(read('timeline'))
    lease(DIAG, after, 520)


def stage_command(tag, port):
    if tag == DIAG:
        args = COST['expected_command'](COST['DIAG'], port)
        args.insert(4, 'Q4T_STUDY_GDN_PAIR=1')
        return [arg.replace('ordered35', 'tri35').replace('cost35', 'reuse35') for arg in args]
    require(tag in (PILOT, TEST), 'stage')
    return [arg.replace('tri35', 'reuse35')
            for arg in PRE['stage_command'](tag.replace('reuse35', 'tri35'), port)]


def profile_samples(samples, events, pid, lo, hi, post):
    # The final diagnostic poll still saw the instrumented process. Keep
    # that fact separate from the idle boundaries of the acceptance runs.
    require([s['pids'] for s in samples] == [[]] * 5 + [[PID]] * 38
            and [p['event'] for p in events] == ['preflight'] + ['monitor'] * 42,
            'diagnostic owners or polling')
    for sample, event in zip(samples, events, strict=True):
        require(sample['device_count'] == 1 and event['pid'] == pid
                and lo < sample['monotonic'] <= event['monotonic'] < hi
                and not event['conflicts'] and not event['unreadable_processes']
                and not event['retired_owned_contexts'], 'diagnostic isolation')
        lo = event['monotonic']
    require(post['finished'] >= post['monotonic'] > hi and post['returncode'] == 1
            and post['stdout'] == post['stderr'] == '' and post['absent_pid'] == PID
            and post['argv'] == ['fuser', '/dev/nvidia0', '/dev/nvidiactl', '/dev/nvidia-uvm'],
            'post-release device check')
    print('Last poll owned. Later device handle check empty.')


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
    if tag == TEST:
        child = read(tag)['child']
        require(not servers and child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] < hi and child['child_pid'] > 0
                and all(s['monotonic'] >= child['monotonic'] for s in samples if s['pids']),
                'probe child')
        GDN['ordered_pids'](samples, lo, hi, [child['child_pid']])
    elif tag == DIAG:
        events = (HERE / 'profile-polls.jsonl').read_bytes().splitlines()
        profile_samples(samples, [json.loads(s) for s in events], start['pid'], lo, hi,
                        read('post-device'))
        require(read('trace-run')['rows'][0]['q4t']['elapsed_s'] < hi - lo, 'trace window')
    elif servers:
        BASE['STAGING']['HC']['single_stream'](rows)
        GDN['ordered_pids'](samples, lo, hi, [pid for pid, _ in servers])
        GDN['check_coverage'](samples, servers)
    else:
        raise ValueError('missing HTTP records')
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def handoff(markers):
    require(sorted(markers) == sorted(f'[gdn-handoff] width={w} slices=64 buffers=3 repair=3'
                                       for w in WIDTHS), 'missing or wrong handoff')


def check_model(data, meta):
    HC['ordinary'](meta['lines'], data['server']['argv'])
    COST['ordinary'](meta['counts'])
    (line,) = meta['destroyed']
    P['clean_exit'](data['quota'], line)
    handoff(meta['handoff'])
    SPAN['single_modes'](meta, False)
    SPAN['PREVIOUS']['check_study'](meta, False)
    require(meta['up'] == ['[hc-up] k=256 width=8192 resident=64x128']
            and not meta['up_check'], 'up projection path')
    count = len(data['rows'])
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == BINARY and data['runner'] == HC['RUNNER']
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['build_cache'] == SPAN['PRIOR']['BUILD'] and data['evalscope'] == '1.12.0'
            and meta['storage'] == SPAN['PRIOR']['read']('pilot-viewbase-modes')['storage']
            and meta['views'] == [SPAN['PRIOR']['marker']('viewall')] * count
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'binary, layout, identity or serving mode')
    SPAN['COMPACT']['capacity'](data)


def pilots():
    strict = STRICT['read'](STRICT['PILOT'])
    previous = PRE['read'](PRE['PAIR'])
    controls = [(STRICT['PILOT'], strict['rows']), (PRE['PAIR'], previous['rows'])]
    seen = set()
    for _, rows in controls:
        READ['STORE']['record_ids'](rows, seen, 6)
    data, meta = read(PILOT), read(PILOT + '-modes')
    check_model(data, meta)
    args = strict['server']['argv'][:]
    port = args[5] = data['server']['argv'][5]
    expected = dict(strict['server'], argv=args, effective_q4t_environment={SPAN['FLAG']: '1'})
    require(data['server'] == expected and BASE['ARENA']['peak'](strict, data) <= 0
            and all(data[k] == strict[k] for k in ('reservation', 'capacity', 'build_cache',
                                                   'plan', 'exit')), 'ordinary HTTP contract')
    rows = data['rows']
    SPAN['TILES']['check_streams'](rows)
    READ['STORE']['record_ids'](rows, seen, 6)
    run = SPAN['RUN'].OLD
    run['cache_paths'](rows, quality=False)
    run['performance'](rows, [1024, 4096], 3)
    for _, control in controls:
        for old, new in zip(control, rows, strict=True):
            require(all(old[k] == new[k] for k in ('actual_input', 'actual_output', 'finish',
                                                   'prompt_sha256', 'output_sha256')),
                    'reference input, finish or output mismatch')
    require(STRICT['records'](meta, rows) == {4074: 140513280} and not meta['early'],
            '4K prefix bytes')
    lines = (HERE / 'fragments.txt').read_text().splitlines()
    require(lines[:4] == (P['HERE'] / 'fragments.txt').read_text().splitlines()[:4], 'tokenizer')
    SPAN['PREVIOUS']['check_fragments'](lines[4:], [*controls, (PILOT, rows)])
    failed = PRE['verdict'](strict['rows'], previous['rows'], rows)
    require(len(seen) == 18 and failed == [(1024, 'incremental cold'),
                                          (4096, 'incremental cold'),
                                          (4096, 'incremental first')], 'pilot decision')
    print(PILOT, [metrics(rows[i:i+3], n) for i, n in ((0, 1024), (3, 4096))], failed)
    prior = PRE['read'](PRE['NATURAL'] + '-lease')['finished']['monotonic']
    prior, endpoint = lease(PILOT, prior, 520, [(meta['pid'], rows)])
    require(port == endpoint, 'port')
    prior, _ = lease(TEST, prior, 240)
    probe(read(TEST))
    return prior, seen


def layout(offset=placement):
    for row in range(256):
        require(sorted(offset(row, p) for p in range(4)) ==
                list(range(row * 64, row * 64 + 64, 16)), 'operand alias')
    PRE['ranges'](lambda row, k: (offset(row, k) - row * 64) // 16)


def resources(records, previous):
    require(records.keys() == previous.keys(), 'kernel set')
    for width in WIDTHS:
        key = 'screen' + str(width)
        repair = records['repair' + str(width)]
        require(records[key] == previous[key] and repair['usage'] == [64, 8, 50176, 0]
                and repair['waits'] == ['0x1']
                and repair['opcodes'] == PRE['opcodes'](5, 4, 64, 0), 'serving instructions')


def common_directory(commands):
    require(len(commands) == 3, 'missing weight provenance')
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
    snapshot = P['radix_snapshot'](captures)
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


def diagnostic_files(raw):
    fields = ('binary', 'server_log', 'tool', 'options', 'quota', 'reservation', 'cache',
              'requests', 'exit')
    return {'receipt': {k: raw[k] for k in fields}, 'speeds': {'rows': raw['rows']},
            'shutdown': raw['shutdown']}


def programs(root):
    directories = []
    for tag, control in ((STRICT['PILOT'], STRICT['read']), (PRE['PAIR'], PRE['read']),
                         (PILOT, read)):
        label = tag.removeprefix('pilot-')
        base = root / label / '.q4t-work' / tag / 'http'
        directories.append(base)
        data, modes = control(tag), control(tag + '-modes')
        pinned(root / (label + '-program') / 'q4t', data['binary'])
        pinned(base / 'results.json', data['results_sha256'])
        lines = pinned(base / 'server.log', data['server_log_sha256']).decode().splitlines()
        PRE['launch_record'](root, base, data, lines, modes)
        expected = {'mtp_workspace=0 ': 1, '[prediction]': 0, '[mtp-accept]': 0}
        destroyed = [s for s in lines if 'server_destroyed' in s]
        require(all(sum(k in s for s in lines) == n for k, n in expected.items())
                and len(destroyed) == 1
                and (tag == STRICT['PILOT'] or destroyed == modes['destroyed'])
                and [s for s in lines if s.startswith('[gdn-handoff]')] == modes.get('handoff', [])
                and int((base / 'server.pid').read_text()) == modes['pid'], 'original HTTP markers')
    local_weights(root, directories, PRE['read'](PRE['NUMERIC'])['captures'])
    pinned(root / 'reuse35-program/probe', PROBE)
    require((root / 'reuse35-probe.cu').read_bytes() == (HERE / 'probe.cu.in').read_bytes(),
            'probe source')
    require(PRE['instructions'](root / 'reuse35-program/q4t') == read('resources'), 'SASS')
    profile = root / 'tri35/.q4t-work' / DIAG
    raw = read('trace-run')
    pinned(root / 'profile-reuse35.py', raw['driver'])
    pinned(root / 'run-reuse35-trace.sh', raw['wrapper'])
    pinned(root / 'qwen4_reference_quad.py', raw['tool'])
    pinned(profile / 'trace.nsys-rep', raw['capture'])
    lines = pinned(profile / 'server.log', raw['server_log']).decode().splitlines()
    require(all(sum(k in s for s in lines) == n for k, n in raw['counts'].items())
            and [s for s in lines if s.startswith('[gdn-handoff]')] == raw['handoff']
            and all(s in lines for s in raw['modes']), 'instrumented program markers')
    for name, expected in diagnostic_files(raw).items():
        part = json.loads((profile / (name + '.json')).read_bytes())
        require(part == expected, 'diagnostic ' + name)
    polls = (profile / 'lease/events.jsonl').read_bytes().splitlines(keepends=True)
    require(b''.join(s for s in polls if json.loads(s)['event'] in ('preflight', 'monitor')) ==
            (HERE / 'profile-polls.jsonl').read_bytes(), 'poll events')
    require(extract(profile / 'trace.sqlite') == read('timeline'), 'CUDA export')
    print('original programs, HTTP logs and diagnostic export verified')


def verify():
    for folder, digest in ((SPAN['HERE'], SPAN['MANIFEST']), (STRICT['HERE'], STRICT['MANIFEST']),
                           (COST['HERE'], COST['MANIFEST']), (P['HERE'], P['MANIFEST']),
                           (DUO['HERE'], DUO['MANIFEST']), (PRE['HERE'], PRE['MANIFEST']),
                           (HERE, MANIFEST)):
        entries = HC['PREV']['manifest'](folder, digest)
        other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
        require({f.name for f in folder.iterdir()} - other == entries.keys(), 'receipt scope')
        for name, checksum in entries.items():
            pinned(folder / name, checksum)
    layout()
    require((HERE / 'probe.cu.in').read_bytes() == (PRE['HERE'] / 'probe.cu.in').read_bytes(),
            'unexpected probe change')
    resources(read('resources'), PRE['read']('resources')['tri35'])
    prior, seen = pilots()
    diagnostic(prior, seen)
    print('ordinary repair reuse verified, candidate stopped at pilot')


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
