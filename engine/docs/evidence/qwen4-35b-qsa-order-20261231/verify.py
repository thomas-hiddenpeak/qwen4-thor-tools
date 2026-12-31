"""Replay a diagnostic trace and the ordinary 35B sparse attention gates."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sqlite3
import subprocess


TRACE = '08a41759b916704c84fc23b5dbd9ea6aca70acd5b361d78563e0ff93e9e45fdc'
PID = 398334
WARNINGS = [
    'CUDA device 0: Unified Memory trace is not supported by the current driver version or configuration.',
    'Not all CUDA events might have been collected.',
    'CUDA hardware tracing is not supported on this system. A legacy (software instrumented) trace was collected instead.',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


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
    for stage, subset in [('first', slices[:1]), ('build', slices[1:17]),
                          ('steady', slices[17:])]:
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


HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-row-pair-20261231'
ROOT = '$ENGINE/.q4t-work/short-35-20261230'
PARENT = runpy.run_path(str(CONTROL / 'verify.py'))


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def validate_timeline(trace):
    w = trace['windows']
    require(len(w) == len(trace['layers']) == 256 and trace['warnings'] == WARNINGS
            and trace['after'] == ['ArgmaxBf16ChunkKernel', 'ArgmaxBf16ReduceKernel', 'MEMCPY'],
            'unexpected trace extent or warnings')
    for step, ((elapsed, covered, idle, gaps), counts) in enumerate(zip(w, trace['layers'])):
        build = int(0 < step <= 16)
        views = min(step, 16)
        require(elapsed == covered + idle and covered > 0 and idle >= gaps >= 0
                and counts == [views, 30 - views, build, build, 10], 'decode window')
    for phase, lo, hi in [('first', 0, 1), ('build', 1, 17), ('steady', 17, 256)]:
        ops = trace['stages'][phase]
        required = ['Input[386,1,1]', 'ProjectGdn[386,1,1]', 'Store[4096,1,1]',
                    'Store[8192,1,1]', 'SparseAttentionKernel[1,2,1]']
        for i, op in enumerate(required):
            require(ops.get(op, [0])[0] == sum(r[i] for r in trace['layers'][lo:hi]),
                    'activity counts')
        require(ops['ProjectStored'][0] == hi - lo
                and all(n > 0 and ns > 0 for n, ns in ops.values())
                and sum(ns for _, ns in ops.values()) >= sum(row[1] for row in w[lo:hi]),
                'incomplete kernel accounting')
    first = trace['stages']['first']
    require(first['SparseAttentionKernel[4096,2,1]'][0] == 30
            and first['SparseAttentionKernel[4095,2,1]'][0] == 10, '16K prefill chunks')
    print('255 steps, mean elapsed, covered, uncovered and gaps >10us (ms)',
          [sum(row[i] for row in w[1:]) / 255e6 for i in range(4)])
    for phase, count in [('build', 16), ('steady', 239)]:
        top = sorted(((ns / count / 1e6, k) for k, (_, ns) in trace['stages'][phase].items()),
                     reverse=True)[:12]
        print(phase, [(k[:30], round(t, 4)) for t, k in top])


def environment(workspace, stage):
    home = f'{ROOT}/{workspace}/.q4t-work/{stage}/isolated-home'
    return ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state']


def trace_status(record, finish, run):
    # The wrapper failed even though the final service log proves release.
    require(record['status'] == finish['status'] == 'COMMAND_FAILED'
            and record['child_returncode'] == 1 and run['exit'] == 0
            and run['shutdown'] == dict(launcher=0, shutdown=0)
            and run['driver_error'] == 'ValueError: not enough values to unpack (expected 1, got 0)'
            and run['exit_mtime_ns'] < run['log_mtime_ns'] < run['lease_mtime_ns'],
            'preserve the failed driver and late shutdown log')
    q = run['quota']
    last = run['reservation'][-1]
    require([x['event'] for x in run['reservation']] ==
            ['prepared', 'startup_complete', 'finalized']
            and all(x['status'] == 'PASS' and x['count'] == 1289 and not x['release_unknown']
                    for x in run['reservation'])
            and last['count'] == last['allocated'] == last['freed'] == 1289
            and q['event'] == 'server_destroyed' and q['enabled'] and not q['poisoned']
            and q['peak_bytes'] == 25550820640 and not any(q[k] for k in
                ('live_bytes', 'pending_bytes', 'charged_bytes', 'unknown_bytes', 'entries',
                 'byte_rejections', 'entry_rejections', 'stream_rejections',
                 'contract_failures', 'backend_failures')),
            'offline release accounting')


def trace_lease(run):
    record = read('trace-lease')
    raw = (HERE / 'trace-queries.jsonl').read_bytes()
    samples = [json.loads(s) for s in raw.splitlines()]
    events = [json.loads(s) for s in (HERE / 'trace-events.jsonl').read_bytes().splitlines()]
    polls = [e for e in events if e['event'] in ('monitor', 'preflight')]
    start, stop = events[0], events[-1]
    trace_status(record, stop, run)
    lo, hi = start['monotonic'], stop['monotonic']
    expected = environment('real16', 'profile-real16') + [
        '$ENGINE/tools/evalscope/.venv/bin/python', '-IB', ROOT + '/profile-real16.py',
        '--port', '48167']
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == record['finished']['pid']
            and lo < hi <= record['finished']['monotonic'] <= lo + 520
            and record['lock_path'] == 'gpu-exclusive.lock' and not record['external_lease']
            and not record['performance_acceptance'] and record['command'] == expected
            and record['compute_backend'] == 'nvml' and record['nvml_worker_lifetime'] == 'lease'
            and record['poll_interval_seconds'] == 1 and record['retained_samples'] == 43
            and sha256(raw).hexdigest() == record['retained_samples_sha256']
            and [s['pids'] for s in samples] == [[]] * 5 + [[PID]] * 38
            and [p['event'] for p in polls] == ['preflight'] + ['monitor'] * 42
            and all(p['pid'] == start['pid'] for p in polls), 'diagnostic isolation')
    # Check the monitor independently. verify_lease_samples intentionally
    # rejects all failed commands, including this failed diagnostic.
    query = runpy.run_path(str(HERE.parents[2] / 'tools/evalscope/nvml_process_query.py'))
    session = record['nvml_session']
    require(session['status'] == 'OK' and session['worker_reaped']
            and session['worker_returncode'] == 0 and session['completed_queries'] ==
            session['queries'] == 43, 'NVML lifecycle')
    seen = set()
    for i, row in enumerate(samples + [session['shutdown']]):
        require(row['worker_pid'] == session['worker_pid'] and row['worker_lifetime'] == 'lease'
                and row['status'] == 'OK' and row['request_id'] not in seen, 'NVML identity')
        seen.add(row['request_id'])
        if i == 43:
            require(row['operation'] == 'shutdown' and row['api_calls'] == ['shutdown'],
                    'NVML shutdown')
        else:
            query['fresh_sample'](row, row['api_calls'], i == 0)
            poll = polls[i]
            require(row['device_count'] == 1 and row['operation'] == 'query'
                    and lo < row['monotonic'] <= poll['monotonic'] < hi
                    and not poll['conflicts'] and not poll['unreadable_processes'],
                    'monitor observations')
            lo = poll['monotonic']
    return record['finished']['monotonic']


def trace_review(path):
    trace = read('timeline')
    run = read('trace-run')
    end = trace_lease(run)
    validate_timeline(trace)
    if path:
        require(trace == extract(path), 'different local trace')
    base = PARENT['read']('natural')
    reference = json.loads((HERE.parent / 'qwen4-35b-staging-20261230/plain.json').read_bytes())
    a, = run['rows']
    b, = [x for x in base['rows'] if x['length'] == 16384 and x['index'] == 2]
    c, = [x for x in reference['rows'] if x['length'] == 16384 and x['index'] == 2]
    req, = run['requests']
    require(run['trace'] == TRACE and run['workspace'] ==
            '27e7d69b84ae3cd9957542aea74fe63ee4e61083'
            and run['driver'] == '4aff284ce3a37f06247baf8a25c2d35c9f21a4b2f27a59636f6de735c7473d7c'
            and run['binary'] == base['server']['binary'] == PARENT['CANDIDATE'][2]
            and run['tool'] == base['server']['tool'] and run['options'] ==
            base['server']['options'] and '--no-mtp' in run['options']
            and run['modes'][::2] == control('natural-modes')['lines']
            and run['modes'][1::2] == control('natural-modes')['storage'] +
            control('natural-modes')['views'][:1]
            and run['modes'][3] == '[35b] gdn_decode_views layers=16 front=134435072 '
            'slot=50725120 workspace=958726144', 'trace identity or mode')
    require(all(a[k] == b[k] == c[k] for k in ('length', 'index', 'kind', 'input_sha256',
                                                  'source_sha256'))
            and all(a['q4t'][k] == b['q4t'][k] for k in ('output_sha256', 'input_sha256',
                                                          'finish', 'prompt_tokens',
                                                          'completion_tokens'))
            and a['q4t']['completion_tokens'] == 256 and a['entry'] == b['entry']
            and req['id'] == a['q4t']['request_id'] and req['outcome'] == 'success'
            and req['released'] == '1'
            and [(r['event'], r['prefix'], r['error']) for r in run['cache']] ==
            [('restore', '0', 'none'), ('save', '16383', 'none')], 'natural input or response')
    print('16K trace retained as COMMAND_FAILED. HTTP output and final release verified offline.')
    return end


BASE = '66f0c70b104853fe87676c3279d73dab0c2d1f1e'
FIRST = ('906385941629488e9b6be383d2ed4b6b05dcc5b5',
         'd3133aa6a546f0599824f324aad7682cb442ed41',
         '28067625393168c3e72b4062f7e2986a738bf3b7aebaa63aa3e9527d18c541ec')
CANDIDATE = ('db0c752f50a9cfa97621b6cd2d7745b8deb8ef13',
             'f9968b029f5222a7ec65cb1e7f0d05020196cbaa',
             '5dbfcd25634d1b7da6856926cc0f4b321b1a50bf84f23146b5ce9aca7ba2a2fc')
PROBES = {
    'qsaorder': '00c724de627f17304c63774c3d06049a8df877ae2c3e00c4f43c2355adbb9f39',
    'qsapipe': '8ba1e0a64dc1fb5f9071ca34341e74c72bd3272105289b55fed8601201e8531a',
}
PREV, PRIOR, CHECK, Q, TILES, STORE, B, SHADOW = (
    PARENT[k] for k in ('PREV', 'PRIOR', 'CHECK', 'Q', 'TILES', 'STORE', 'B', 'SHADOW'))
CHECK.HERE = HERE
CHECK.PROGRAMS.update(qsaorder=FIRST, qsapipe=CANDIDATE)
control = PARENT['read']
five = PARENT['five']


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args], text=True).splitlines()

    common = {'src/model/full_attention.cu', 'tools/verify/qsa_35b_exact.cu',
              'docs/STATUS.md', 'docs/log/2026-12-31.md'}
    for parent, child, changed in [
            (BASE, FIRST[0], {'src/model/qsa_ordered_row.cuh'}),
            (FIRST[0], CANDIDATE[0], {'src/model/qsa_prefill_pipeline.cuh',
                                       'cmake/ChatProtocolIdentity.cmake'})]:
        require(git('rev-parse', child + '^') == [parent] and
                set(git('diff', '--name-only', parent, child)) == common | changed,
                'attention source scope')
    require(not git('diff', '--name-only', PARENT['CANDIDATE'][0], BASE, '--',
                    'src', 'include', 'cmake', 'CMakeLists.txt'), 'strict source identity')
    print('Both candidate revisions and the unchanged strict control verified')


def check_programs(folder):
    def file(name, binary, expected):
        path = folder / (name + '-program') / binary
        require(sha256(path.read_bytes()).hexdigest() == expected, path)

    file('rowpair', 'q4t', PARENT['CANDIDATE'][2])
    for name in PROBES:
        file(name, 'q4t', CHECK.PROGRAMS[name][2])
        file(name, 'q4t_qsa_35b_exact', PROBES[name])
    observed = read(NUMERIC)
    for binary, key in [('score', 'score_program'), ('compare', 'scan_program'),
                        ('q4t_text_capture', 'binary'), ('q4t_capture_expanded', 'expanded')]:
        file('qsapipe', binary, observed[key])
    compare = runpy.run_path(str(HERE.parent / 'qwen4-35b-split-mask-20261231/verify.py'))
    actual = {key: compare['compare_elf']((folder / 'rowpair-program' / key).read_bytes(),
                                          (folder / 'qsaorder-strict' / key).read_bytes())
              for key in ('q4t', 'q4t_text_capture')}
    require(actual == read('strict-rebuild'), 'strict rebuild identity')
    print('Nine retained programs and both strict rebuilds verified')


def check_probe(name, output):
    dim = 16 * 256
    rows = 3 * 25 * 2
    lines = ['35B QSA passed 3 seeds, 25 lengths, single and paired slots']
    if name == 'qsapipe':
        lines.append(f'pipelined rows={rows} outputs={rows * dim} guards=pass')
    lines.append(f'ordered rows={rows * 2} outputs={rows * 2 * dim} guards=pass scratch=2394240')
    require(output == lines, 'attention comparison or guards')


def probe(name, previous):
    tag = 'probe-' + name
    record, port = CHECK.exclusive(tag, 120, [], previous)
    obs = read(tag)
    child = obs['child']
    require([obs['source'], obs['workspace']] == list(CHECK.PROGRAMS[name][:2])
            and obs['binary'] == PROBES[name] and record['command'] ==
            environment(name, tag) + [f'{ROOT}/{name}-program/q4t_qsa_35b_exact',
                                      '--port', port], 'probe identity')
    start, stop = read(tag + '-window')
    polls = [json.loads(s) for s in (HERE / (tag + '-queries.jsonl')).read_bytes().splitlines()]
    # Both short probes ran without an observed compute PID. Check their
    # child launch and the lease, without inventing a sampled context.
    require(child['event'] == 'child_started' and child['pid'] == start['pid'] == stop['pid']
            and child['child_pid'] > 0 and child['child_pid'] != start['pid']
            and len(polls) == 3 and all(row['pids'] == [] for row in polls)
            and start['monotonic'] < polls[0]['monotonic'] < child['monotonic']
            < polls[1]['monotonic'] < polls[2]['monotonic'] < stop['monotonic'],
            'probe interval')
    check_probe(name, obs['lines'])
    return record['finished']['monotonic']


def pilot(variant, ids, previous, cold=False):
    prefix = 'cold-' if cold else 'pilot-'
    tag = prefix + variant
    tiers = [45056] if cold else [1024, 4096]
    count = 3 * len(tiers)
    base = control(prefix + 'rowpair')
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary(variant, data, info)
    require(not info['early'] and not info['layer_save'] and not info.get('waves')
            and 'gdn_storage' not in info,
            'unexpected storage path')
    before, after = base['rows'], data['rows']
    STORE['paired_ids'](before, after, set(), count)
    STORE['record_ids'](after, ids, count)
    SHADOW['check_views'](info['views'], count)
    Q['cache_window'](after)
    TILES['check_streams'](after)
    TILES['check_plan'](data, base, cold)
    CHECK.RUN.OLD['cleanup'](data)
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'] == base['reservation'] and
            data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rec, port = CHECK.exclusive(tag, 320 if cold else 520, [(info['server_pid'], after)], previous)
    expected = TILES['pilot_command'](tag)
    expected[-2] = f'{ROOT}/rowpair/.q4t-work/{prefix}rowpair/http/results.json'
    argv = list(base['server']['argv'])
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'HTTP invocation')
    # Apply the same short HTTP gates as the prior ordinary decode decision.
    result = PREV['decide'](before, after, tiers)
    require(result == read(tag + '-result'), 'pilot arithmetic')
    return PRIOR['misses'](result, not cold), rec['finished']['monotonic']


NUMERIC = 'numeric-qsapipe'
VALIDATION = 'qsapipe-validation'
STAGING = PREV['STAGING']
PROGRAM = STAGING['HC']['rules']()
PROGRAM.HERE = HERE
PROGRAM.OLD['RUNNER'] = PREV['PROGRAM'].OLD['RUNNER']
PROGRAM.PROGRAM['qsapipe'] = CANDIDATE[2]
PROGRAM.WORKSPACE['qsapipe'] = CANDIDATE[1]


def stage_command(tag, record, port):
    home = f'{ROOT}/qsapipe/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-qsapipe', VALIDATION: 'full-qsapipe'}[tag]
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{ROOT}/{driver}.py', CANDIDATE[2], '--port', port],
            'stage driver or binary')


check_scores = PARENT['check_scores']
processes = PARENT['processes']
retrievals = PARENT['retrievals']


def diagnostics(previous):
    lease, port = CHECK.exclusive(NUMERIC, 900, [], previous)
    stage_command(NUMERIC, lease, port)
    samples = [json.loads(line) for line in
               (HERE / (NUMERIC + '-queries.jsonl')).read_bytes().splitlines()]
    obs = read(NUMERIC)
    processes(read(NUMERIC + '-window'), samples, obs['processes'])
    base = control('numeric-rowpair')
    for k in ('capture_source', 'mix_source', 'scan_source', 'reference_script',
              'hc', 'gdn', 'capture', 'captures', 'comparison', 'storage', 'views'):
        require(obs[k] == base[k], k)
    require(obs['score_source'] == sha256((HERE / 'score.cu.in').read_bytes()).hexdigest(),
            'score probe source')
    check_scores(obs['score'])
    cpu = obs['comparison']
    require(cpu['first'] == cpu['native_first'] == 11751
            and cpu['second'] == cpu['native_second'] == 13, 'two greedy CPU choices')
    for k in ('expanded', 'binary', 'driver', 'scan_program', 'score_program', 'contracts'):
        require(re.fullmatch('[0-9a-f]{64}', obs[k]), k)
    require((HERE / 'contracts.txt').read_bytes() == (CONTROL / 'contracts.txt').read_bytes(),
            '61 text cases')
    require(len(obs['captures']) == 45 and obs['gdn']['cases'] == 36 and
            obs['gdn']['mismatches'] == obs['gdn']['nonfinite'] == 0 and
            all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'GDN, captures and CPU threshold')
    print('156 score cases, 45 captures, 36 GDN cases, CPU and text contracts passed')
    return lease['finished']['monotonic']


def validation(previous, ids):
    tasks = retrievals(lambda name: (HERE.parent / name).read_bytes())
    servers = []
    ports = []
    for tag, batch in [('small', tasks[:9]), ('long', tasks[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = control(tag)
        CHECK.ordinary('qsapipe', data, info)
        SHADOW['check_views'](info['views'], 15 if batch is None else 0)
        require(B['ARENA']['peak'](parent, data) <= 0 and all(
                parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity',
                                               'runner', 'evalscope', 'reservation'))
                and data['server_log_sha256'] != parent['server_log_sha256']
                and data['results_sha256'] != parent['results_sha256'], 'validation conditions')
        before = PARENT['PROGRAM'].http(tag, 'rowpair')
        after = PROGRAM.http(tag, 'qsapipe')
        STORE['paired_ids'](before, after, ids, 15 if batch is None else len(batch))
        require(all((x['prompt_sha256'], x['output_sha256']) ==
                    (y['prompt_sha256'], y['output_sha256'])
                    for x, y in zip(before, after, strict=True)), 'validation I/O')
        if batch is not None:
            require(PROGRAM.OLD['quality'](before, batch) == PROGRAM.OLD['quality'](after, batch)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        require(not info['layer_save'], 'unexpected layer writes')
        require(not info['waves'], 'unexpected checkpoint transfer')
        PREV['check_writes'](info['early'], after, tag)
        servers.append((info['server_pid'], after))
        ports.append(data['server']['argv'][5])
    lease, port = CHECK.exclusive(VALIDATION, 4800, servers, previous)
    stage_command(VALIDATION, lease, port)
    # Only the first launch inherits the lease port. The driver requests
    # a fresh loopback port for each subsequent server under the same lease.
    require(ports[0] == port and len(set(ports)) == len({p for p, _ in servers}) == 3
            and all(p.isdecimal() and 0 < int(p) < 65536 for p in ports),
            'validation endpoints')
    result = five(before, after)
    require(result == read(VALIDATION + '-result'), 'five-tier HTTP decision')
    print('11 retrievals and 15 performance streams verified', result['misses'])
    return result['misses'], lease['finished']['monotonic']



def pilots(path):
    previous = trace_review(path)
    ids = set()
    first, previous = pilot('qsaorder', ids, previous)
    require(first == {'1024': ['uncached first token'], '4096': []}, 'preserve first stop')
    previous = probe('qsaorder', previous)
    second, previous = pilot('qsapipe', ids, previous)
    require(not any(second.values()), 'second short gates')
    previous = probe('qsapipe', previous)
    cold, previous = pilot('qsapipe', ids, previous, True)
    require(not any(cold.values()) and len(ids) == 15, '44K gates or response identity')
    return diagnostics(previous), ids


MANIFEST = '4ea8442f0ed631226f5151b40f1555dbbc72e0de8ae3788ae61c2be56c3cfa94'


def inventory(names, expected):
    extras = {'README.md', 'verify.py', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require(set(names) - extras == expected, 'evidence scope')


def evidence():
    manifest = HERE / 'SHA256SUMS'
    require(sha256(manifest.read_bytes()).hexdigest() == MANIFEST, 'manifest identity')
    expected = set()
    for line in manifest.read_text().splitlines():
        digest, file = line.split()
        path = HERE / file
        require(path.parent == HERE and path.is_file() and not path.is_symlink() and
                file not in expected and sha256(path.read_bytes()).hexdigest() == digest, file)
        expected.add(file)
    inventory((p.name for p in HERE.iterdir()), expected)


def restore_times(row, prefix):
    record, = row['cache']
    require(record['event'] == 'restore' and record['source'] == 'shared'
            and record['prefix'] == prefix and record['layout'] == 'target'
            and record['error'] == 'none', 'unexpected prefix hit')
    ms = record['ms']
    first = 1000 * row['ttft']
    elapsed = 1000 * row['latency']
    require(0 < ms < first < elapsed and elapsed < float('inf'), 'restore timing')
    return [ms, first - ms, elapsed - first]


def verify_stop(misses, before, after):
    # Differences locate the wait. Keep every millisecond in the HTTP gates.
    require(misses == [[204800, 'median total']], 'preserve 200K stop')
    for tier, prefix in [(4096, 4074), (8192, 8158), (45056, 45049), (204800, 204788)]:
        a, b = ([row for row in items if row['length'] == tier] for items in (before, after))
        require(len(a) == len(b) == 3, 'missing tier')
        for i in (1, 2):
            old, new = restore_times(a[i], prefix), restore_times(b[i], prefix)
            io, other, decode = [y - x for x, y in zip(old, new)]
            if tier == 204800:
                require(io > 4900 and 0 < other < 1 and decode < -400,
                        '200K hit decomposition changed')
                print('200K hit', i, 'restore, other first-token time, after first token (ms)',
                      [round(x, 3) for x in (io, other, decode)])
            else:
                require(io < 0, 'unexpected earlier restore time')
    require(sum(y['latency'] < x['latency'] for x, y in zip(before, after, strict=True)) == 13,
            'per-request totals')


def verify(path=None):
    evidence()
    PARENT['evidence']()
    previous, ids = pilots(path)
    misses, _ = validation(previous, ids)
    verify_stop(misses, control('performance')['rows'], read('performance')['rows'])
    strict = read('strict-rebuild')
    require(strict['q4t']['original'] == PARENT['CANDIDATE'][2] and
            strict['q4t_text_capture']['original'] == control('numeric-rowpair')['binary'] and
            all(len(row['segments']) == 2 for row in strict.values()), 'strict baseline')
    print('Stop before natural-text timing. Keep the original ordinary engine.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--trace', type=Path, metavar='SQLITE')
    parser.add_argument('--programs', type=Path, metavar='DIR')
    args = parser.parse_args()
    verify(args.trace)
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
