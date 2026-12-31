"""Replay one ordinary 35B HTTP diagnostic. No benchmark or device access."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sqlite3

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'qwen4-35b-kv-stride-20261231/performance.json'
TRACE = '76ae8a526847149d7c4d45ca71126024448e1f27c6b2cb41c43cc758ac02095f'
WARNINGS = [
    'CUDA device 0: Unified Memory trace is not supported by the current driver version or configuration.',
    'Not all CUDA events might have been collected.',
    'CUDA hardware tracing is not supported on this system. A legacy (software instrumented) trace was collected instead.',
]
FIELDS = ['elapsed', 'covered', 'uncovered', 'gaps_over_10us',
          'first_input_gap', 'malloc_overlap', 'malloc_duration', 'calls']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def interval(start, end, rows, api, step):
    """Partition a half-open window. Count overlapping streams only once."""
    cursor, idle, large = start, 0, 0
    first_gap = overlap = duration = calls = 0
    counts, times = Counter(), Counter()
    previous = None
    for a, b, name, cid in rows:
        require(start <= a < b <= end, 'activity crosses a projection boundary')
        gap = max(0, a - cursor)
        idle += gap
        if gap > 10000:
            large += gap
        if step and name == 'Input' and not counts[name]:
            require(previous and previous[0] == 'MixGateKernel' and gap > 0,
                    'unexpected first GDN predecessor')
            lo = previous[1]
            before, after = api[lo], api[cid]
            require(before[2].startswith('cudaLaunchKernel') and after[2].startswith('cudaLaunchKernel')
                    and before[3] == after[3] and before[1] <= after[0] <= a and lo < cid,
                    'unmatched launches')
            first_gap = gap
            last = before[1]
            for ident in range(lo + 1, cid):
                if ident not in api:
                    continue
                x, y, op, tid = api[ident]
                require(op.startswith('cudaMallocAsync') and tid == before[3]
                        and last <= x < y <= after[0], 'interleaved allocation')
                calls += 1
                duration += y - x
                overlap += max(0, min(a, y) - max(cursor, x))
                last = y
            require(calls == 6, 'allocation count')
        counts[name] += 1
        times[name] += b - a
        if b > cursor:
            cursor, previous = b, (name, cid)
    require(cursor == end and counts['ProjectStored'] == 1, 'vocabulary anchor')
    if step:
        require(counts['Input'] == min(step, 30) and counts['ProjectGdn'] == max(30 - step, 0)
                and counts['Store'] == (2 if step <= 30 else 0)
                and counts['ProjectHcRow'] == 81 and counts['SparseAttentionKernel'] == 10,
                'decode structure')
    return ([end - start, end - start - idle, idle, large, first_gap, overlap, duration, calls],
            counts, times)


def extract(db):
    """Rebuild the public aggregates from the exact private Nsight export."""
    warnings = [r[4] for r in db.execute('SELECT * FROM DIAGNOSTIC_EVENT ORDER BY 1')
                if r[4] in WARNINGS]
    require(warnings == WARNINGS, 'collector warnings')
    api = {}
    for a, b, op, cid, tid in db.execute("""
            SELECT r.start,r.end,s.value,r.correlationId,r.globalTid
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id
            WHERE s.value LIKE 'cudaMallocAsync%' OR s.value LIKE 'cudaLaunchKernel%'"""):
        require(cid not in api, 'ambiguous correlation')
        api[cid] = (a, b, op, tid)
    activities = []
    for kind, name in [('KERNEL', 's.value'), ('MEMCPY', "'MEMCPY'"), ('MEMSET', "'MEMSET'")]:
        join = ' JOIN StringIds s ON k.shortName=s.id' if kind == 'KERNEL' else ''
        for a, b, op, cid, pid, dev, ctx in db.execute(
                f'SELECT k.start,k.end,{name},k.correlationId,k.globalPid,k.deviceId,k.contextId '
                f'FROM CUPTI_ACTIVITY_KIND_{kind} k{join}'):
            require(((pid >> 24) & 0xffffff, dev, ctx) == (202291, 0, 1), 'unexpected GPU context')
            activities.append((a, b, op, cid))
    activities.sort()
    heads = [b for _, b, name, _ in activities if name == 'ProjectStored']
    require(len(heads) == 256, 'incomplete vocabulary sequence')
    offset = 0
    windows = []
    for step, end in enumerate(heads):
        start = heads[step - 1] if step else activities[0][0]
        first = offset
        while offset < len(activities) and activities[offset][0] < end:
            offset += 1
        windows.append(interval(start, end, activities[first:offset], api, step))
    require([item[2] for item in activities[offset:]] ==
            ['ArgmaxBf16ChunkKernel', 'ArgmaxBf16ReduceKernel', 'MEMCPY'], 'post-head tail')
    require(all(c == windows[-1][1] for _, c, _ in windows[31:]), 'steady layer counts')
    groups = {}
    for key, subset in [('first', windows[:1]), ('decode', windows[1:]), ('steady', windows[31:])]:
        counts, times = Counter(), Counter()
        for _, c, t in subset:
            counts.update(c)
            times.update(t)
        groups[key] = {k: [counts[k], t] for k, t in times.most_common()}
    return dict(warnings=warnings, fields=FIELDS, windows=[x[0] for x in windows], groups=groups)


def validate(data):
    require(data['warnings'] == WARNINGS and data['fields'] == FIELDS, 'trace scope')
    windows = data['windows']
    require(len(windows) == 256, 'expected one front and 255 ordinary steps')
    for i, row in enumerate(windows):
        total, covered, idle, large, gap, overlap, duration, calls = row
        require(all(type(x) is int and x >= 0 for x in row)
                and total == covered + idle and covered > 0 and idle >= large >= gap
                and min(gap, duration) >= overlap, 'invalid timeline')
        require((calls == 6 and overlap > 0) if i else not any(row[4:]), 'first input calls')
    for name, subset in [('first', windows[:1]), ('decode', windows[1:]), ('steady', windows[31:])]:
        group = data['groups'][name]
        require(group['ProjectStored'][0] == len(subset)
                and sum(r[1] for r in subset) <= sum(x[1] for x in group.values()),
                'group coverage')
        if name != 'first':
            require(group['Input'][0] + group.get('ProjectGdn', [0])[0] == len(subset) * 30,
                    'linear layers')


def check_run(run, ref, port):
    require(run['binary'] == ref['binary'] == '4feab92d9e0a14b13e51b9d74e1708c77fe04cf53dd8c9df2540d4dd2713d960'
            and ref['workspace'] == '9a8bc55415f7993db083fb53d0ff6e45d406b520'
            and run['workspace'] == '51fe7c4507108f4331bb6f14b4f46414ec5fe81e'
            and run['sqlite'] == TRACE and run['evalscope'] == ref['evalscope'], 'run identity')
    old = ref['server']['argv'].copy()
    old[0], old[5] = '$BINARY', port
    require(run['server']['argv'][5:] == old and '--no-mtp' in old
            and run['server']['removed_environment'] == {}
            and run['mode'] == ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
            and run['scope'] == dict(regression_diagnosis=False, performance_acceptance=False,
                                     expected_inputs={'4096': 4075})
            and run['exit'] == dict(completed=1, failure=None, shutdown=0, launcher=0,
                                    trace_exports_complete=True), 'server or trace scope')
    row, = run['results']
    prior = ref['rows'][3]
    require(row['success'] == 1 and row['output_tokens'] == prior['actual_output'] == 256
            and row['input_tokens'] == prior['actual_input'] == 4075
            and row['length'] == prior['length'] == 4096 and row['finish'] == ['length']
            and all(row[k] == prior[k] for k in ['model', 'prompt_sha256', 'output_sha256']),
            'HTTP response mismatch')
    reservation, quota = run['reservation'], run['quota']
    require(reservation['status'] == 'PASS' and reservation['finalized'] is True
            and reservation['allocated'] == reservation['freed'] == 1289
            and quota['enabled'] and not quota['poisoned']
            and all(quota[k] == 0 for k in ('charged_bytes', 'live_bytes', 'pending_bytes',
                                           'unknown_bytes', 'contract_failures', 'backend_failures')),
            'cleanup')


def check_lease():
    record = json.loads((HERE / 'trace-plain-lease.json').read_bytes())
    start, stop = json.loads((HERE / 'trace-plain-window.json').read_bytes())
    raw = (HERE / 'trace-plain-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    verify = runpy.run_path(str(HERE.parents[2] / 'tools/evalscope/nvml_process_query.py'))
    verify['verify_lease_samples'](record, samples)
    require(record['retained_samples_sha256'] == sha256(raw).hexdigest()
            and record['retained_samples'] == len(samples) == 42
            and record['lock_path'] == 'gpu-exclusive.lock' and record['external_lease'] is False
            and record['performance_acceptance'] is False and record['poll_interval_seconds'] == 1
            and record['nvml_worker_lifetime'] == 'lease'
            and start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and stop['status'] == 'COMPLETED'
            and start['pid'] == stop['pid'] == record['finished']['pid']
            and start['monotonic'] < stop['monotonic'] <= record['finished']['monotonic']
            <= start['monotonic'] + 520, 'exclusive diagnostic bounds')
    last = start['monotonic']
    for sample in samples:
        require(sample['device_count'] == 1 and sample['pids'] in ([], [202291])
                and last < sample['monotonic'] <= stop['monotonic'], 'GPU owner')
        last = sample['monotonic']
    events = [json.loads(line) for line in (HERE / 'trace-plain-events.jsonl').read_bytes().splitlines()]
    polls = [e for e in events if e['event'] in ('preflight', 'monitor')]
    # This diagnostic completed between polls. The final poll is a live
    # sample, not proof of cleanup. Check the independent exit records.
    require([s['pids'] for s in samples] == [[]] * 5 + [[202291]] * 37
            and events[0] == start and events[-1] == stop and len(polls) == len(samples)
            and all(s['monotonic'] <= e['monotonic'] <= stop['monotonic']
                    and not e['conflicts'] and not e['unreadable_processes']
                    for s, e in zip(samples, polls)), 'lease observation')
    return record['command'][-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='private original SQLite export, read only')
    args = parser.parse_args()
    run = json.loads((HERE / 'run.json').read_bytes())
    data = json.loads((HERE / 'trace.json').read_bytes())
    require(sha256(PREVIOUS.read_bytes()).hexdigest() == run['acceptance_sha256'], 'prior run')
    check_run(run, json.loads(PREVIOUS.read_bytes()), check_lease())
    validate(data)
    for name, digest in (
        ('trace-plain-events.jsonl', '0e95a64a4e299e8e64c39ec123b925c886e69b624094c26abebac1656a71bbb1'),
        ('run.json', 'c8356f4779cb710c28b84c296f81bb90dec9c54203ebdbf48093b68aa4263eed'),
        ('trace.json', 'dc5492485c91a5e3a527e1790a24b87027c3ae3c2bc022433dd899fac0894081'),
        ('trace-plain-lease.json', 'ab4c75cdea6c2ebaca83b61ddeab1706119b225a8d72ae96aa5867466c62f078'),
        ('trace-plain-window.json', 'c1cc68aff04f295cb3ad6f4ce07983270006553c34d302322efb33ee354a6c97'),
    ):
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    if args.trace:
        require(sha256(args.trace.read_bytes()).hexdigest() == TRACE, 'unrecognized trace')
        uri = args.trace.resolve().as_uri() + '?mode=ro&immutable=1'
        with closing(sqlite3.connect(uri, uri=True)) as db:
            require(extract(db) == data, 'private trace diverges')
    for start in (1, 31):
        rows = data['windows'][start:]
        print(len(rows), 'ordinary steps, mean ms', dict(zip(
            FIELDS[:-1], [round(sum(x) / len(rows) / 1e6, 6) for x in zip(*rows)])))


if __name__ == '__main__':
    main()
