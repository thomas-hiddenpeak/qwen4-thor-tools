"""Replay the ordinary 35B prefix worker diagnostic offline, without GPU or weights."""
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-prefix-groups-20261231'
PIN = '984b1600b8d9081a05376be3322d2002711a21859306dcd91d454dfeb65f485e'
RUNS = ('A1', 'B1', 'B2', 'A2')
SPAN = 161087488
FIELDS = ('offset size leg before after wall_ns cpu_ns voluntary preempt delay_ns '
          'polls active peak initial_queue reads rmerge rsect rms writes wmerge '
          'wsect wms final_queue busy_ms weighted_ms discards dmerge dsect dms '
          'flushes fms').split()


def check(ok, field):
    if not ok:
        raise ValueError(field)


def digest(path):
    check(path.is_file() and not path.is_symlink(), path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout():
    check(digest(CONTROL / 'worker.cpp.in') ==
          '37d47b88822c2d18f502bc81e6ff66dd532b83175405a22451f1100979affd89', 'fixture')
    path = CONTROL / 'control-calls.txt'
    check(digest(path) == 'c69352d087c3fbed03bd50e1cc64a66980234ac048fcc144b45a46fc6f1c43f7',
          'prior calls')
    return [tuple(map(int, line.split()[:2])) for line in path.read_text().splitlines()[1:]]


def windows(text, paired, ranges):
    header, *lines = text.splitlines()
    legs = 2 if paired else 1
    check(header.split() == FIELDS and len(lines) == 94 * legs and len(ranges) == 94, 'coverage')
    result = []
    position = 0
    for i, line in enumerate(lines):
        row = dict(zip(FIELDS, map(int, line.split()), strict=True))
        offset, size = ranges[i // legs]
        check((row['offset'], row['size'], row['leg']) == (offset, size, i % legs),
              'range or leg')
        check(position == row['before'] == offset + size * row['leg'] and
              row['after'] == offset + size and size > 0 and size % 4096 == 0, 'file growth')
        position = row['after']
        check(min(row.values()) >= 0 and row['wall_ns'] >= row['cpu_ns'] > 0, 'counters')
        check(row['polls'] >= row['active'] and bool(row['peak']) == bool(row['active']),
              'queue samples')
        result.append(row)
    check(position == SPAN, 'span')
    return result


def matched(row):
    # These counters describe the whole drive. Even an exact match is not ownership.
    quiet = ('initial_queue final_queue reads rmerge rsect rms discards dmerge '
             'dsect dms flushes fms').split()
    return (not any(row[key] for key in quiet) and row['writes'] > 0 and
            row['wsect'] * 512 == row['size'])


def timing(text, rows):
    line, end = text.splitlines()
    check(end == 'fixture 4074 ranges 94 digests 134 restore exact', 'restore')
    name, *parts = line.split()
    data = dict(part.split('=', 1) for part in parts)
    check(name == '[session-save-timing]' and len(parts) == len(data), 'timing format')
    for key, value in dict(request='fixture', pool='shared', success=1, valid=1, incremental=0,
                           data_bytes=161056504, disk_bytes=SPAN, file_span=SPAN, reused_bytes=0,
                           pwrite_calls=94, in_write_sha256_calls=94, copy_api_calls=94,
                           publish_calls=1).items():
        check(data[key] == str(value), key)
    save, worker = float(data['wall_ms']), float(data['pwrite_ms'])
    check(math.isfinite(save) and save >= worker >= sum(r['wall_ns'] for r in rows) / 1e6,
          'write times')
    return save


def inventory(names):
    expected = {'observer.cpp.in', 'host.json'} | {
        f'{run}-{part}.txt' for run in RUNS for part in ('windows', 'timing')}
    other = {'README.md', 'verify.py', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    check(set(names) - other == expected, 'unexpected or absent diagnostic artifact')
    return expected


def main():
    manifest = HERE / 'SHA256SUMS'
    check(digest(manifest) == PIN, 'manifest')
    expected = inventory(p.name for p in HERE.iterdir())
    for line in manifest.read_text().splitlines():
        sha, file = line.split()
        check(file in expected and digest(HERE / file) == sha, file)
        expected.remove(file)
    check(not expected, 'missing artifacts')
    host = json.loads((HERE / 'host.json').read_bytes())
    check(host['arch'] == 'aarch64' and 'Thor' in host['model'] and
          host['order'] == list(RUNS) and host['sched_schedstats'] == [0, 0], 'host')
    ranges = layout()
    total = 0
    for run in RUNS:
        paired = run.startswith('B')
        rows = windows((HERE / f'{run}-windows.txt').read_text(), paired, ranges)
        save = timing((HERE / f'{run}-timing.txt').read_text(), rows)
        print(f'{run} save {save:.3f} ms')
        for leg in range(1 + paired):
            group = [row for row in rows if row['leg'] == leg]
            sums = {k: sum(r[k] for r in group) for k in FIELDS}
            total += sums['size']
            match = sum(map(matched, group))
            large = sum(r['wall_ns'] for r in group if r['size'] >= 2**21)
            print(f"  leg {leg} wall {sums['wall_ns']/1e6:.3f} ms CPU {sums['cpu_ns']/1e6:.3f} ms"
                  f" active samples {sums['active']}/{sums['polls']} writes {sums['writes']}"
                  f" matched {match}/94 largest two sizes {large/sums['wall_ns']:.2%}")
    check(total == 966524928, 'write budget')
    print('Host observation only. No inference speed or storage root cause certified.')


if __name__ == '__main__':
    main()
