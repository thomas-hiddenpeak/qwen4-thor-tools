"""Replay the host-only shared-prefix restore observations. Times in ns."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = '2a9a1a9624fe1b01501aec23a5b725c273dc65a1d104139e994e6c3d7ec85ff6'
TIERS = {45049: (204, 374, 1131880448), 204788: (654, 1274, 4916412416)}
BLOCK = 8 << 20


def require(ok, field):
    if not ok:
        raise ValueError(field)


def plan(length):
    """Logical state ranges, contiguous alignment and split hash policy."""
    ranges = []
    for layer in range(40):
        if layer % 4 == 3:
            ranges.extend([length * 2048, length * 256, (length // 4) * 256])
        else:
            ranges.extend([32 * 128 * 128 * 4, 8192 * 3 * 2])
        if layer == 1:
            ranges.append(8192 * 3 * 3 * 2)
    ranges.extend([length * 4] * 3)
    parts = []
    base = split = 0
    for size in ranges:
        for offset in range(0, size, BLOCK):
            data = min(BLOCK, size - offset)
            padded = (data + 4095) // 4096 * 4096
            parts.append([base, padded, data])
            base += padded
            split += padded >= 1 << 20
    require(len(ranges) == 94 and (len(parts), len(parts) + split, base) == TIERS[length],
            'layout')
    return parts


def saves(length):
    remaining = TIERS[length][2]
    previous = 0
    if length == 204788:
        for end in range(8192, 196609, 8192):
            transferred = 10 * (end - previous) * 2048
            yield [previous, end, transferred]
            previous = end
            remaining -= transferred
    yield [previous, 0, remaining]


def stage(line, label):
    name, *values = line.split()
    require(name == label, 'unexpected event')
    return list(map(int, values))


def restore(start, end, layout, host, worker):
    """Do not add pread time to the encompassing Read wait."""
    cursor = start
    issue = read = reply = check = copy = cpu = gap = 0
    for expected, observed, disk in zip(layout, host, worker, strict=True):
        require(observed[:3] == expected and disk[:2] == expected[:2], 'offset or size')
        a, b, c, d = observed[3:]
        p, q, busy = disk[2:]
        require(cursor <= a <= p < q <= b <= c < d <= end and 0 <= busy <= q - p,
                'cross-process ordering or thread time')
        gap += a - cursor
        issue += p - a
        read += q - p
        reply += b - q
        check += c - b
        copy += d - c
        cpu += busy
        cursor = d
    gap += end - cursor
    require(0 < start < end and issue + read + reply + check + copy + gap == end - start,
            'window')
    return dict(total=end - start, before_pread=issue, pread=read, after_pread=reply,
                verification_interval=check, host_copy=copy, remainder=gap, pread_cpu=cpu)


def records(length, host, worker, previous):
    layout = plan(length)
    count, digests, size = TIERS[length]
    expected = list(saves(length))
    n = len(expected)
    require([stage(x, 'save') for x in host[:n]] == expected, 'save sequence')
    require(len(host) == n + 2 + 2 * count and len(worker) == 2 * count,
            'missing or extra block')
    results = []
    for i in range(2):
        row = stage(host[n + i], 'verified')
        require(row[:5] == [length, 94, count, digests, size], 'verification count')
        start, end = row[5:]
        require(start > previous, 'overlapping restores')
        offset = i * count
        calls = [stage(s, 'block') for s in host[n + 2 + offset:n + 2 + offset + count]]
        disk = [list(map(int, s.split())) for s in worker[offset:offset + count]]
        results.append(restore(start, end, layout, calls, disk))
        previous = end
    return previous, results


def limits(lines, previous):
    begin, stop = lines
    space, available_kib, start = map(int, begin.split())
    status, finish = map(int, stop.split())
    require(space >= 16 << 30 and available_kib >= 16 << 20 and status == 0 and
            previous < start < finish <= start + 150_000_000_000, 'resource or time limit')
    return finish


def inventory():
    raw = (HERE / 'SHA256SUMS').read_bytes()
    require(sha256(raw).hexdigest() == MANIFEST, 'manifest')
    expected = {'host.json', 'observer.cpp.in'} | {
        f'{length}-{data}.txt' for length in TIERS for data in ('host', 'worker', 'run')}
    for line in raw.decode().splitlines():
        digest, filename = line.split()
        path = HERE / filename
        require(filename in expected and not path.is_symlink() and
                sha256(path.read_bytes()).hexdigest() == digest, 'evidence identity')
        expected.remove(filename)
    require(not expected, 'missing record')


def main():
    inventory()
    info = json.loads((HERE / 'host.json').read_bytes())
    require(info['arch'] == 'aarch64' and info['model'] == 'NVIDIA Jetson AGX Thor Developer Kit'
            and info['engine'] == '04fbbf36e140003ebaeecdb2c8150593d4ee9d95'
            and info['tools'] == 'a4fb4dc238869efb6713a3960938a0191d57607f'
            and info['source_sha256'] == sha256((HERE / 'observer.cpp.in').read_bytes()).hexdigest()
            and info['empty_after_close'] is True and info['stderr_bytes'] == 0
            and info['order'] == list(TIERS), 'host receipt')
    last_run = last_restore = 0
    for length in info['order']:
        def lines(kind):
            return (HERE / f'{length}-{kind}.txt').read_text().splitlines()
        last_run = limits(lines('run'), last_run)
        last_restore, rows = records(length, lines('host'), lines('worker'), last_restore)
        for row in rows:
            print(length, 'host only (ms)', {k: round(ns / 1e6, 3) for k, ns in row.items()})


if __name__ == '__main__':
    main()
