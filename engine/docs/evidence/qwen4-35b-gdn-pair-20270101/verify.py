"""Replay the no-speculation, paired GDN projection experiment offline."""

import argparse
import json
from pathlib import Path
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
PREV = runpy.run_path(str(HERE.parent / 'qwen4-35b-known-rows-20270101/verify.py'))
PRIOR = PREV['PRIOR']
BASE, RUN, GDN, require, pinned = (
    PRIOR[key] for key in ('BASE', 'RUN', 'GDN', 'require', 'pinned'))
PARENT = '96d948f8c41f49d861d5d5539ebee2bd74f15260'
SOURCE = '32dd70e840ce2e6da3079b09473cdeecb8877f76'
WORKSPACE = '18d18ab228f5b7f76a46d17acf7e0b6c3f6c7c47'
BINARY = 'e7005ea9a8c6efa8bcd5a876076909fdc3fbd53772497d58c27030e42a7b4b77'
PROBE = '1f5617e1e019251ccbaa40ee545a2f0044fbd7234db9e1a237a5d4c4cef63b95'
MANIFEST = 'f7ce1ed422a7794d58733e0ef58db6b0554be35d110283d89b1f9c28a22cf5fb'
STUDY = '[study] gdn_pair=1 k=2048 qkv=8192 z=4096 tile=128x128 sample=16'
PILOT, TEST = 'pilot-twinproj', 'probe-twinproj'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def expected_command(tag, port):
    require(tag in (PILOT, TEST), 'unexpected stage')
    cmd = PRIOR['expected_command'](tag.replace('twinproj', 'viewall'), port)
    cmd.insert(4, 'Q4T_STUDY_GDN_PAIR=1')
    return [x.replace('viewall', 'twinproj') for x in cmd]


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
        child = read(tag)['child']
        require(tag == TEST and child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] < hi and child['child_pid'] > 0
                and all(s['monotonic'] >= child['monotonic'] for s in samples if s['pids']),
                'probe child')
        GDN['ordered_pids'](samples, lo, hi, [child['child_pid']])
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def compare(before, after):
    tiers = [1024, 4096]
    gains = RUN.OLD['comparison'](before, after, tiers)
    failures = []
    for n in tiers:
        a, b = ([r for r in rows if r['length'] == n] for rows in (before, after))
        require(len(a) == len(b) == 3, 'tier sample count')

        def cold(rows):
            return median(r['ttft'] for r in rows) if n == 1024 else rows[0]['ttft']

        if cold(b) > .95 * cold(a):
            failures.append((n, 'cold'))
        if gains[n] < 0:
            failures.append((n, 'decode'))
        if b[0]['latency'] >= a[0]['latency']:
            failures.append((n, 'first'))
        if median(r['latency'] for r in b) >= median(r['latency'] for r in a):
            failures.append((n, 'median'))
    return gains, failures


def pilot():
    seen = set()
    old, server, port = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    finish, endpoint = PRIOR['lease']('pilot-viewbase', 0, 520, [server])
    require(endpoint == port, 'control endpoint')
    data, meta = read(PILOT), read(PILOT + '-modes')
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['binary'] == BINARY and data['runner'] == PREV['RUNNER']
            and meta['lines'] == PRIOR['OLD']['MODES'] and meta['study'] == [STUDY]
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and meta['storage'] == PRIOR['read']('pilot-viewbase-modes')['storage']
            and meta['views'] == [PRIOR['marker']('viewbase')] * 6, 'binary, modes or GDN layout')
    PRIOR['check_capacity'](data)
    require(all(data[k] == old[k] for k in
                ('build_cache', 'evalscope', 'plan', 'exit', 'capacity', 'reservation'))
            and BASE['ARENA']['peak'](old, data) <= 0, 'schedule or capacity')
    argv = old['server']['argv'][:]
    argv[5] = data['server']['argv'][5]
    require(data['server'] == dict(old['server'], argv=argv,
            effective_q4t_environment={'Q4T_STUDY_GDN_PAIR': '1'})
            and '--no-mtp' in argv, 'server command')
    rows = data['rows']
    PRIOR['TILES']['check_streams'](rows)
    PRIOR['READ']['STORE']['record_ids'](rows, seen, 6)
    RUN.OLD['cache_paths'](rows, quality=False)
    RUN.OLD['performance'](rows, [1024, 4096], 3)
    for x, y in zip(old['rows'], rows, strict=True):
        require(all(x[key] == y[key] for key in ('length', 'actual_input', 'actual_output',
                'finish', 'prompt_sha256', 'output_sha256')), 'request or completion')
    finish, port = lease(PILOT, finish, 520, [(meta['pid'], rows)])
    require(port == argv[5] and len(seen) == 12, 'endpoint or replayed response')
    gains, failed = compare(old['rows'], rows)
    require(failed == [(4096, 'decode'), (4096, 'median')], 'pilot decision')
    print('decode gains', gains, 'misses', failed)
    print('4K save ms (included)', old['rows'][3]['cache'][-1]['ms'], rows[3]['cache'][-1]['ms'])
    return finish


def check_cases(cases):
    schedule = [('random', m) for m in (128, 129, 257, 512)]
    schedule += [(name, 128) for name in
                 ('half_ulp', 'signed', 'grouped', 'shifted', 'repeated', 'inside')]
    total = 0
    for (label, m), case in zip(schedule, cases, strict=True):
        widths = [8192, 4096]
        tiles = 96 * ((m + 127) // 128)
        require((case['label'], case['m']) == (label, m) and case['k'] == 2048
                and case['widths'] == widths and case['guards'] is True
                and case['scratch'] == ((12288 + m + 1) & ~1) * 4 + m * 1536
                and case['flags'] == case['trace'] == 0 and case['missed'] == [0, 0],
                'probe dimensions, guards, masks, trace or ordered values')
        require(0 < case['multi'] <= tiles and 2 * case['multi'] <= case['batches']
                <= tiles + 7 * case['multi'], 'repair queue')
        for width, raw, redo in zip(widths, case['raw'], case['redo'], strict=True):
            require(0 < raw <= redo <= width * m, 'raw differences or repairs')
            total += width * m
            if label in ('signed', 'grouped', 'shifted', 'repeated'):
                require(raw == redo == width * m and case['multi'] == tiles
                        and case['batches'] == 8 * tiles, 'dense repairs')
    return total


def sources(engine):
    def rev(ref):
        return subprocess.check_output(['git', '-C', engine, 'rev-parse', '--verify', ref],
                                       text=True).strip()
    require(rev(SOURCE + '^') == PARENT, 'research parent')
    for name, expected in [('src', '81fc2bbfa5f6005c3b35e5ad8f49f8de1db86c95'),
                           ('include', '7bbf7f29e84c185cdf3ad49da13a01567a675888')]:
        require(rev(SOURCE + ':' + name) == expected, 'research sources')
    for item in ('src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify'):
        require(rev(PARENT + ':' + item) == rev(PRIOR['CAPS']['viewbase'][0] + ':' + item),
                'control source ' + item)
    paths = subprocess.check_output(['git', '-C', engine, 'diff', '--name-only', PARENT,
                                     SOURCE, '--', 'src', 'include', 'CMakeLists.txt',
                                     'cmake', 'tools/verify'], text=True).splitlines()
    require(paths == ['src/model/gdn_pair_screen.cuh', 'src/model/linear_attention.cu'],
            'runtime change scope')


def check_programs(root):
    pinned(root / 'twinproj-program/q4t', BINARY)
    pinned(root / 'twinproj-program/probe', PROBE)
    pinned(root / 'viewbase-program/q4t', PRIOR['CAPS']['viewbase'][2])
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    print('Retained programs verified')


def verify():
    for name, digest in PREV['manifest'](HERE, MANIFEST).items():
        pinned(HERE / name, digest)
    ref = PRIOR['HERE']
    for name, digest in PREV['manifest'](ref, PRIOR['MANIFEST']).items():
        if name.startswith('pilot-viewbase') or name == 'admission.json':
            pinned(ref / name, digest)
    finish = pilot()
    lease(TEST, finish, 150)
    probe = read(TEST)
    require(probe['program'] == PROBE and probe['workspace'] == WORKSPACE, 'probe identity')
    count = check_cases(probe['cases'])
    require(count == 22044672, 'coverage')
    print(count, 'BF16 outputs checked in recorded cases. NO_GO. No promotion.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
