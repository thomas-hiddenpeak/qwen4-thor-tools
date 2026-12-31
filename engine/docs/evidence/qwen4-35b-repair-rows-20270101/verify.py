"""Check the paired-row repair decision against three non-speculative controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
SPAN = runpy.run_path(str(HERE.parent / 'qwen4-35b-screen-inputs-20270101/verify.py'))
OP = runpy.run_path(str(HERE.parent / 'qwen4-35b-operand-order-20270101/verify.py'))
STRICT = OP['V']
BASE, GDN, HC = (SPAN[key] for key in ('BASE', 'GDN', 'HC'))
require, pinned = SPAN['require'], SPAN['pinned']

PARENT = '5c92626074b87a6dde72e6b3b2a2933d30d3decc'
SOURCE = 'be0a50d87815e749943c6417b1e2cad254cabdfa'
WORKSPACE = '82683f55bd4e05552b5cff2b8b915bf9e08191c5'
PROGRAM = 'dac15ace24b5c2770400424e12b3ccf75d3ecb2027f4eab775fb475ae626b096'
PROBE = '493b896efdf0af8bbdd40e70a0fe8204e1787517efb07995f85865934ec7fe54'
MANIFEST = 'fb9e85da011fd3e22b4f56af388a3abd4946e9e6792698d4a28e6794e1998776'
PILOT, TEST = 'pilot-duo35', 'probe-duo35'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def traffic(groups, m, n):
    """Compare requested BF16 operands per nonempty batch. No DRAM inference."""
    columns = n // 128
    require(n in (12288, 8192, 1024) and 128 <= m <= 8192 and
            len(groups) == columns * ((m + 127) // 128), 'mask tile shape')
    # Old FetchPair also loaded row zero in the final, incomplete tile.
    previous = current = valid = multi = peak = 0
    for start in range(0, m, 256):
        active = min(256, m - start)
        for col in range(columns):
            index = start // 128 * columns + col
            a = groups[index]
            b = groups[index + columns] if active > 128 else 0
            require(type(a) is int and type(b) is int and
                    0 <= a <= 32 * min(128, active) and
                    0 <= b <= 32 * max(0, active - 128), 'mask groups per row')
            previous += (a + 511) // 512 + (b + 511) // 512
            multi += (a > 512) + (b > 512)
            batches = (a + b + 1023) // 1024
            current += batches
            valid += active * batches
            peak = max(peak, batches)
    return dict(old=previous, multi=multi, new=current, peak=peak,
                old_bytes=previous * 256 * 4096, new_bytes=(valid + current * 128) * 4096)


def cases(items, controls):
    require(len(items) == 45 and len(controls) == 30, 'fixture count')
    extra = [('one_short', 255), ('two_halves', 256), ('last_lane', 511),
             ('all_selected', 256), ('dense_tail', 257)]
    total = direct = redo = before = after = last = 0
    for i, row in enumerate(items):
        group, offset = divmod(i, 15)
        if offset < 10:
            control = controls[10 * group + offset]
            require({k: v for k, v in row.items() if k != 'groups'} == control,
                    'prior fixture changed')
        else:
            require((row['label'], row['m']) == extra[offset - 10], 'boundary fixture')
        m = row['m']
        widths = ([8192, 4096], [8192, 0], [1024, 0])[group]
        n = sum(widths)
        require(row['k'] == 2048 and row['widths'] == widths and
                row['scratch'] == 4 * ((m + n + 1) & ~1) + m * n // 8 and
                row['guards'] is True and row['missed'] == [0, 0] and
                row['flags'] == row['trace'] == 0 and
                all(0 <= r <= s <= m * w for r, s, w in
                    zip(row['raw'], row['redo'], widths, strict=True)),
                'probe identity or ordered mismatch')
        groups = row['groups']
        result = traffic(groups, m, n)
        require(result['old'] == row['batches'] and result['multi'] == row['multi']
                and sum(groups) <= sum(row['redo']) <= 4 * sum(groups), 'queues')
        if row['label'] in ('all_selected', 'dense_tail'):
            require(result['peak'] == 8 and sum(row['redo']) == m * n and
                    sum(row['raw']) == m * n, 'all eight repair batches')
        elif row['label'] == 'two_halves':
            require(result['new_bytes'] < result['old_bytes'], 'full random tiles')
        total += m * n
        direct += sum(row['raw'])
        redo += sum(row['redo'])
        before += result['old_bytes']
        after += result['new_bytes']
        last = max(last, result['peak'])
    print('cases', len(items), 'BF16', total, 'direct delta', direct, 'repaired', redo,
          'max batches', last, 'logical bytes', before, after)
    return total, direct, redo, last, before, after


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
        require(tag == PILOT and len(servers) == 1, 'single HTTP server')
        BASE['STAGING']['HC']['single_stream'](rows)
        GDN['ordered_pids'](samples, lo, hi, [pid for pid, _ in servers])
        GDN['check_coverage'](samples, servers)
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def resources(path):
    result = subprocess.check_output(['cuobjdump', '-res-usage', path], text=True)
    groups = re.findall(r'Function \w+6RepairILi(\d+)E\w+:\n *REG:(\d+) STACK:(\d+) '
                        r'SHARED:(\d+) LOCAL:(\d+)', result)
    require(sorted(g[0] for g in groups) == ['1024', '12288', '8192'], 'repair variants')
    return {width: list(map(int, row)) for width, *row in groups}


def programs(root):
    STRICT['programs'](root)
    for path, expected in {
            'span35-program/q4t': SPAN['PROGRAM'],
            'span35-program/probe': SPAN['PROBE'],
            'duo35-program/q4t': PROGRAM,
            'duo35-program/probe': PROBE,
            'duo35-probe.cu': sha256((HERE / 'probe.cu.in').read_bytes()).hexdigest(),
            'duo35-pair.sh': '798095315207559dab2e81936008763dcf25bcec42856d7da85477f77eb558af',
            'duo35-stream.py': 'dcb34012cfca82d4b65eccbd738530a5952f4b1b64f5f1246df0a44ed1a5b891',
            'duo35-collect.py': 'a17dd03b13f5fbe7a9b02746459adcfc7dd297461e49f34736c9052a54f17bbc',
            'run-duo35.sh': '7daad8fafb93787555807267b5021a8c9db95e8323704e643043e8a263f3f445'
    }.items():
        pinned(root / path, expected)
    for tag, usage in read('resources').items():
        require(resources(root / f'{tag}-program' / 'q4t') == usage, 'compiled resources')


def check_sources(repo):
    STRICT['check_sources'](repo)
    SPAN['check_sources'](repo)

    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

    targets = ['src', 'include', 'cmake', 'CMakeLists.txt', 'tools/verify']
    require(git('rev-parse', SOURCE + '^') == PARENT and
            git('rev-parse', SOURCE + ':src') == 'a186d64ba61738222b2c2fc8de3fb380b8f20c9e'
            and git('rev-parse', SOURCE + ':include') == '13ea640001ffb5d3909ee90e6fae7462624f4fff'
            and not git('diff', '--name-only', STRICT['CORRECTED'], PARENT, '--', *targets)
            and git('diff', '--name-only', PARENT, SOURCE, '--', *targets).splitlines() == [
                'include/q4t/model/ordered_projection.h', 'src/model/full_attention.cu',
                'src/model/gdn_pair_check.cuh', 'src/model/gdn_pair_screen.cuh',
                'src/model/linear_attention.cu', 'src/model/moe.cu']
            and git('diff', '--name-only', SPAN['SOURCE'], SOURCE, '--', *targets).splitlines()
            == ['include/q4t/server/session_cache.h', 'src/model/gdn_pair_screen.cuh',
                'src/server/chat_generation.cpp', 'src/server/session_cache.cpp'],
            'repair and prior cache scope')


def expected_command(tag, port):
    args = SPAN['expected_command'](tag.replace('duo35', 'span35'), port)
    return [a.replace('span35', 'duo35').replace('viewbase', 'ordered35') for a in args]


def decisions(view, research, strict, current):
    _, base = SPAN['BASELINE']['pilot_decision'](view, current)
    relative = SPAN['PANELS']['incremental'](research, current)
    new = OP['decide'](strict, current)
    return base, relative, new


def pilot():
    _, seen, failed = SPAN['pilot']()
    _, strict_ids, strict_failed = STRICT['pilot']()
    require(not failed and not strict_failed and len(seen | strict_ids) == 18, 'controls')
    seen |= strict_ids
    view = SPAN['PRIOR']['read']('pilot-viewbase')
    research = SPAN['read'](SPAN['PILOT'])
    strict = STRICT['read'](STRICT['PILOT'])
    data, meta = read(PILOT), read(PILOT + '-modes')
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
    previous = OP['read'](OP['PILOT'] + '-lease')['finished']['monotonic']
    finish, endpoint = lease(PILOT, previous, 520, [(meta['pid'], rows)])
    require(port == endpoint, 'pilot endpoint')
    failed = decisions(view['rows'], research['rows'], strict['rows'], rows)
    require(failed == ([], [(1024, 'cold'), (1024, 'first total'),
                            (4096, 'cold'), (4096, 'first total')],
                       [(1024, 'decode'), (4096, 'decode')]), 'stop rule')
    print('stop', failed)
    return finish


def verify():
    for folder, digest in ((SPAN['HERE'], SPAN['MANIFEST']),
                           (STRICT['HERE'], STRICT['MANIFEST']),
                           (OP['HERE'], OP['MANIFEST']), (HERE, MANIFEST)):
        entries = HC['PREV']['manifest'](folder, digest)
        other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
        require({f.name for f in folder.iterdir()} - other == entries.keys(), 'receipt scope')
        for name, checksum in entries.items():
            pinned(folder / name, checksum)
    finish = pilot()
    lease(TEST, finish, 240)
    probe = read(TEST)
    require(probe['workspace'] == WORKSPACE and probe['program'] == PROBE, 'probe identity')
    controls = SPAN['read'](SPAN['TEST'])['cases']
    require(cases(probe['cases'], controls) ==
            (71586816, 24189018, 31393428, 8, 18015584256, 11345289216), 'case totals')
    widths = ('12288', '8192', '1024')
    require(read('resources') == {
        'span35': {w: [63, 0, 46096, 0] for w in widths},
        'duo35': {w: [64 if w == '12288' else 63, 0, 9232, 0] for w in widths}
    }, 'register, stack or static shared memory counts')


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
