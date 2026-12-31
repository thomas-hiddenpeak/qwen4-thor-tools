"""Replay the strictly ordered 35B study and lossless staged prefix checks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
STORE = runpy.run_path(str(HERE.parent / 'qwen4-35b-bf16-prefix-20270101/verify.py'))
CONV = STORE['PREVIOUS']['CONV']
BASE, GDN, READ, HC, PRIOR = (STORE[k] for k in ('BASE', 'GDN', 'READ', 'HC', 'PRIOR'))
COMPACT, RUN, TILES, TIERS = (STORE[k] for k in ('COMPACT', 'RUN', 'TILES', 'TIERS'))
dimensions, snapshot, size_miss = (STORE[k] for k in ('dimensions', 'snapshot', 'size_miss'))
require, pinned = STORE['require'], STORE['pinned']

PARENT = 'b28fda56644a6c7c83fc167cc4e8b0b854c1d6eb'
SOURCE = 'e82de50bbbeba3278ddbdda733b95396cd8c1ee2'
WORKSPACE = '4e26d22566cb39d4e60f3805a0f9f3ca1c521eed'
PROGRAM = '5cccbd5eba927c480ec213329a829fb8c3cef4d5e43414142acfdaedcb05fdeb'
CORRECTED = '266041d827acb48cb6bd892d23dce3f59170af29'
PILOT, NUMERIC = 'pilot-ordered35', 'numeric-ordered35'
MATRIX, NATURAL = 'ordered35-validation', 'ordered35-natural'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(root):
    STORE['check_sources'](root)

    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args], text=True).strip()

    targets = ['src', 'include', 'tools/verify', 'cmake', 'CMakeLists.txt']
    require(git('rev-parse', SOURCE + '^') == PARENT and
            git('rev-parse', SOURCE + ':src') == 'aa13b60e64c93b01f5501cdd25152d21a9614f41' and
            git('rev-parse', SOURCE + ':include') == '3ce3119f564a3eb1a7bbdb10a5ddd2e999988fa9', 'source pin')
    require(not git('diff', '--name-only', CONV['PARENT'], PARENT, '--', *targets),
            'strict baseline changed')
    diff = git('diff', '--name-only', CONV['SOURCE'], SOURCE, '--',
               'src/model', 'include/q4t/model')
    require(diff.splitlines() == ['include/q4t/model/model.h', 'src/model/model.cu'],
            'strict arithmetic or decode changed')
    delta = git('diff', '--name-only', STORE['SOURCE'], SOURCE, '--', *targets)
    require(delta.splitlines() == [
        'cmake/ChatProtocolIdentity.cmake', 'include/q4t/server/session_cache.h',
        'src/model/gdn_pair_check.cuh',
        'src/model/gdn_pair_screen.cuh', 'src/model/linear_attention.cu',
        'src/server/chat_generation.cpp', 'src/server/session_cache.cpp'],
        'cache scope or removed study code')
    delta = git('diff', '--name-only', SOURCE, CORRECTED, '--', *targets)
    require(git('rev-parse', CORRECTED + '^') == SOURCE and
            delta == 'cmake/ChatProtocolIdentity.cmake' and
            not git('diff', '--name-only', STORE['SOURCE'], CORRECTED, '--', 'cmake'),
            'identity-only correction')
    for name, expected in identity()['additional'].items():
        data = subprocess.check_output(['git', '-C', root, 'show', CORRECTED + ':' + name])
        require(sha256(data).hexdigest() == expected, name)


def expected_command(tag, port):
    if tag == NATURAL:
        home = f'{READ["ROOT"]}/ordered35/.q4t-work/{tag}/isolated-home'
        return ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                READ['ROOT'] + '/natural-ordered35.py', PROGRAM, '--port', port]
    command = CONV['expected_command'](tag.replace('ordered35', 'conv8'), port)
    return [a.replace('conv8', 'ordered35').replace(CONV['PROGRAM'], PROGRAM)
            for a in command]


def strict(meta, environment):
    require(environment == {} and not meta['study'] and
            not any(meta[k] for k in ('single', 'single_check', 'output', 'output_check',
                                      'audit')), 'experimental projection or override')


def check_model(data, meta, count):
    strict(meta, data['server']['effective_q4t_environment'])
    HC['ordinary'](meta['lines'], data['server']['argv'])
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
    if tag == NATURAL:
        GDN['ordered_pids'](samples, lo, hi, [read('natural-modes')['server_pid']])
        READ['B']['natural_window'](read('natural')['rows'], window)
    elif servers:
        BASE['STAGING']['HC']['single_stream'](rows)
        GDN['ordered_pids'](samples, lo, hi, [pid for pid, _ in servers])
        GDN['check_coverage'](samples, servers)
    else:
        require(tag == NUMERIC, 'missing HTTP records')
        READ['PARENT']['processes'](window, samples, read(tag)['processes'])
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def decide(before, rows, stored):
    gains, failed = COMPACT['decision'](before, rows)
    if size_miss(stored, 4074, 92):
        failed.append((4096, 'physical bytes'))
    if rows[3]['ttft'] >= 3.682722:
        failed.append((4096, 'cold full-control limit'))
    return gains, failed


def pilot():
    HC['previous']()
    for n in (128, 129, 135, 136, 257, 1006, 4075, 4096, 8191, 8192):
        require(CONV['windows'](n) == (n - 3, n - 2, n - 1), 'tail state')
    seen = set()
    before, server, endpoint = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    _, port = PRIOR['lease']('pilot-viewbase', 0, 520, [server])
    require(port == endpoint, 'control port')
    COMPACT['capacity'](before)
    prior = HERE.parent / 'qwen4-35b-screen-outputs-20270101'
    finish = json.loads(pinned(
        prior / 'audit-out35-lease.json',
        '05332e1d933ab6cc3881877151b27bb032659c5c4c75d3529dd82607e6e8b50d'))['finished']['monotonic']
    tag = PILOT
    after, meta = read(tag), read(tag + '-modes')
    check_model(after, meta, 6)
    require(all(before[k] == after[k] for k in
                ('build_cache', 'evalscope', 'plan', 'exit', 'reservation', 'capacity'))
            and BASE['ARENA']['peak'](before, after) <= 0, 'schedule or capacity')
    args = before['server']['argv'][:]
    port = args[5] = after['server']['argv'][5]
    require(after['server'] == dict(before['server'], argv=args)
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
    require(not meta['early'], 'unexpected staged write')
    gains, failed = decide(before['rows'], rows, records(meta, rows))
    print(tag, gains, failed)
    require(len(seen) == 12, 'pilot identities')
    return finish, seen, failed


def records(meta, rows):
    """Match every save and hit in this one-slot run. No reordering or skipped entries."""
    packed, waves = iter(meta['packed']), iter(meta['waves'])
    previous = {}
    charge = 0
    for row in rows:
        for event in row['cache']:
            prefix = event['prefix']
            if not prefix:
                continue
            require(event['error'] == 'none' and event['source'] == 'shared'
                    and event['layout'] == 'target' and prefix == row['actual_input'] - 1,
                    'prefix path')
            restore = event['event'] == 'restore'
            logical, _, _ = dimensions(prefix)
            if not restore:
                require(event['event'] == 'save' and event['disk_bytes'] % 512 == 0
                        and event['disk_bytes'] >= charge + logical
                        and event['disk_bytes'] <= 8 << 30, 'logical charge')
                charge = event['disk_bytes']
            stored = snapshot(next(packed, ''), prefix, restore)
            if restore:
                require(previous.get(prefix) == stored, 'missing or changed stored length')
                continue
            previous[prefix] = stored
            if prefix <= 4096:
                line = next(waves, '')
                match = re.fullmatch(
                    r'\[prefix-waves\] request=(\S+) prefix=(\d+) events=5 '
                    r'early_bytes=(\d+) disk_bytes=(\d+) wait_ms=(\d+\.\d{3}) '
                    r'committed=1 saved=1', line)
                early = (30 * (32 * 128 * 128 * 4 + 8192 * 3 * 2) + 8192 * 3 * 3 * 2 +
                         9 * (prefix * 2048 + prefix * 256 + (prefix // 4) * 256))
                require(match and match[1] == row['response_id'] and
                        (int(match[2]), int(match[3]), int(match[4])) == (prefix, early, stored)
                        and 0 <= float(match[5]) <= event['ms'] <= 1000 * row['ttft'] + .002,
                        'layer handoff or written bytes')
    require(next(packed, None) is None and next(waves, None) is None, 'extra cache events')
    return previous


def staged(markers, rows, tag, stored):
    """Check physical writes separately from the full logical charge."""
    targets = [r for r in rows if r['length'] == 204800]
    if tag == 'small':
        require(not markers and not targets, 'unexpected prewrite')
        return
    prefix = 204799 if tag == 'long' else 204788
    require(len(markers) == 1 and len(targets) == (1 if tag == 'long' else 3)
            and all(r['actual_input'] == prefix + 1 for r in targets), 'write scope')
    row = targets[0]
    event = re.fullmatch(
        r'\[prefix-kv\] request=(\S+) prefix=(\d+) ready=(\d+) blocks=(\d+) '
        r'early_bytes=(\d+) tail_bytes=(\d+) early_ms=(\d+\.\d{3}) '
        r'tail_ms=(\d+\.\d{3}) saved=1', markers[0])
    require(event and event[1] == row['response_id'], 'prewrite request')
    length, ready, blocks, early, tail = map(int, event.groups()[1:6])
    work, final = map(float, event.groups()[6:])
    block, page = 8 << 20, 4096
    total, _, minimum = dimensions(prefix)
    max_early = 490 * block
    min_early = 490 * ((block // page * 3074 + page - 1) // page) * page
    require(length == prefix and ready == (prefix - 1) // 4096 * 4096
            and ready < prefix and ready * 2048 * 10 == blocks * block == max_early,
            'prewrite block coverage')
    require(early % page == tail % page == 0
            and min_early <= early <= max_early
            and minimum - min_early <= tail <= total - max_early
            and early + tail == stored[prefix], 'physical extent coverage')
    save = row['cache'][-1]
    require(save['event'] == 'save' and save['prefix'] == prefix
            and save['disk_bytes'] >= total and save['error'] == 'none'
            and save['layout'] == 'target' and save['source'] == 'shared'
            and min(work, final) > 0 and abs(save['ms'] - work - final) < .0011,
            'transfer and pool accounting')
    return early, tail, work, final


def http(tag, seen):
    data, meta = read(tag), read(tag + '-modes')
    quality = tag in ('small', 'long')
    count = {'small': 9, 'long': 2}.get(tag, 15)
    check_model(data, meta, 0 if quality else count)
    base = READ['read'](tag if quality else 'performance')
    port = data['server']['argv'][5]
    args = base['server']['argv'][:]
    args[0] = PRIOR['EXE']
    args[5], args[9] = port, '4096'
    require(data['server'] == dict(base['server'], argv=args)
            and port.isdecimal() and 0 < int(port) < 65536, 'ordinary server argv')
    require(data['plan'] == base['plan'] and data['exit'] == base['exit'],
            'schedule or completion')
    rows = data['rows']
    TILES['check_streams'](rows)
    READ['STORE']['record_ids'](rows, seen, count)
    RUN.OLD['cache_paths'](rows, quality=quality)
    if quality:
        tasks = READ['PARENT']['retrievals'](lambda name: (HERE.parent / name).read_bytes())
        tasks = tasks[:9] if tag == 'small' else tasks[9:]
        require(RUN.OLD['quality'](rows, tasks) == RUN.OLD['quality'](base['rows'], tasks)
                and [r['id'] for r in rows] == [r['id'] for r in base['rows']], 'retrievals')
    else:
        RUN.OLD['performance'](rows, TIERS, 3)
    control = base if quality else PRIOR['read']('control')
    for old, new in zip(control['rows'], rows, strict=True):
        require(old['prompt_sha256'] == new['prompt_sha256'] and
                old['output_sha256'] == new['output_sha256'],
                'reference prompt or text')
    physical = records(meta, rows)
    print(tag, 'actual aligned bytes by prefix', physical)
    require(not (meta['layer_save'] or meta['preallocated']), 'prefix mode')
    staged(meta['early'], rows, tag, physical)
    return data, (meta['pid'], rows), port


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
    data = [(tag, PRIOR['read'](tag)['rows']) for tag in ('pilot-viewbase', 'control')]
    data.extend((tag, read(tag)['rows']) for tag in (PILOT, 'performance'))
    samples = STORE['PREVIOUS']['check_fragments'](lines[4:], data)
    require(len(lines) == 46 and set(samples) == set(TIERS), 'fragment coverage')
    print('42 client records with matching per-tier fragment ranks')


def numeric(after):
    finish, _ = lease(NUMERIC, after, 900)
    a, b = read(NUMERIC), PRIOR['read']('numeric-viewall')
    for k in ('mix_source', 'capture_source', 'reference_script', 'hc', 'gdn',
              'captures', 'comparison', 'storage', 'score', 'score_source'):
        require(a[k] == b[k], k)
    require(a['capture'][:-1] == b['capture'][:-1] and a['views'] == [PRIOR['marker']('viewall')]
            and a['capture'][-1] == 'views=pass layers=30 words=754974720 raw=68565 '
            'projected=370560 capacity=30 logit_rows=42 vocab=248320 q_raw=0 z_raw=0',
            'real BF16 and logits')
    require(len(a['captures']) == 45 and a['gdn']['cases'] == 36
            and a['gdn']['mismatches'] == a['gdn']['nonfinite'] == 0, 'captures or scan')
    require(a['conv'] == 'conv35=pass cases=16 splits=6 outputs=427311104 states=540672 '
            'guard=32', 'device convolution, state and guards')
    pinned(CONV['HERE'] / 'compare.cu.in', a['scan_source'])
    cpu = a['comparison']
    require(cpu['native_first'] == cpu['first'] == 11751
            and cpu['native_second'] == cpu['second'] == 13
            and all(0 <= cpu[k] <= .15 for k in ('logits_l2', 'decode_l2')), 'CPU comparison')
    READ['PARENT']['check_scores'](a['score'])
    pinned(PRIOR['HERE'] / 'score.cu.in', a['score_source'])
    pinned(PRIOR['HERE'] / 'contracts.txt',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    require((HERE / 'contracts.txt').read_bytes() ==
            (PRIOR['HERE'] / 'contracts.txt').read_bytes(), 'current contracts')
    require((HERE / 'score.cu.in').read_bytes() ==
            (PRIOR['HERE'] / 'score.cu.in').read_bytes(), 'current scoring fixture')
    require((HERE / 'compare.cu.in').read_bytes() ==
            (CONV['HERE'] / 'compare.cu.in').read_bytes(), 'current convolution fixture')
    require(a['capture'][0] == 'ordered_projection=pass cases=24'
            and a['hc'] == 'hc_comparison=pass lanes=54876160', 'ordered HC outputs')
    print(a['conv'])
    print('45 captures, two greedy steps, 42 full logit comparisons, 61 contracts')
    return finish


def validation(after, seen):
    batches, servers, ports = {}, [], []
    for tag in ('small', 'long', 'performance'):
        data, server, port = http(tag, seen)
        batches[tag] = data
        servers.append(server)
        ports.append(port)
    finish, first = lease(MATRIX, after, 3600, servers)
    require(first == ports[0] and len(set(ports)) == len({pid for pid, _ in servers}) == 3,
            'validation endpoints')
    a, _, _ = PRIOR['http']('control', 'viewbase', seen)
    COMPACT['capacity'](a)
    require(a['results_sha256'] ==
            '3f5a4db4e86e53835e6e52e4291c9ee4e98ee65f52853e675b3c8c0ccf4c33ac',
            'control results')
    b = batches['performance']
    require(all(a[k] == b[k] for k in ('plan', 'capacity', 'reservation', 'exit'))
            and BASE['ARENA']['peak'](a, b) <= 0, 'paired resources')
    before, current = a['rows'], b['rows']
    gains, failed = PRIOR['decide'](before, current, TIERS)
    physical = records(read('performance-modes'), current)
    for prefix, tier in [(45049, 45056), (204788, 204800)]:
        if size_miss(physical, prefix, 85):
            failed.append((tier, 'physical bytes'))
    # Reuse the exact 200K restore path checks. The separate 10% read
    # improvement target in that storage study is specific to its I/O change.
    reads = READ['check_hits'](before[-3:], current[-3:])
    print('11 retrievals, two ordinary 15-request matrices. 200K restores (ms)', reads['ms'])
    print('decode gains', gains, 'misses', failed)
    return finish, failed


def host():
    pinned(STORE['BASELINE']['HERE'] / 'events.cpp.in',
           'b109accb123ee8d1d4adcb3326a8bb42bfb0cbd0eae632b75144cb8635dd1dd6')
    entries = (HERE / 'cache-contracts.txt').read_text().splitlines()
    cases = [line for line in entries if line.startswith('[PASS] ')]
    require(len(cases) == len(set(cases)) == 33 and
            entries[-1] == '33 tests, 33 passed, 0 failed, 0 skipped', 'cache contracts')
    ready, = [row for line in entries if line.startswith('[CACHE_HEALTH]')
              if (row := json.loads(line.removeprefix('[CACHE_HEALTH]')))['configured']]
    require(ready['available'] and ready['state'] == 'ready' and
            not ready['readiness_dependency'] and ready['block_bytes'] == 8 << 20
            and 0 < ready['buffer_payload_limit_bytes'] <= 32 << 20,
            'cache health or buffer budget')

    for name, old in [('events', 'events'), ('probe', 'probe'), ('stream', 'stream'),
                      ('storage', 'checked')]:
        current = HERE / f'cache-{name}.txt'
        baseline = STORE['HERE'] / f'cache-{old}.txt'
        require(current.read_bytes() == baseline.read_bytes(), name)
    line = '[prefix-bf16] restore=0 rows=8193 blocks=7 logical=34611200 stored='
    packed = line + '32518144'
    observed = (HERE / 'cache-staged.txt').read_text().splitlines()
    expected = [packed, packed.replace('restore=0', 'restore=1'), packed]
    expected += [line + '30425088'] * 7
    expected += ['PASS appended early=14684160 stored=32518144 logical=34611200 blocks=7',
                 'PASS canonical digests, partial boundaries, exact restore',
                 'PASS 16 interrupted or mismatched staged writes',
                 'PASS 7 malformed offsets or sizes, no restore copy',
                 'PASS full logical admission before packing']
    require(observed == expected, 'staged snapshots or rejection coverage')
    print('33 cache cases, ordered restore, incomplete, corrupt and cancelled writes')


HEADERS = ('src/server/prefix_bf16.h', 'src/server/prefix_checkpoints.h')


def build_id(elf):
    """Locate the GNU note by parsing AArch64 ELF64 program headers."""
    from struct import unpack_from
    require(elf[:6] == b'\x7fELF\x02\x01' and elf[18:20] == b'\xb7\0', 'AArch64 ELF')
    start, = unpack_from('<Q', elf, 32)
    step, count = unpack_from('<HH', elf, 54)
    ids = []
    for i in range(count):
        kind, _, pos, _, _, n, _, _ = unpack_from('<IIQQQQQQ', elf, start + step * i)
        if kind != 4:
            continue
        end = pos + n
        while pos < end:
            size, length, key = unpack_from('<III', elf, pos)
            pos += 12
            name = elf[pos:pos + size]
            pos += (size + 3) & ~3
            if key == 3 and name == b'GNU\0':
                require(length == 20, 'build ID size')
                ids.append(pos)
            pos += (length + 3) & ~3
        require(pos == end <= len(elf), 'note size')
    require(len(ids) == 1, 'unique build ID')
    return ids[0]


def compare_elf(before, after, old, new):
    ids = build_id(before)
    require(ids == build_id(after) and len(before) == len(after), 'ELF layout')
    a, b = old.encode(), new.encode()
    require(a != b and len(a) == len(b) == 64 and
            before.count(a) == after.count(b) == 1, 'protocol digest occurrences')
    pos = before.index(a)
    require(pos == after.index(b) and pos > ids + 20, 'protocol location')
    expected = bytearray(before)
    expected[pos:pos + 64] = b
    expected[ids:ids + 20] = after[ids:ids + 20]
    require(expected == after, 'unexpected program differences')
    return dict(size=len(before), protocol_offset=pos, id_offset=ids,
                ids=[x[ids:ids + 20].hex() for x in (before, after)])


def compare_identity(root, corrected):
    folder = root / 'ordered35-identity'
    inputs = ['chat_protocol_sources.json', 'fixed-sources.json']
    before, after = (json.loads((folder / f).read_bytes()) for f in inputs)
    extra = {name: after[name] for name in HEADERS}
    require(len(before) == 1219 and len(after) == 1221 and
            before | extra == after, 'identity omissions')

    def protocol(data):
        return sha256(''.join(f'{k}:{v}\n' for k, v in sorted(data.items())).encode()).hexdigest()

    old, new = protocol(before), protocol(after)
    require((folder / 'chat_protocol_identity.h').read_bytes().replace(
        old.encode(), new.encode()) == (folder / 'fixed-identity.h').read_bytes(),
        'generated header')
    first = (root / 'ordered35-program/q4t').read_bytes()
    second = (folder / 'q4t').read_bytes()
    require(sha256(first).hexdigest() == PROGRAM, 'measured q4t')
    capture = (root / 'ordered35-program/q4t_text_capture').read_bytes()
    require(capture == (folder / 'q4t_text_capture').read_bytes(), 'capture changed')
    return dict(measured=SOURCE, corrected=corrected, additional=extra,
                entries=[len(before), len(after)], protocols=[old, new],
                binaries=[PROGRAM, sha256(second).hexdigest()],
                capture=sha256(capture).hexdigest(), elf=compare_elf(first, second, old, new))


def identity():
    info = read('identity')
    require(info['measured'] == SOURCE and info['corrected'] == CORRECTED
            and sorted(info['additional']) == list(HEADERS) and info['entries'] == [1219, 1221]
            and info['binaries'][0] == PROGRAM and info['binaries'][1] != PROGRAM,
            'measured and corrected builds')
    return info


def programs(root):
    require(compare_identity(root, CORRECTED) == identity(), 'ELF or metadata correction')
    pinned(root / 'ordered35-program/q4t', PROGRAM)
    pinned(root / 'viewbase-program/q4t',
           'b610a3b466a40ab699de3ca33cec4d62850b91b83129d82af46afb89434cf715')
    pinned(root / 'full-ordered35.py',
           '59cdabac9f814666e0263daa70b67b3eba32ac4d557fa79d3766c94738f51c12')
    pinned(root / 'ordered35-staged.cpp.in',
           'b295414b1fb85ae813f6a254ceef9c21c7ef089982be2cfda987361bd57bc5f6')
    pinned(root / 'ordered35-host.sh',
           'b892462a12ee191b4538d9365470130d91ebddb79703629f2815269689cf22ef')
    pinned(root / 'ordered35-checkappend.sh',
           '6418f339340a65932b75b92e5163d2ac7b5955a3a95bf15766706621766baf0a')
    pinned(root / 'ordered35-host/events',
           '0d7753d5fc066f9c5b2858b38a0583542808fffbabb6328d8bd48330f7e33196')
    pinned(root / 'ordered35-host/contracts',
           '518717880d3487a588381499b51b6982d7fe0639dc6afc673e4ca83bbdbc735f')
    pinned(root / 'ordered35-host/stream',
           '08f3453ffd68aabae0c8b73aec5ae9e3188d14a5fc64943d65ac33fdddce423c')
    pinned(root / 'ordered35-host/probe',
           '84bc1347792b720d21fa93ae1866ac63d47c189b6736c79f9b6497a6b249d1e0')
    pinned(root / 'ordered35-host/storage',
           '0b307898f95a33dd564ec058b53de9621d53c97ffbbc3395f6602989d9a8e04e')
    pinned(root / 'ordered35-host/staged',
           'de516caffb9607d073e1786c8513793a001e358caa335c6c48202438b90fbbd9')
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('q4t_text_contracts', 'contracts'), ('compare.cu', 'scan_source'),
                      ('compare', 'scan_program'), ('score', 'score_program')]:
        pinned(root / 'ordered35-program' / name, numeric_run[key])
    pinned(root / 'verify-ordered35.py', numeric_run['driver'])
    pinned(root / 'ordered35-required.out',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    pinned(root / 'qwen4_reference_quad.py',
           '62d8719cee3bd4e5f978dcdb4a153ad9a0d83b9f00754090e2395e31f531e3b3')
    pinned(root / 'natural-ordered35.py',
           '43622d2e29252a46d4803d2ece2b51be95d910c6d5d492c6fcbef6c1cfaba150')
    pinned(root / 'ordered35-stage-natural.py',
           'd6aaa5472f3b8569defac98182deb66ecfcc702bce30b688505a5b17db406a4e')


def natural(previous, seen):
    # The old speculative archive supplies the client prompts. Only the
    # separate, pinned non-speculative vLLM run supplies reference times.
    staging = READ['STAGING']
    READ['PREV']['check_references'](lambda name: (HERE.parent / name).read_bytes())
    before, after = READ['read']('natural'), read('natural')
    manifest = HC['PREV']['manifest'](READ['HERE'], READ['MANIFEST'])
    pinned(READ['HERE'] / 'natural.json', manifest['natural.json'])
    lease(NATURAL, previous, 900)
    parent = staging['HC']['rules']()
    parent.OLD['RUNNER'] = READ['PROGRAM'].OLD['RUNNER']
    parent.PROGRAM['expert'] = READ['CANDIDATE'][2]
    parent.reference_report(before)
    candidate = staging['HC']['rules']()
    candidate.OLD['RUNNER'] = READ['PROGRAM'].OLD['RUNNER']
    candidate.PROGRAM['expert'] = PROGRAM
    candidate.reference_report(after)
    staging['HC']['same_responses'](before['rows'], after['rows'])
    staging['plain']()
    plain = staging['RUN'].read('plain')
    matched = staging['plain_summary'](plain, after)
    isolated = READ['PARENT']['ordinary_comparison'](before, after, plain)
    require(isolated == read('ordinary') and
            all(isolated[str(k)]['meets_reference'] == v for k, v in matched.items()),
            'ordinary vLLM comparison')
    info, server = read('natural-modes'), after['server']
    HC['ordinary'](info['lines'], server['options'])
    strict(info, {})
    require(BASE['ARENA']['peak'](before['server'], server) <= 0
            and info['source'] == SOURCE and info['workspace'] == WORKSPACE
            and sorted(info['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and info['storage'] == read(PILOT + '-modes')['storage']
            and info['server_log_sha256'] == server['server_log']
            and info['views'] == [PRIOR['marker']('viewall')] * 15
            and not any(info[k] for k in ('early', 'layer_save', 'preallocated')),
            'natural server or peak')
    # Each input is unique. The ninth and tenth saves evict older entries.
    calls = [r['q4t'] for r in after['rows'] if r['q4t']['prompt_tokens'] != 1024]
    saves = [r for r in server['cache'] if r['event'] == 'save']
    require(len(calls) == len(saves) == len(info['packed']) == 10
            and len(info['waves']) == 5, 'natural snapshot count')
    charges = []
    for i, (q, save, line) in enumerate(zip(calls, saves, info['packed'], strict=True)):
        prefix = q['prompt_tokens'] - 1
        row = dict(response_id=q['request_id'], actual_input=prefix + 1, ttft=q['first_s'],
                   cache=[dict(save, prefix=int(save['prefix']), ms=float(save['ms']),
                               disk_bytes=int(save['disk_bytes']))])
        require(save['request'] == q['request_id'], 'natural cache request')
        charges.append(dimensions(prefix)[0])
        require(int(save['disk_bytes']) >= sum(charges[-8:]), 'natural cache undercharged')
        records(dict(packed=[line], waves=info['waves'][i:i + 1]), [row])
    for data in (before, after):
        READ['PREV']['PRIOR']['natural_cache'](data, seen)
    misses = READ['PREV']['natural_gains'](before['q4t'], after['q4t'])
    print('Natural misses', misses, 'vs plain vLLM', matched)
    return misses


MANIFEST = 'fcac4a88eeb689f3a280913cacd1e4bcacf64a365183b169b3274194f85b75bf'
FIVE_MISSES = []
NATURAL_MISSES = []


def verify():
    names = HC['PREV']['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    identity()
    host()
    fragments()
    finish, seen, failed = pilot()
    require(not failed, 'pilot')
    end, failed = validation(numeric(finish), seen)
    require(len(seen) == 53 and failed == FIVE_MISSES, 'five-tier decision')
    require(not failed, 'ineligible for ordinary cross-reference')
    misses = natural(end, seen)
    require(len(seen) == 83 and misses == NATURAL_MISSES, 'natural text decision')
    print('Local natural text protections', 'stop' if misses else 'passed')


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
