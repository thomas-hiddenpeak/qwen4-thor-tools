"""Replay lossless 35B target snapshots and ordinary HTTP acceptance."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
BASELINE = runpy.run_path(str(HERE.parent / 'qwen4-35b-first-prefix-20270101/verify.py'))
PREVIOUS, WAVES, HC, PRIOR = (BASELINE[k] for k in ('PREVIOUS', 'WAVES', 'HC', 'PRIOR'))
BASE, GDN, READ = (BASELINE[k] for k in ('BASE', 'GDN', 'READ'))
COMPACT, RUN, TILES, TIERS = (BASELINE[k] for k in ('COMPACT', 'RUN', 'TILES', 'TIERS'))
require, pinned, FLAG = (BASELINE[k] for k in ('require', 'pinned', 'FLAG'))
PARENT = '680222623f60e9d5e0a305313dee236b831bacdc'
SOURCE = '5d7acefab99b866bc7c3c4fb3936e1a65eb800bb'
WORKSPACE = 'ecd2a888b1e3f41cde53ac8a10992333d5623472'
PROGRAM = '86a0acbca1478d76e7dc8d811e5e7e24dbc3de5d876de401abe80f711b39b5ed'
PILOT, AUDIT = 'pilot-bfstore', 'audit-bfstore'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(root):
    BASELINE['check_sources'](root)

    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args], text=True).strip()

    require(git('rev-parse', SOURCE + '^') == PARENT, 'candidate parent')
    for path, tree in [('src', '675154bd03d7b954d24ea2f2c2decc72b235ebc5'),
                       ('include', '947fb0b1ed380dd7a55fd4053fcc4cc613c3bfa3'),
                       ('cmake', '9c219f8295ac525f7b64a16f4df80f4c7fd89bac')]:
        require(git('rev-parse', SOURCE + ':' + path) == tree, 'candidate ' + path)
    targets = ['src', 'include', 'tools/verify', 'cmake', 'CMakeLists.txt']
    require(not git('diff', '--name-only', BASELINE['PARENT'], PARENT, '--', *targets),
            'strict runtime changed')
    diff = git('diff', '--name-only', BASELINE['CORRECTED'], SOURCE, '--', *targets)
    require(diff.splitlines() == [
        'cmake/ChatProtocolIdentity.cmake', 'include/q4t/server/session_cache.h',
        'src/server/prefix_bf16.h', 'src/server/session_cache.cpp',
        'src/server/session_state.cpp'], 'unexpected candidate scope')
    inputs = git('show', SOURCE + ':cmake/ChatProtocolIdentity.cmake').splitlines()
    for name in ('prefix_bf16', 'prefix_checkpoints'):
        require(inputs.count('  src/server/' + name + '.h') == 1, 'protocol input')


def expected_command(tag, port):
    if tag == NATURAL:
        home = f'{READ["ROOT"]}/bfstore/.q4t-work/{tag}/isolated-home'
        return ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                f'XDG_STATE_HOME={home}/.local/state', FLAG + '=1', 'python3', '-IB',
                READ['ROOT'] + '/natural-bfstore.py', PROGRAM, '--port', port]
    command = BASELINE['expected_command'](tag.replace('bfstore', 'firstsave'), port)
    return [arg.replace('firstsave', 'bfstore').replace(BASELINE['PROGRAM'], PROGRAM)
            for arg in command]


def dimensions(prefix):
    """Block count and the smallest possible aligned file with every row retained."""
    block, page = 8 << 20, 4096
    aligned = WAVES['TILES']['RULES']['aligned_bytes'](prefix)
    minimum, count = aligned, 64  # 30 recurrent pairs, one PLE range, three RoPE rows
    for size in (prefix * 2048, prefix * 256, prefix // 4 * 256):
        for start in range(0, size, block):
            count += 10
            pages = (min(block, size - start) + page - 1) // page
            if page * pages >= 2 << 20:
                packed = (pages * (3072 + 2) + page - 1) // page
                minimum -= 10 * (pages - packed) * page
    return aligned, count, minimum


def snapshot(line, prefix, restore):
    event = re.fullmatch(r'\[prefix-bf16\] restore=([01]) rows=(\d+) blocks=(\d+) '
                         r'logical=(\d+) stored=(\d+)', line)
    logical, blocks, minimum = dimensions(prefix)
    require(event and tuple(map(int, event.groups()[:4])) ==
            (int(restore), prefix, blocks, logical), 'snapshot identity')
    stored = int(event[5])
    require(minimum <= stored <= logical and stored % 4096 == 0, 'physical size')
    return stored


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
            if prefix * 20480 >= 2 << 30:
                # Cross-chunk prewrites have their own canonical offsets and receipts.
                continue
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


def size_miss(stored, prefix, limit):
    return 100 * stored[prefix] > limit * dimensions(prefix)[0]


def check_model(data, meta, count, *, audit=False):
    HC['ordinary'](meta['lines'], data['server']['argv'])
    PREVIOUS['check_study'](meta, audit)
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and data['runner'] == HC['RUNNER']
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['build_cache'] == PRIOR['BUILD'] and data['evalscope'] == '1.12.0'
            and meta['storage'] == PRIOR['read']('pilot-viewbase-modes')['storage']
            and meta['views'] == [PRIOR['marker']('viewall')] * count
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'candidate identity and serving mode')
    COMPACT['capacity'](data)


NUMERIC, MATRIX = 'numeric-bfstore', 'bfstore-validation'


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


def pilot():
    HC['previous']()
    for n in (128, 129, 135, 136, 257, 1006, 4075, 4096, 8191, 8192):
        require(PREVIOUS['CONV']['windows'](n) == (n - 3, n - 2, n - 1), 'tail state')
    seen = set()
    before, server, endpoint = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    _, port = PRIOR['lease']('pilot-viewbase', 0, 520, [server])
    require(port == endpoint, 'control port')
    COMPACT['capacity'](before)
    names = HC['PREV']['manifest'](BASELINE['HERE'], BASELINE['MANIFEST'])
    name = 'firstsave-validation-lease.json'
    finish = json.loads(pinned(BASELINE['HERE'] / name, names[name]))['finished']['monotonic']
    tag = PILOT
    after, meta = read(tag), read(tag + '-modes')
    check_model(after, meta, 6)
    require(all(before[k] == after[k] for k in
                ('build_cache', 'evalscope', 'plan', 'exit', 'reservation', 'capacity'))
            and BASE['ARENA']['peak'](before, after) <= 0, 'schedule or capacity')
    args = before['server']['argv'][:]
    port = args[5] = after['server']['argv'][5]
    require(after['server'] == dict(before['server'], argv=args,
                                    effective_q4t_environment={FLAG: '1'})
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
    require(not meta['early'], 'unexpected prior KV blocks')
    stored = records(meta, rows)
    gains, failed = BASELINE['pilot_decision'](before['rows'], rows)
    if size_miss(stored, 4074, 92):
        failed.append((4096, 'physical bytes'))
    print(tag, gains, failed)
    require(len(seen) == 12, 'pilot identities')
    return finish, seen, failed


def audit(previous, seen):
    old_path = HERE.parent / 'qwen4-35b-rounding-20261231'
    old = json.loads((old_path / 'strict-4k.json').read_bytes())['rows'][0]
    prior = (old_path / 'observe.txt').read_text().splitlines()
    require('[gdn-observe] 30 4074 8192 35209 936280 1 1693439 0 3034860 0 26545312 0'
            in prior and divmod(26545312, 8192) == (3240, 3232), 'prior missed coordinate')
    base = read(PILOT)
    data, meta = read(AUDIT), read(AUDIT + '-modes')
    check_model(data, meta, 1, audit=True)
    options = base['server']['argv'][:]
    port = options[5] = data['server']['argv'][5]
    plan = dict(base['plan'], lengths=[4096], repeats=1,
                requests=[dict(base['plan']['requests'][1], repeats=1)])
    require(data['plan'] == plan and data['exit'] == dict(base['exit'], completed=1)
            and all(data[k] == base[k] for k in
                    ('build_cache', 'evalscope', 'capacity', 'reservation'))
            and BASE['ARENA']['peak'](base, data) <= 0, 'diagnostic resources')
    require(data['server'] == dict(base['server'], argv=options,
                                   effective_q4t_environment={'Q4T_STUDY_GDN_PAIR': 'check'}),
            'diagnostic flag')
    rows = data['rows']
    TILES['check_streams'](rows)
    READ['STORE']['record_ids'](rows, seen, 1)
    RUN.OLD['performance'](rows, [4096], 1)
    RUN.OLD['cache_paths'](rows, quality=False)
    control = PRIOR['read']('pilot-viewbase')['rows'][3]
    require(all(rows[0][k] == old[k] == control[k] for k in
                ('prompt_sha256', 'output_sha256', 'actual_input', 'actual_output', 'finish')),
            'strict 4K prompt or answer')
    finish, endpoint = lease(AUDIT, previous, 300, [(meta['pid'], rows)])
    require(port == endpoint, 'audit port')
    require(not meta['early'], 'unexpected prior KV blocks')
    require(records(meta, rows) == records(read(PILOT + '-modes'), base['rows']),
            'diagnostic storage path')
    total, counts, diff, bad, spot = PREVIOUS['verify_audit'](meta['audit'])
    print('Strict 4K', total, counts, 'different', diff, 'nonfinite', bad, 'witness', spot)
    return finish, (diff, bad, spot)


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
    require(data['server'] == dict(base['server'], argv=args, effective_q4t_environment={FLAG: '1'})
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
    PRIOR['check_early_write'](meta['early'], rows, tag)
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
    data.extend((tag, read(tag)['rows']) for tag in (PILOT, AUDIT, 'performance'))
    samples = PREVIOUS['check_fragments'](lines[4:], data)
    require(len(lines) == 47 and set(samples) == set(TIERS), 'fragment coverage')
    print('43 client records with matching per-tier fragment ranks')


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
    require(PREVIOUS['weight_bytes'](68565) == 4519460992 and
            a['storage'][0].startswith('[35b] stored_vocab rows=248320 bytes=786929152 '),
            'selected weight budget')
    require(len(a['captures']) == 45 and a['gdn']['cases'] == 36
            and a['gdn']['mismatches'] == a['gdn']['nonfinite'] == 0, 'captures or scan')
    require(a['conv'] == 'conv35=pass cases=16 splits=6 outputs=427311104 states=540672 '
            'guard=32', 'device convolution, state and guards')
    pinned(PREVIOUS['CONV']['HERE'] / 'compare.cu.in', a['scan_source'])
    cpu = a['comparison']
    require(cpu['native_first'] == cpu['first'] == 11751
            and cpu['native_second'] == cpu['second'] == 13
            and all(0 <= cpu[k] <= .15 for k in ('logits_l2', 'decode_l2')), 'CPU comparison')
    READ['PARENT']['check_scores'](a['score'])
    pinned(PRIOR['HERE'] / 'score.cu.in', a['score_source'])
    pinned(HERE / 'contracts.txt',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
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
    if size_miss(physical, 45049, 85):
        failed.append((45056, 'physical bytes'))
    # Reuse the exact 200K restore path checks. The separate 10% read
    # improvement target in that storage study is specific to its I/O change.
    reads = READ['check_hits'](before[-3:], current[-3:])
    print('11 retrievals, two ordinary 15-request matrices. 200K restores (ms)', reads['ms'])
    print('decode gains', gains, 'misses', failed)
    return finish, failed


def host():
    pinned(BASELINE['HERE'] / 'events.cpp.in',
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

    for source, current in [('cache-partial', 'cache-events'), ('cache-probe', 'cache-probe'),
                            ('cache-stream', 'cache-stream')]:
        baseline = BASELINE['HERE'] / (source + '.txt')
        require(baseline.read_bytes() == (HERE / (current + '.txt')).read_bytes(), current)
    entries = (HERE / 'cache-checked.txt').read_text().splitlines()
    line = '[prefix-bf16] restore=0 rows=9217 blocks=4 logical=18882560 stored=16924672'
    require(entries == [
        line, line.replace('restore=0', 'restore=1'), line, line,
        'PASS 65536 BF16 bit patterns, 65536 high byte pairs, 7 malformed records',
        'PASS literal, in-place partial rollback, mixed pages and size limits',
        'PASS pipeline packed/literal/unaligned tail, full charge and exact restore',
        'PASS corrupt half 1, no copy or stale charge',
        'PASS corrupt half 2, no copy or stale charge',
        'PASS cancelled save, no publication or charge'], 'packed snapshot cases')
    initial = pinned(HERE / 'initial.cpp.in',
                     'cd235a5d8d692d94fcd2132a2ad96bf85efb5db820410eaafb0776c8c5886b31')
    corrected = pinned(HERE / 'storage.cpp.in',
                       '6c43154ad122e34b606f1f4be078363169343bbb834c89b91d5d68254d5c5972')
    require((HERE / 'initial.txt').read_text().splitlines()[0] == 'failure at 108'
            and b'CHECK(stored < length && storage::Unpack' in initial.splitlines()[107]
            and b'0xc0 and 0xc0 encode the escape' in corrected, 'reserved pair fixture')
    print('33 cache cases, short writes, all BF16 words, mixed records and corrupt halves')


def programs(root):
    pinned(root / 'bfstore-program/q4t',
           '86a0acbca1478d76e7dc8d811e5e7e24dbc3de5d876de401abe80f711b39b5ed')
    pinned(root / 'viewbase-program/q4t',
           'b610a3b466a40ab699de3ca33cec4d62850b91b83129d82af46afb89434cf715')
    pinned(root / 'full-bfstore.py',
           'cafab3a52ad62ed997e0cb6a72a7c6fdaa0c11da0222d8700619ec7c5cad3a78')
    pinned(root / 'bfstore-host.sh',
           'b2320345f3c217d8e9a179ebd54b2bf61c1336576482c345856225466b3486bd')
    pinned(root / 'bfstore-host/storage',
           '81fe4e9ea4d415377af4e10549941bf65126f97a387a0d8869bc25f1dbef07ba')
    pinned(root / 'bfstore-host/checked',
           'f712d4f12feb9b2503017e12ac54d11bcc3550141324f0ee112c0df8f413402b')
    pinned(root / 'bfstore-host/events',
           'f40b27981a2b704ec57c1e2fe2b6795a7fab14966331fb12838a4d2da4a337ed')
    pinned(root / 'bfstore-host/contracts',
           'bd7d557759aaa3863b6c6264e6e2c28c627709b840ff13254f2e0c2c554828b6')
    pinned(root / 'bfstore-host/stream',
           '08f3453ffd68aabae0c8b73aec5ae9e3188d14a5fc64943d65ac33fdddce423c')
    pinned(root / 'bfstore-host/probe',
           'ac50892a7ed3f7f1ce809a2254545a0b0f7224f6ad53f5b25b372cff89b21cc7')
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('q4t_text_contracts', 'contracts'), ('compare.cu', 'scan_source'),
                      ('compare', 'scan_program'), ('score', 'score_program')]:
        pinned(root / 'bfstore-program' / name, numeric_run[key])
    pinned(root / 'verify-bfstore.py', numeric_run['driver'])
    pinned(root / 'bfstore-required.out',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    pinned(root / 'qwen4_reference_quad.py',
           '62d8719cee3bd4e5f978dcdb4a153ad9a0d83b9f00754090e2395e31f531e3b3')
    pinned(root / 'natural-bfstore.py',
           '59ccb0992c8e05603c6c6fb23788f84644648249474c0361ca7d1a663eb8b039')
    pinned(root / 'bfstore-stage-natural.py',
           'edfe66e6d31940fe4a435a450914b2cd522cea4e05ab2f66b886d22ede1c7303')
    print('Retained programs verified')


NATURAL = 'bfstore-natural'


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
    PREVIOUS['check_study'](info, False)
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


MANIFEST = '9f20d3c07bcc4f537132b7b113e6b0b3c9826f107c75cabbfcd049d4d992cb83'
FIVE_MISSES = []
NATURAL_MISSES = []


def verify():
    names = HC['PREV']['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    host()
    fragments()
    finish, seen, failed = pilot()
    require(not failed, 'pilot')
    finish, result = audit(finish, seen)
    require(len(seen) == 13 and result == (0, 0, 6), 'strict comparison or prior witness')
    end, failed = validation(numeric(finish), seen)
    require(len(seen) == 54 and failed == FIVE_MISSES, 'five-tier decision')
    require(not failed, 'ineligible for ordinary cross-reference')
    misses = natural(end, seen)
    require(len(seen) == 84 and misses == NATURAL_MISSES, 'natural text decision')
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
