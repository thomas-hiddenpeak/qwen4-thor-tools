"""Reconcile the first-chunk prefix study and its ordinary HTTP gates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
PREVIOUS = runpy.run_path(str(HERE.parent / 'qwen4-35b-pair-feed-20270101/verify.py'))
WAVES = runpy.run_path(str(HERE.parent / 'qwen4-35b-prefix-waves-20261231/verify.py'))
HC, PRIOR, require, pinned = (PREVIOUS[k] for k in ('HC', 'PRIOR', 'require', 'pinned'))
BASE, GDN, READ = HC['BASE'], HC['GDN'], HC['READ']
COMPACT, RUN, TILES, TIERS = (HC[k] for k in ('COMPACT', 'RUN', 'TILES', 'TIERS'))
PARENT = '70f05c372138860ee621fc47a00cb107e694691d'
SOURCE = '0e3bce827fb2bc3742eadedcc2b7db573591d278'
WORKSPACE = '724877b4eb97c77d454902af5589b0c09ac19b9d'
PROGRAM = '791dba10e9416baa2a037c29f29d641efc038f546706c7c41efe18b579ae4579'
PILOT, AUDIT = 'pilot-firstsave', 'audit-firstsave'
FLAG = PREVIOUS['FLAG']


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(root):
    PREVIOUS['check_sources'](root)

    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args], text=True).strip()

    def rev(spec):
        return git('rev-parse', '--verify', spec)

    require(rev(SOURCE + '^') == PARENT and rev(SOURCE + ':src') ==
            '5089f404ba20ccb62703fb2eed7b56e8049bbca4' and rev(SOURCE + ':include') ==
            '10176e4c29066c7da645d9bdbd976993953b4123', 'candidate source')
    targets = ['src', 'include', 'tools/verify', 'cmake', 'CMakeLists.txt']
    require(not git('diff', '--name-only', PREVIOUS['PARENT'], PARENT, '--', *targets),
            'changed control runtime')
    changes = git('diff', '--name-only', PREVIOUS['SOURCE'], SOURCE, '--', *targets)
    require(changes.splitlines() == [
        'include/q4t/model/model.h', 'include/q4t/server/session_cache.h',
        'include/q4t/server/session_state.h', 'src/model/model.cu',
        'src/server/chat_generation.cpp', 'src/server/prefix_checkpoints.h',
        'src/server/prefix_readback.h', 'src/server/session_cache.cpp',
        'src/server/session_state.cpp'], 'scope beyond prefix events')
    header = 'src/server/prefix_checkpoints.h'
    cmake = 'cmake/ChatProtocolIdentity.cmake'
    anchor = '  src/server/prefix_readback.h\n'
    original = git('show', SOURCE + ':' + cmake)
    content = subprocess.check_output(['git', '-C', root, 'show', SOURCE + ':' + header])
    require(rev(CORRECTED + '^') == SOURCE and original.count(anchor) == 1 and
            header not in original and git('diff', '--name-only', SOURCE, CORRECTED,
                                           '--', *targets) == cmake and
            git('show', CORRECTED + ':' + cmake) ==
            original.replace(anchor, '  ' + header + '\n' + anchor) and
            sha256(content).hexdigest() == read('identity')['header_sha256'],
            'expected only the checkpoint protocol input to change')


CORRECTED = '375f1efcbd562c9175238b8ef6dce1d876e4f9f3'
REBUILT = 'e200ed2164c613420aaa2e08bc99655c3de7d1207cfb21e466337f4b610ee160'


def identity(data):
    old, new = data['before'], data['after']
    require(data['source'] == SOURCE and data['rebuilt_source'] == CORRECTED
            and data['header'] == 'src/server/prefix_checkpoints.h'
            and data['entries'] == [1219, 1220]
            and old['binary'] == PROGRAM and new['binary'] == REBUILT
            and PROGRAM != REBUILT and old['protocol'] != new['protocol']
            and old['occurrences'] == new['occurrences'] == 1
            and data['equal_except_identity_and_build_id'] is True
            and old['size'] == new['size'] > 0, 'protocol identity')
    for key in ('.text', '.nv_fatbin'):
        require(old['sections'][key] == new['sections'][key] and
                re.fullmatch('[a-f0-9]{64}', new['sections'][key]), 'executable sections')
    for item in (old, new):
        note = bytes.fromhex(item['build_id'])
        require(sha256(note).hexdigest() == item['sections']['.note.gnu.build-id']
                and re.fullmatch('[a-f0-9]{64}', item['protocol']), 'ELF identity')
    print('Header added to the research protocol only. Timing remains bound to', PROGRAM)


def normalized(program, entry):
    note = bytes.fromhex(entry['build_id'])
    digest = entry['protocol'].encode()
    require(program.count(note) == program.count(digest) == 1
            and len(program) == entry['size'], 'binary identifiers')
    return program.replace(note, bytes(len(note))).replace(digest, b'0' * 64)


def expected_command(tag, port):
    args = PREVIOUS['expected_command'](tag.replace('firstsave', 'pairfeed'), port)
    return [s.replace('pairfeed', 'firstsave').replace(PREVIOUS['PROGRAM'], PROGRAM)
            for s in args]


def pilot_decision(before, after):
    gains, misses = PREVIOUS['pilot_decision'](before, after)
    if after[3]['ttft'] >= 3.682722:
        misses.append((4096, 'cold full-control limit'))
    return gains, misses


def wave(line, response_id, prefix, save_ms):
    total = WAVES['TILES']['RULES']['aligned_bytes'](prefix)
    event = re.fullmatch(
        r'\[prefix-waves\] request=(?P<id>\S+) prefix=(?P<prefix>\d+) events=5 '
        r'early_bytes=(?P<early>\d+) disk_bytes=(?P<total>\d+) wait_ms=(?P<wait>\d+\.\d{3}) '
        r'committed=1 saved=1', line)
    early = (30 * (32 * 128 * 128 * 4 + 8192 * 3 * 2) + 8192 * 3 * 3 * 2 +
             9 * (prefix * 2048 + prefix * 256 + (prefix // 4) * 256))
    require(event and event['id'] == response_id and int(event['prefix']) == prefix
            and int(event['early']) == early and int(event['total']) == total
            and 0 <= float(event['wait']) <= save_ms, 'checkpoint identity, coverage or time')
    return total


def quality_waves(meta, rows):
    require(len(meta['waves']) == len(rows), 'checkpoint count')
    for event, row in zip(meta['waves'], rows, strict=True):
        save = row['cache'][-1]
        total = wave(event, row['response_id'], 4095, save['ms'])
        require(save['event'] == 'save' and save['prefix'] == row['actual_input'] - 1 == 4095
                and save['error'] == 'none' and save['disk_bytes'] >= total
                and save['ms'] <= 1000 * row['ttft'] + .002, '4K quality save')


def checkpoint(meta, row):
    save = row['cache'][-1]
    require(save['event'] == 'save' and save['prefix'] == 4074
            and row['length'] == 4096, 'first prefix')
    WAVES['checkpoint'](meta, row, save, False)
    wave(meta['waves'][0], row['response_id'], 4074, save['ms'])
    print('First chunk', meta['waves'][0])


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


NUMERIC, MATRIX = 'numeric-firstsave', 'firstsave-validation'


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
    names = HC['PREV']['manifest'](PREVIOUS['HERE'], PREVIOUS['MANIFEST'])
    name = 'pairfeed-validation-lease.json'
    finish = json.loads(pinned(PREVIOUS['HERE'] / name, names[name]))['finished']['monotonic']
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
    checkpoint(meta, rows[3])
    gains, failed = pilot_decision(before['rows'], rows)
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
    checkpoint(meta, rows[0])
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
    if quality:
        quality_waves(meta, rows[3:6] if tag == 'small' else [])
    else:
        checkpoint(meta, rows[3])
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
    pinned(PRIOR['HERE'] / 'contracts.txt',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    require(a['capture'][0] == 'ordered_projection=pass cases=24'
            and a['hc'] == 'hc_comparison=pass lanes=54876160', 'ordered HC outputs')
    print(a['conv'])
    print('45 captures, two greedy steps, 42 full logit comparisons, 61 contracts')
    return finish


def validation(after, seen):
    records, servers, ports = {}, [], []
    for tag in ('small', 'long', 'performance'):
        data, server, port = http(tag, seen)
        records[tag] = data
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
    b = records['performance']
    require(all(a[k] == b[k] for k in ('plan', 'capacity', 'reservation', 'exit'))
            and BASE['ARENA']['peak'](a, b) <= 0, 'paired resources')
    before, current = a['rows'], b['rows']
    gains, failed = PRIOR['decide'](before, current, TIERS)
    # Reuse the exact 200K restore path checks. The separate 10% read
    # improvement target in that storage study is specific to its I/O change.
    reads = READ['check_hits'](before[-3:], current[-3:])
    print('11 retrievals, two ordinary 15-request matrices. 200K restores (ms)', reads['ms'])
    print('decode gains', gains, 'misses', failed)
    return finish, failed


def partial_writes(original, actual):
    require(actual == original[:3] + [
        'PASS pre-I/O worker failures before and after commit',
        'PASS pwrite returned 4096/8192 before and after commit, '
        'unpublished, zero bytes charged after release'], 'positive partial writes')


def host():
    pinned(HERE / 'events.cpp.in',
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
    # The old short-write hook actually exits before calling pwrite.
    original = (HERE / 'cache-events.txt').read_text().splitlines()
    require(original == [
        'PASS 5 optional refusals and 6 genuine device errors',
        'PASS 5 ordered barriers, 88 early ranges, 6 committed, exact restore',
        'PASS abort, commit failure, cancel, wait, copy, free, layout and record faults',
        'PASS short writes before and after commit remain unpublished'], 'checkpoint faults')
    partial_writes(original, (HERE / 'cache-partial.txt').read_text().splitlines())
    require((HERE / 'cache-probe.txt').read_text().splitlines() == [
        'PASS canonical offsets, split checks, mutable tail, exact restore',
        'PASS 10 unpublished, mismatched, cancelled and failed writes'], 'staged transfer')
    require((HERE / 'cache-stream.txt').read_text().splitlines() == [
        'PASS 16 cases: 2 optional refusals, 13 fatal, 1 normal'], 'stream faults')
    print('33 cache cases, stream and staging guards, checkpoint publication and faults')


def long_save():
    """Compare whole synchronous 44K calls, never adjust TTFT for acceptance."""
    names = HC['PREV']['manifest'](PREVIOUS['HERE'], PREVIOUS['MANIFEST'])
    prior = json.loads(pinned(PREVIOUS['HERE'] / 'performance.json', names['performance.json']))
    old, new = prior['rows'][9], read('performance')['rows'][9]
    for row in (old, new):
        restore, save = row['cache']
        require(restore['event'] == 'restore' and restore['prefix'] == 0
                and save['event'] == 'save' and save['error'] == 'none'
                and save['prefix'] == 45049 and row['length'] == 45056, '44K cache path')
    size = WAVES['TILES']['RULES']['aligned_bytes'](45049)
    require(all(old[k] == new[k] for k in ('actual_input', 'actual_output',
                                           'prompt_sha256', 'output_sha256'))
            and size == 1131880448 and old['cache'][-1]['ms'] == 631.963
            and new['cache'][-1]['ms'] == 3301.091 > 1911.2056, 'long save observation')
    change = (new['ttft'] - old['ttft']) * 1000
    wait = new['cache'][-1]['ms'] - old['cache'][-1]['ms']
    print('44K vs previous study, ms', 'first token', round(change, 3),
          'save', round(wait, 3), 'remaining difference', round(change - wait, 3))


def programs(root):
    pair = read('identity')
    original = pinned(root / 'firstsave-program/q4t', PROGRAM)
    rebuilt = pinned(root / 'firstsave-program/q4t-rebuilt', REBUILT)
    require(normalized(original, pair['before']) == normalized(rebuilt, pair['after']),
            'non-identity changes in research rebuild')
    pinned(root / 'viewbase-program/q4t', PRIOR['CAPS']['viewbase'][2])
    pinned(root / 'full-firstsave.py', 'ca22d2cd7a6872eeb57f3c3156848910c05f09b67db847956373682c040ffdcf')
    pinned(root / 'firstsave-host.sh',
           '48f61ce7ac800110840b168ae14613c1e95d13761ac77fe95521065dfab55d54')
    pinned(root / 'firstsave-events.cpp.in',
           '34e5edf220350eafa2b7ccccfb9287b0bf16d5c0cc7f98e3009e33a0c0fc1a48')
    pinned(root / 'firstsave-partial.cpp.in',
           'b109accb123ee8d1d4adcb3326a8bb42bfb0cbd0eae632b75144cb8635dd1dd6')
    pinned(root / 'firstsave-host/partial',
           '88df5a9be9056bb6ae94849aab8108bbeb8223a16cb097746854b5826effb505')
    pinned(root / 'firstsave-host/contracts',
           'cff0d61ff853cb1de4ba770b2dace6227fe9580f7acb2e103facd7106dca49a1')
    pinned(root / 'firstsave-host/events',
           '2ef560c64ed6a97f43ebe398b2cd8b09b7b57d91b28480068b4c6ec5c9e977a1')
    pinned(root / 'firstsave-host/stream',
           '08f3453ffd68aabae0c8b73aec5ae9e3188d14a5fc64943d65ac33fdddce423c')
    pinned(root / 'firstsave-host/probe',
           '03aa30d96e5fd24be0c9e489a262ee5dc8af56816947c253c7dd0fe0dea5a00a')
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('q4t_text_contracts', 'contracts'), ('compare.cu', 'scan_source'),
                      ('compare', 'scan_program'), ('score', 'score_program')]:
        pinned(root / 'firstsave-program' / name, numeric_run[key])
    pinned(root / 'verify-firstsave.py', numeric_run['driver'])
    pinned(root / 'firstsave-required.out',
           '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04')
    pinned(root / 'viewbase-program/CMakeCache.txt', PRIOR['BUILD'])
    print('Retained programs verified')


MANIFEST = 'd7c4be6366b99f3954176d34855ce388ccb6c1b4cb1fe630723a8fc920a2cc09'
FIVE_MISSES = [(45056, '44K prefix save')]


def verify():
    names = HC['PREV']['manifest'](HERE, MANIFEST)
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    identity(read('identity'))
    host()
    long_save()
    fragments()
    finish, seen, failed = pilot()
    require(not failed, 'pilot')
    finish, result = audit(finish, seen)
    require(len(seen) == 13 and result == (0, 0, 6), 'strict comparison or prior witness')
    end, failed = validation(numeric(finish), seen)
    require(len(seen) == 54 and failed == FIVE_MISSES, 'five-tier decision')
    require(failed and not any('natural' in s for s in names), 'stop after five tiers')
    print('Ordinary HTTP five-tier stop')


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
