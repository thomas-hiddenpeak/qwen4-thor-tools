"""Replay the 4096-prefill, ordinary 35B GDN capacity experiment offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / 'qwen4-35b-split-mask-20261231/verify.py'))
READ = runpy.run_path(str(HERE.parent / 'qwen4-35b-read-overlap-20261231/verify.py'))
BASE, RUN, TILES, GDN, require = (
    OLD[k] for k in ('BASE', 'RUN', 'TILES', 'GDN', 'require'))
TIERS = [1024, 4096, 8192, 45056, 204800]
ROOT = '$ENGINE/.q4t-work/'
WORK = ROOT + 'short-35-20261230/'
EXE = ROOT + 'q4-35b-20261229/build/q4t'
NUMERIC, MATRIX = 'numeric-viewall', 'viewall-validation'
PARENT = '4766e788e8ed41229c3c230b1b60742a543ef36b'
CAPS = {
    'viewbase': ('8d2dc842cc49fa1b8289d90a3c2815369e916018',
                 '1638853caed9a1964c35ef441f14d298624d2fc3',
                 'b610a3b466a40ab699de3ca33cec4d62850b91b83129d82af46afb89434cf715', 16),
    'viewcap': ('332715593dbad3db749207b202c55ac27a04dabd',
                'a675b2baf4460bd76ad647f02e07cad1a3e4671c',
                '727f8f5bbcf392931d66852243765c5de9d474567a65640f9b2a16d1d1783d1f', 26),
    'viewall': ('4d9b59c8f99a0c11b3e46bf7ac6dd328cf5e719f',
                '771d19f2beb19b6b7b96f18dd7f8585e62b64ea8',
                'c9aab4dc48b5d1f472b2f9280f105956d27dc9e125279da82dec8952f1740cd1', 30),
}
PROBES = {
    'viewcap': '3723d44089fad948acbd0f63668c87346889b8ecb3b88e078532a097199af93f',
    'viewall': '9e09a8c652077b624a2a30f037a54567f5b62cf55d7bd6774f96542d09caa9ac',
}
RUNNER = 'bfbf9c66ff1d117387a73945d5f3c07d848e71dc2f7b328dff1c9753c1bbdf0b'
BUILD = 'd756a846ea7894fab09689404b7b49cbd23d4a2d0b13b5fb2a0e2d92802c9c9e'
PREPARED = '6cb1814a0f6b51505d33a39bc5d08d93d4f39759f4c377c4589c4326e07ab4b1'


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def pinned(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, str(path))
    return data


def expected_command(tag, port):
    if tag.startswith('pilot-'):
        variant = tag.removeprefix('pilot-')
        require(variant in CAPS, 'unexpected pilot')
        ref = ('readpipe/.q4t-work/readpipe-validation/performance' if variant == 'viewbase'
               else 'viewbase/.q4t-work/pilot-viewbase/http')
        cmd = ['python3', '-B', 'tools/evalscope/run_acceptance.py', '--mode', 'performance',
               '--perf-lengths', '1024,4096', '--request-deadline-ms', '5400000',
               '--perf-repeats', '3', '--binary', EXE, '--model-dir', '$MODEL',
               '--qwen4-35b', '--max-prefill', '4096', '--output', f'.q4t-work/{tag}/http',
               '--fixtures', ROOT + 'q4-35b-perf-20261229/fixtures/performance',
               '--reference', WORK + ref + '/results.json']
    elif tag.startswith('probe-'):
        variant = tag.removeprefix('probe-')
        require(variant in PROBES, 'unexpected probe')
        cmd = [WORK + variant + '-program/probe']
    else:
        variant = 'viewall'
        cmd = ['python3', '-IB']
        if tag == NUMERIC:
            cmd.extend([WORK + 'verify-viewall.py', CAPS['viewall'][2]])
        elif tag == MATRIX:
            cmd.extend([WORK + 'full-viewall.py', CAPS['viewall'][2], CAPS['viewbase'][2]])
        else:
            raise ValueError('unexpected phase')
    home = WORK + variant + '/.q4t-work/' + tag + '/isolated-home'
    return ['env', 'HOME=' + home, 'XDG_CACHE_HOME=' + home + '/.cache',
            'XDG_STATE_HOME=' + home + '/.local/state', *cmd, '--port', port]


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
    elif tag == NUMERIC:
        READ['PARENT']['processes'](window, samples, read(tag)['processes'])
    else:
        child = read(tag)['child']
        # No NVML sample observed either very short standalone probe.
        require(child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] < hi and child['child_pid'] > 0
                and len(samples) == 3 and all(s['pids'] == [] for s in samples),
                'standalone probe coverage')
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def check_capacity(data):
    limit = dict(max_prefill=4096, max_len=208896, max_seq=1)
    cap = data['capacity']
    require(cap['requested'] == cap['reported_requested'] == cap['effective'] == limit
            and cap['matches_requested'] is True and cap['source'] == 'server effective capacity report'
            and cap['budget_enabled'] == '1' and cap['budget_feasible'] == 'true', 'capacity')
    for item in data['reservation']:
        require(item['status'] == 'PASS' and item['count'] == item['allocated'] == 1289
                and item['device_bytes'] == 30337749264 and item['plan_sha256'] == PREPARED
                and not item['release_unknown'], 'reservations')
    end = data['reservation'][-1]
    require(end['event'] == 'finalized' and end['freed'] == end['consumed'] == 1289
            and not end['unhanded_remaining'] and not end['handed_live'], 'release')
    quota = data['quota']
    require(quota['event'] == 'server_destroyed' and not quota['poisoned']
            and all(quota[k] == 0 for k in ('entries', 'charged_bytes', 'pending_bytes',
                    'live_bytes', 'unknown_bytes', 'contract_failures', 'backend_failures'))
            and BASE['ARENA']['peak'](data, data) == 0, 'destroyed quota')


def marker(variant):
    layers = CAPS[variant][-1]
    slot = 50725120 if layers == 16 else 38928640
    return f'[35b] gdn_decode_views layers={layers} front=134435072 slot={slot} workspace=958726144'


def check_early_write(markers, rows, tag):
    # The 4K chunk boundary differs by one 4K page group from the old
    # 8192-token schedule. Only fully committed 8 MiB blocks may move.
    targets = [r for r in rows if r['length'] == 204800]
    if tag == 'small':
        require(not targets and not markers, 'unexpected early write')
        return
    prefix = 204799 if tag == 'long' else 204788
    total = 4916412416 + (10 * 6 * 4096 if tag == 'long' else 0)
    require(len(markers) == 1 and len(targets) == (1 if tag == 'long' else 3)
            and all(r['actual_input'] == prefix + 1 for r in targets), 'write scope')
    row, line = targets[0], markers[0]
    text = re.fullmatch(
        r'\[prefix-kv\] request=(\S+) prefix=(\d+) ready=(\d+) blocks=(\d+) '
        r'early_bytes=(\d+) tail_bytes=(\d+) early_ms=(\d+\.\d{3}) '
        r'tail_ms=(\d+\.\d{3}) saved=1', line)
    require(text and text[1] == row['response_id'], 'stage and request identity')
    length, ready, blocks, early, tail = (int(text[i]) for i in range(2, 7))
    work, final = map(float, (text[7], text[8]))
    size = 8 << 20
    last = (length - 1) // 4096 * 4096
    require(length == row['actual_input'] - 1 and length in (204788, 204799)
            and last == ready and 0 < ready < length and length * 20480 >= 2 << 30,
            'uncommitted rows')
    require(early == blocks * size == (ready * 2048 // size) * 10 * size
            and 0 < tail < total == early + tail, 'staged extent coverage')
    save = row['cache'][-1]
    require(save['event'] == 'save' and save['prefix'] == length
            and save['layout'] == 'target' and save['source'] == 'shared'
            and save['disk_bytes'] >= total and save['error'] == 'none'
            and min(work, final) > 0 and abs(save['ms'] - work - final) < .0011,
            'transfer and pool accounting')
    return early, tail, work, final


def http(tag, variant, seen):
    data, meta = read(tag), read(tag + '-modes')
    source, workspace, digest, _ = CAPS[variant]
    pilot = tag.startswith('pilot-')
    quality = tag in ('small', 'long')
    count = {'small': 9, 'long': 2}.get(tag, 6 if pilot else 15)
    # The four sequential servers use one candidate harness. The strict
    # binary is still the one built before either layout change.
    if tag == 'control':
        workspace = CAPS['viewall'][1]
    require(meta['source'] == source and meta['workspace'] == data['workspace'] == workspace
            and meta['server_log_sha256'] == data['server_log_sha256']
            and data['binary'] == digest and data['runner'] == RUNNER
            and data['build_cache'] == BUILD and data['evalscope'] == '1.12.0'
            and meta['lines'] == OLD['MODES'] and not meta['study']
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and meta['storage'] == [
                '[35b] stored_vocab rows=248320 bytes=786929152 dense=1017118720 split=1']
            and meta['views'] == [marker(variant)] * (0 if quality else count),
            'model, workspace, storage or GDN mode')
    checked = read('admission')
    require(checked['measured'] == RUNNER and checked['logs'][tag] == data['server_log_sha256']
            and checked['replay'] ==
            '4e568b98e581e27da51afe3d332c4e3c374839336363467ca781088757c348e7',
            'offline admission replay')
    check_capacity(data)
    base = READ['read'](tag if quality else 'performance')
    port = data['server']['argv'][5]
    args = base['server']['argv'][:]
    args[0] = WORK + 'viewbase-program/q4t' if tag == 'control' else EXE
    args[5], args[9] = port, '4096'
    require(data['server'] == dict(base['server'], argv=args) and '--no-mtp' in args
            and not data['server']['effective_q4t_environment']
            and port.isdecimal() and 0 < int(port) < 65536, 'ordinary server argv')
    template = (json.loads((HERE.parent / 'qwen4-35b-wide-repair-20261231' /
                            'pilot-widerepair.json').read_bytes()) if pilot else base)
    require(data['plan'] == template['plan'] and data['exit'] == template['exit'],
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
        RUN.OLD['performance'](rows, TIERS[:2] if pilot else TIERS, 3)
    for old, new in zip(base['rows'][:count], rows, strict=True):
        require(old['prompt_sha256'] == new['prompt_sha256'] and
                (not (pilot or quality) or old['output_sha256'] == new['output_sha256']),
                'reference prompt or text')
    if not pilot:
        require(not (meta['waves'] or meta['layer_save'] or meta['preallocated']), 'prefix mode')
        check_early_write(meta['early'], rows, tag)
    return data, (meta['pid'], rows), port


def decide(before, after, tiers):
    gains = RUN.OLD['comparison'](before, after, tiers)
    failed = []
    for n in tiers:
        a, b = ([r for r in rows if r['length'] == n] for rows in (before, after))
        require(len(a) == len(b) == 3, 'tier sample count')

        def cold(rows):
            return median(r['ttft'] for r in rows) if n == 1024 else rows[0]['ttft']

        if gains[n] < .02:
            failed.append((n, 'decode'))
        if cold(b) > cold(a):
            failed.append((n, 'uncached first token'))
        if b[0]['latency'] >= a[0]['latency']:
            failed.append((n, 'first total'))
        if median(r['latency'] for r in b) >= median(r['latency'] for r in a):
            failed.append((n, 'median total'))
        if tiers == TIERS and n in (1024, 4096, 204800):
            if any(y['latency'] >= x['latency'] for x, y in zip(a[1:], b[1:], strict=True)):
                failed.append((n, 'subsequent total'))
        if n == 45056:
            save = b[0]['cache'][-1]
            require(save['event'] == 'save' and save['prefix'] == 45049, '44K save identity')
            if save['ms'] > 1911.2056:
                failed.append((n, '44K prefix save'))
    return gains, failed


def check_cases(variant, cases):
    pairs = [(0, 0), (4095, 2047), (4096, 2048), (4097, 2048),
             (4096, 2049), (4097, 2049), (65536, 32768)]
    compact = 30 if variant == 'viewall' else len(pairs)
    expected = []
    for i in range(compact + 1):
        q, z = pairs[i % len(pairs)] if i < compact else pairs[-1]
        row = dict(bytes=38928640 if i < compact else 50725120,
                   qkv_raw=q, z_raw=z, compared=12352, mismatch=0)
        if variant == 'viewcap':
            row['guard'] = 256
        expected.append(row)
    require(cases == expected, 'split, overflow, guard or control case')


def prior_cost():
    trace = json.loads(pinned(HERE.parent / 'qwen4-35b-qsa-order-20261231' / 'timeline.json',
                              '643949e3044b160ab05068f69420bef6d1fce7268b7f0928e714d176b2c86668'))
    require(trace['layers'][17:] == [[16, 14, 0, 0, 10]] * 239, 'steady steps')
    ops = trace['stages']['steady']
    a, b = ops['ProjectGdn[386,1,1]'], ops['Input[386,1,1]']
    require((a[0], b[0]) == (14 * 239, 16 * 239), 'ordinary GDN dispatch count')
    print('Earlier 16K mean us per raw and stored projection', a[1] / a[0] / 1e3,
          b[1] / b[0] / 1e3)


def pilots(seen):
    prior_cost()
    finish = 0
    for variant in CAPS:
        tag = 'pilot-' + variant
        data, server, port = http(tag, variant, seen)
        finish, lease_port = lease(tag, finish, 520, [server])
        require(lease_port == port, 'pilot endpoint')
        if variant == 'viewbase':
            baseline = data
            continue
        require(data['capacity'] == baseline['capacity'] and
                BASE['ARENA']['peak'](baseline, data) <= 0, 'pilot resources')
        gains, failed = decide(baseline['rows'], data['rows'], TIERS[:2])
        require(failed == ([(1024, 'decode'), (4096, 'decode')] if variant == 'viewcap' else []),
                'pilot decision')
        print(variant, gains, failed)
        tag = 'probe-' + variant
        result = read(tag)
        finish, _ = lease(tag, finish, 150)
        require(result['program'] == PROBES[variant] and
                result['workspace'] == CAPS[variant][1], 'probe identity')
        check_cases(variant, result['cases'])
        if variant == 'viewall':
            require(result['split'] == ['split=pass layers=30 z=8,13,5,4 regions=5 guard=256'],
                    'region ownership')
    return finish


def numeric(after):
    finish, _ = lease(NUMERIC, after, 900)
    a, b = read(NUMERIC), READ['read']('numeric-readpipe')
    for k in ('mix_source', 'scan_source', 'reference_script', 'hc', 'gdn', 'captures',
              'comparison', 'storage', 'score', 'score_source'):
        require(a[k] == b[k], k)
    require(a['capture'][:-1] == b['capture'][:-1] and a['views'] == [marker('viewall')]
            and a['capture'][-1] == 'views=pass layers=30 words=754974720 raw=68565 '
            'projected=370560 capacity=30 logit_rows=42 vocab=248320 q_raw=0 z_raw=0',
            'real BF16 and logits')
    require(len(a['captures']) == 45 and a['gdn']['cases'] == 36
            and a['gdn']['mismatches'] == a['gdn']['nonfinite'] == 0, 'captures or scan')
    cpu = a['comparison']
    require(cpu['native_first'] == cpu['first'] == 11751
            and cpu['native_second'] == cpu['second'] == 13
            and all(0 <= cpu[k] <= .15 for k in ('logits_l2', 'decode_l2')), 'CPU comparison')
    READ['PARENT']['check_scores'](a['score'])
    pinned(HERE / 'score.cu.in', a['score_source'])
    require((HERE / 'contracts.txt').read_bytes() == (READ['HERE'] / 'contracts.txt').read_bytes(),
            'text contracts')
    print('45 captures, two greedy steps, 42 full logit comparisons, 61 contracts')
    return finish


def validation(after, seen):
    records, servers, ports = {}, [], []
    for tag in ('small', 'long', 'control', 'performance'):
        data, server, port = http(tag, 'viewbase' if tag == 'control' else 'viewall', seen)
        records[tag] = data
        servers.append(server)
        ports.append(port)
    finish, first = lease(MATRIX, after, 4800, servers)
    require(first == ports[0] and len(set(ports)) == len({pid for pid, _ in servers}) == 4,
            'validation endpoints')
    a, b = records['control'], records['performance']
    require(all(a[k] == b[k] for k in ('plan', 'capacity', 'reservation', 'exit'))
            and BASE['ARENA']['peak'](a, b) <= 0, 'paired resources')
    before, current = a['rows'], b['rows']
    gains, failed = decide(before, current, TIERS)
    # Reuse the exact 200K restore path checks. The separate 10% read
    # improvement target in that storage study is specific to its I/O change.
    reads = READ['check_hits'](before[-3:], current[-3:])
    print('11 retrievals, two ordinary 15-request matrices. 200K restores (ms)', reads['ms'])
    print('decode gains', gains, 'misses', failed)
    return finish, failed


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args], text=True).splitlines()

    parent = PARENT
    pins = read('sources')
    changed = {'include/q4t/model/' + name + '.h'
               for name in ('decoder_layer', 'linear_attention', 'model')}
    changed.update('src/model/' + name for name in
                   ('decoder_layer.cu', 'linear_attention.cu', 'model.cu',
                    'gdn_storage.cuh', 'gdn_storage_impl.cuh'))
    for variant, (source, _, _, _) in CAPS.items():
        require(git('rev-parse', source + '^') == [parent], 'parent')
        runtime = git('diff', '--name-only', parent, source, '--', 'CMakeLists.txt',
                      'src', 'include', 'cmake', 'tools/verify')
        require(set(runtime) == (set() if variant == 'viewbase' else changed),
                'runtime scope ' + variant)
        require(changed <= pins[source].keys(), 'source coverage')
        for path, digest in pins[source].items():
            data = subprocess.check_output(['git', '-C', engine, 'show', source + ':' + path])
            require(sha256(data).hexdigest() == digest, path)
        parent = source
    print('Strict parent and the two layout changes verified')


def check_programs(root):
    for variant, (_, _, digest, _) in CAPS.items():
        pinned(root / (variant + '-program') / 'q4t', digest)
    for variant, digest in PROBES.items():
        pinned(root / (variant + '-program') / 'probe', digest)
    numeric_run = read(NUMERIC)
    for name, key in [('q4t_capture_expanded.cpp', 'capture_source'),
                      ('q4t_capture_expanded', 'expanded'), ('q4t_text_capture', 'binary'),
                      ('compare.cu', 'scan_source'), ('compare', 'scan_program'),
                      ('score', 'score_program')]:
        pinned(root / 'viewall-program' / name, numeric_run[key])
    pinned(root / 'verify-viewall.py', numeric_run['driver'])
    pinned(root / 'viewbase-program/CMakeCache.txt', BUILD)
    print('Retained artifacts verified')


MANIFEST = 'd15eb8e62749b2816bbc6a5260f19e20fd24811cdeeae9aa5e4ba888d1b9c930'
FIVE_MISSES = [(4096, 'uncached first token'), (8192, 'uncached first token'), (204800, 'uncached first token'), (204800, 'first total')]


def verify():
    raw = pinned(HERE / 'SHA256SUMS', MANIFEST)
    names = {n: h for h, n in (line.split('  ') for line in raw.decode().splitlines())}
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    seen = set()
    finish, failed = validation(numeric(pilots(seen)), seen)
    require(failed == FIVE_MISSES and len(seen) == 59, 'five-tier verdict')
    require(failed and not any('natural' in name for name in names), 'five-tier stop')
    print('Stopped at paired five-tier validation. No acceptance or natural rerun.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
