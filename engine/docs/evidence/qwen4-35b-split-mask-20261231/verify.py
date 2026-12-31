"""Replay the 35B split prefill projection masks with no speculative decoding."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'qwen4-35b-prefix-area-20261231'
CONTROL = HERE.parent / 'qwen4-35b-row-pair-20261231'
AREA = runpy.run_path(str(ORIGINAL / 'verify.py'))
ROUND, BASE, RUN, TILES = (AREA[k] for k in ('ROUND', 'BASE', 'RUN', 'TILES'))
require = AREA['require']
GDN = TILES['GDN']
FLAG = AREA['FLAG']
MODES = [
    '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
    '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
]
MARKERS = [
    '[study] prefix_area=1 k=256 sample=16 tile=32 stages=1',
    '[study] prefix_area=1 k=2048 sample=16 tile=64 stages=2',
    '[study] prefix_area=1 k=4096 sample=16 tile=64 stages=2',
]
FIRST = (
    '83d6b0fce60eeac74ccc72daf6f0ffa671868fcc',
    'ad80f27599d475c58a45db4e58fecfe27cc10fe4',
    'd57301044ef418bb83d4115b4f0e0b603309890b1f2815c9ecf5cbbd587166f7',
)
SECOND = (
    '9f9848c047d1a516fe2c91435e97536a54966a19',
    'e6d62d012ff4a87a673345d310489f6bc6ba03ed',
    'b81573bc0172bb214f28cf077037bfa2f1bf33917ebbde273a33b62e70d059f7',
)
PARENT = 'fc2025268436c616ce00ca45fa11ed89693a888a'
PROBE = '57c5c8ac9bb5ec1e0e9acdea62e54fefc88f92580c5509723725636d27b588c0'
DRIVER = '709cfac678b5cdf7a525c96ca1e0fb5f90a8dc228e4b9c3069f4bb65bfc54950'
PINS = {
    'cold-rowpair.json': 'b6010bf5292b441b268ced074d0e3f9831626349f0b5c50a7a0b64de997097a2',
    'pilot-rowpair.json': '1d8f8b3b82636305da2209f41cb74918739e0499934c589c2b730e9ca9b7cb50',
    'pilot-rowpair-modes.json': '426937026d50f90d7c1720eabf7e92a5237975a540440769b29a34478351c4fd',
    'natural.json': 'a4de8ea4cc02114ba5a66ebbaeca4029334191222129d642297a3c2097bb4679',
    'plain.json': 'ae5ffe624040d6d5aa60242552742f5661828d22e9ba219827a1234b90a86620',
    'probe-regarea.json': '9829b0226e7a728c398ed0d88ff95d88a229ef30eadf54599f880e5acd0e63d2',
}
CHANGES = {
    FIRST[0]: {
        'include/q4t/model/linear.h': '8332d20bb2370db8707cc05fe2d7b694ef240d55047fc30cfbb225439f266ee8',
        'src/model/ordered_projection.cu': '38bde899657b87a7795cb7233cb0728c334622d6d586ec24e2c87a4c4141813c',
        'src/model/projection_area.cuh': 'ea97072cde8c5e00f869ea7dbd41d02002fa329de7c6ffb205b17521e40be336',
    },
    SECOND[0]: {
        'include/q4t/model/linear.h': 'f14be6f7de8d75bd156448858613b3fa821ca52a89fbd9e70231e3eb2ae99803',
    },
}


def read(tag):
    return json.loads((HERE / f'{tag}.json').read_bytes())


def expect_command(tag, port):
    if tag == 'cold-inputmask':
        return [arg.replace('pilot-', 'cold-').replace('1024,4096', '45056')
                for arg in expect_command('pilot-inputmask', port)]
    if tag == 'profile-splitmask':
        command = expect_command('pilot-splitmask', port)
        root = ROUND['ROOT']
        return [*(arg.replace('pilot-splitmask', tag) for arg in command[:5]),
                'Q4T_STUDY_MASK_STATS=1', 'Q4T_EXEC_DIAGNOSTIC=1', 'Q4T_LAYER_TIMING=1',
                'Q4T_LAYER_SUBTIMING=1', 'Q4T_QSA_SUBTIMING=1',
                '$ENGINE/tools/evalscope/.venv/bin/python', '-IB',
                root + '/profile-splitmask.py', '--port', port]
    kind, name = tag.split('-')
    original = kind + '-regarea'
    return [part.replace('regarea', name).replace('kvstride', 'rowpair')
            for part in AREA['expect_command'](original, port)]


def lease(tag, previous, pids, rows=(), child=None):
    record = read(tag + '-lease')
    start, stop = read(tag + '-window')
    raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    lo, hi = start['monotonic'], stop['monotonic']
    finished, port = record['finished'], record['command'][-1]
    seconds = {'pilot': 520, 'probe': 150, 'profile': 520, 'cold': 320}[tag.split('-')[0]]
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == finished['pid'] > 0
            and previous < lo < hi <= finished['monotonic'] <= lo + seconds
            and type(record['child_returncode']) is int and record['child_returncode'] == 0
            and stop['status'] == record['status'] == 'COMPLETED'
            and record['retained_samples_sha256'] == sha256(raw).hexdigest()
            and record['compute_backend'] == 'nvml' and record['external_lease'] is False
            and record['lock_path'] == 'gpu-exclusive.lock'
            and record['retained_samples'] == len(samples) > 0
            and record['performance_acceptance'] is False and record['poll_interval_seconds'] == 1
            and port.isdecimal() and 0 < int(port) < 65536
            and record['command'] == expect_command(tag, port), 'lease, sequence or outcome')
    GDN['monitor_session'](record, samples)
    GDN['ordered_pids'](samples, lo, hi, pids)
    if rows:
        GDN['check_coverage'](samples, [(pids[0], rows)])
        BASE['JOINT']['check_window']([start, stop], record, seconds, rows)
    if child is not None:
        first = min(s['monotonic'] for s in samples if s['pids'])
        require(child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] <= first and pids == [child['child_pid']],
                'probe process')
    return finished['monotonic'], port


def mode(data, log, first):
    source, workspace, binary = FIRST if first else SECOND
    require(log['source'] == source and log['workspace'] == data['workspace'] == workspace
            and data['binary'] == binary and log['lines'] == MODES
            and data['server_log_sha256'] == log['server_log_sha256']
            and log['study'] == (MARKERS if first else [MARKERS[1]])
            and '--no-mtp' in data['server']['argv']
            and data['server']['effective_q4t_environment'] == {FLAG: '1'}
            and sorted(log['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'source, mode or projection dispatch')


def http(data, base, port):
    args = list(base['server']['argv'])
    args[5] = port
    require(data['server'] == dict(base['server'], argv=args, effective_q4t_environment={FLAG: '1'})
            and data['exit']['http_output_checks_passed'] is True
            and data['exit']['performance_acceptance'] is False, 'HTTP contract')
    TILES['check_plan'](data, base, False)
    for run in (base, data):
        rows = run['rows']
        RUN.OLD['cleanup'](run)
        RUN.OLD['performance'](rows, [1024, 4096], 3)
        RUN.OLD['cache_paths'](rows, quality=False)
        BASE['STAGING']['HC']['single_stream'](rows)
        TILES['check_streams'](rows)
    require(BASE['ARENA']['peak'](base, data) <= 0
            and data['reservation'][-1]['plan_sha256'] == base['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA peak or cleanup')
    for row, ref in zip(data['rows'], base['rows'], strict=True):
        require(all(row[k] == ref[k] for k in ('length', 'actual_input', 'actual_output',
                                               'finish', 'prompt_sha256', 'output_sha256')),
                'input, emitted text and termination')
    return AREA['decide'](base['rows'], data['rows'])


def projection_shapes():
    # Each chunk has 30 GDN and 10 full-attention layers. One additional
    # 2048 -> 8192 projection precedes the second layer.
    for layer in range(40):
        if layer == 1:
            yield 2048, 8192
        yield 256, 8192
        yield 2048, 8192
        if layer % 4 != 3:
            yield 2048, 4096
        yield 4096, 2048
        yield 256, 8192
        yield 2048, 1024


def sample(line, m, k, n):
    match = re.fullmatch(
        r'\[split\] m=(\d+) n=(\d+) k=(\d+) norm=(\d+\.\d{6}) '
        r'screen=(\d+\.\d{6}) repair=(\d+\.\d{6}) selected=(\d+) '
        r'groups=(\d+) batches=(\d+) tiles=(\d+)', line)
    require(match is not None, 'invalid sample record')
    parts = match.groups()
    require(tuple(map(int, parts[:3])) == (m, n, k), 'wrong chunk or projection')
    # Integer nanoseconds reproduce the six printed fractional digits in ms.
    norm, screen, repair = (int(v.replace('.', '')) for v in parts[3:6])
    redo, groups, batches, tiles = map(int, parts[6:])
    require(norm > 0 and screen > 0, 'missing timing')
    if k == 256:
        require((repair, redo, groups, batches, tiles) == (0, 0, 0, 0, 0),
                'resident path cannot report separate repairs')
    else:
        max_tiles = ((m + 63) // 64) * (n // 64)
        require(repair > 0 and 0 <= tiles <= max_tiles
                and tiles <= batches <= 4 * tiles
                and tiles + (batches - tiles) * 256 <= groups <= min(batches * 256, m * (n // 4))
                and groups <= redo <= min(m * n, 4 * groups)
                and 4 * groups - redo <= 3 * min(m * (n // 64), 64 * tiles),
                'inconsistent repair bounds')
    return dict(calls=1, coordinates=m * n, norm_ns=norm, screen_ns=screen,
                repair_ns=repair, selected=redo, groups=groups, batches=batches, tiles=tiles)


def totals(lines):
    """Keep prefill chunks, resident kernels and separate repairs distinct."""
    expected = ((length, m, k, n)
                for length, chunks in [(1024, (1024,)), (16384, (4096, 4096, 4096, 4095))]
                for m in chunks for k, n in projection_shapes())
    summary = {}
    for line, (length, m, k, n) in zip(lines, expected, strict=True):
        row = sample(line, m, k, n)
        dest = summary.setdefault(str(length), {}).setdefault(f'{k}x{n}', {})
        for key, value in row.items():
            dest[key] = dest.get(key, 0) + value
    return summary


def profile_check(report, control, plain):
    srv = report['server']
    cfg = control['server']
    require((report['source'], report['workspace'], srv['binary']) == FIRST
            and report['lines'] == MODES + MARKERS and report['driver'] == DRIVER
            and all(srv[k] == cfg[k] for k in ('tool', 'options'))
            and '--no-mtp' in srv['options'] and srv['exit'] == 0
            and int(report['pid']) > 0 and re.fullmatch('[0-9a-f]{64}', srv['server_log'])
            and srv['quota']['peak_bytes'] <= cfg['quota']['peak_bytes']
            and not srv['quota']['poisoned'] and all(srv['quota'][k] == 0 for k in
                ('charged_bytes', 'live_bytes', 'pending_bytes', 'unknown_bytes',
                 'contract_failures', 'backend_failures'))
            and [(e['event'], e['prefix'], e['error']) for e in srv['cache']] ==
            [('restore', '0', 'none'), ('save', '16383', 'none')], 'diagnostic server')
    end = srv['reservation'][-1]
    require(end['event'] == 'finalized' and end['freed'] == end['count'] == end['allocated']
            == cfg['reservation'][-1]['count'] and end['plan_sha256'] ==
            cfg['reservation'][-1]['plan_sha256'], 'diagnostic reservation')
    ids = set()
    for n, row, request in zip((1024, 16384), report['rows'], srv['requests'], strict=True):
        a, = [v for v in control['rows'] if v['length'] == n and v['index'] == 2]
        b, = [v for v in plain['rows'] if v['length'] == n and v['index'] == 2]
        stream = row['q4t']
        require(all(a[k] == b[k] == row[k] for k in
                    ('length', 'kind', 'index', 'source_sha256', 'input_sha256'))
                and row['entry'] == a['entry'] and stream['input_sha256'] == row['input_sha256']
                and stream['output_sha256'] == a['q4t']['output_sha256']
                and stream['prompt_tokens'] == n and stream['finish'] == 'length'
                and stream['completion_tokens'] == stream['chunks'] == 256
                and request['id'] == stream['request_id'] and request['outcome'] == 'success'
                and request['released'] == '1' and request['id'] not in ids,
                'diagnostic input or stream')
        ids.add(request['id'])
    require(all(e['request'] == srv['requests'][1]['id'] for e in srv['cache']),
            'diagnostic cache owner')
    return ids


def cold_guard(control, candidate):
    a = ROUND['metrics'](control, 45056)
    b = ROUND['metrics'](candidate, 45056)
    missed = [k for k in ('ttft', 'first', 'total') if b[k] >= a[k]]
    if b['decode'] < a['decode']:
        missed.append('decode')
    save, = [e['ms'] for e in candidate[0]['cache'] if e['event'] == 'save']
    if not 0 < save <= 1911.2056:
        missed.append('save')
    return dict(before=a, candidate=b, save_ms=save, missed=missed)


def cold(previous, ids):
    tag = 'cold-inputmask'
    data, log = read(tag), read(tag + '-modes')
    mode(data, log, False)
    base = json.loads((CONTROL / 'cold-rowpair.json').read_bytes())
    end, port = lease(tag, previous, [log['pid']], data['rows'])
    args = list(base['server']['argv'])
    args[5] = port
    require(base['binary'] == json.loads((CONTROL / 'pilot-rowpair.json').read_bytes())['binary']
            and not base['server']['effective_q4t_environment']
            and data['server'] == dict(base['server'], argv=args, effective_q4t_environment={FLAG: '1'})
            and data['exit']['http_output_checks_passed'] is True
            and data['exit']['performance_acceptance'] is False, '44K HTTP')
    TILES['check_plan'](data, base, True)
    for run in (base, data):
        rows = run['rows']
        RUN.OLD['cleanup'](run)
        RUN.OLD['performance'](rows, [45056], 3)
        RUN.OLD['cache_paths'](rows, quality=False)
        BASE['STAGING']['HC']['single_stream'](rows)
        TILES['check_streams'](rows)
        ids.update(row['response_id'] for row in rows)
    require(len(ids) == 26 and BASE['ARENA']['peak'](base, data) <= 0
            and data['reservation'] == base['reservation']
            and data['reservation'][-1]['freed'] == 1289, '44K identities or resources')
    for row, ref in zip(data['rows'], base['rows'], strict=True):
        require(all(row[k] == ref[k] for k in ('length', 'actual_input', 'actual_output',
                                               'finish', 'prompt_sha256', 'output_sha256')),
                '44K input, output or termination')
    decision = cold_guard(base['rows'], data['rows'])
    print('44K', decision)
    return decision, end


def compare_elf(before, after):
    """Permit changes only in non-loaded nvcc temporary source names."""
    require(before[:6] == b'\x7fELF\x02\x01' and before[:64] == after[:64]
            and len(before) == len(after), 'ELF header')
    phoff, shoff = struct.unpack_from('<QQ', before, 32)
    phsize, phnum, shsize, shnum, names = struct.unpack_from('<5H', before, 54)
    require(phsize == 56 and shsize == 64 and 0 < names < shnum, 'ELF tables')
    segments = []
    for i in range(phnum):
        kind, _, base, _, _, size = struct.unpack_from('<II4Q', before, phoff + i * phsize)
        if kind == 1:
            require(base + size <= len(before)
                    and before[base:base + size] == after[base:base + size], 'PT_LOAD mismatch')
            segments.append(dict(offset=base, size=size,
                                 sha256=sha256(before[base:base + size]).hexdigest()))
    require(bool(segments), 'missing PT_LOAD')
    strings, = struct.unpack_from('<Q', before, shoff + names * shsize + 24)
    tables = []
    for i in range(shnum):
        name, kind, flags, _, off, size = struct.unpack_from('<II4Q', before, shoff + i * shsize)
        if before[strings + name:strings + name + 8] == b'.strtab\x00':
            require(kind == 3 and not flags & 2 and off + size <= len(before), 'symbol string table')
            tables.append((off, off + size))
    (start, stop), = tables
    require(before[:start] == after[:start] and before[stop:] == after[stop:],
            'unexpected change outside .strtab')
    changed = 0
    pat = re.compile(rb'tmpxft_[a-f0-9]{8}(_00000000-\d+_[^/]+\.cudafe1\.cpp)')
    for a, b in zip(before[start:stop].split(b'\0'), after[start:stop].split(b'\0'), strict=True):
        if a != b:
            x, y = pat.fullmatch(a), pat.fullmatch(b)
            require(x and y and x[1] == y[1], 'unrelated symbol change')
            changed += 1
    return dict(original=sha256(before).hexdigest(), rebuilt=sha256(after).hexdigest(),
                segments=segments, changed_names=changed)


def rebuild(root):
    return {name: compare_elf((root / 'rowpair-program' / name).read_bytes(),
                              (root / 'splitmask-strict' / name).read_bytes())
            for name in ['q4t', 'q4t_text_capture']}


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    require(not git('diff', '--name-only', '1d922a3398e6165fc6ef0f7bfe7b876fd8c96fa0',
                    PARENT, '--', 'src', 'include', 'cmake', 'CMakeLists.txt', 'tools/verify'),
            'control source drift')
    for parent, revision in ((PARENT, FIRST[0]), (FIRST[0], SECOND[0])):
        require(git('rev-parse', revision + '^').decode().strip() == parent, 'study parent')
        delta = set(git('diff', '--name-only', parent, revision).decode().splitlines())
        require(delta == CHANGES[revision].keys() | {'docs/STATUS.md', 'docs/log/2026-12-31.md'},
                'study scope')
        for path, digest in CHANGES[revision].items():
            require(sha256(git('show', revision + ':' + path)).hexdigest() == digest, path)
    require(set(CHANGES[SECOND[0]]) == {'include/q4t/model/linear.h'}, 'dispatch change')


def check_programs(root):
    require(rebuild(root) == read('strict-rebuild'), 'rebuilt strict ELF')
    for name, digest in [('splitmask-program/q4t', FIRST[2]), ('splitmask-program/probe', PROBE),
                         ('profile-splitmask.py', DRIVER), ('inputmask-program/q4t', SECOND[2])]:
        require(sha256((root / name).read_bytes()).hexdigest() == digest, name)


def evidence():
    path = HERE / 'SHA256SUMS'
    require(sha256(path.read_bytes()).hexdigest() == '45b760028755427855c242d179353b3cd4cf3c83f97fdcdc1ed2d7fbbd8f2782',
            'manifest')
    pins = {n: h for h, n in (line.split('  ') for line in path.read_text().splitlines())}
    meta = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == pins.keys(), 'records')
    for name, digest in pins.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    plain = HERE.parent / 'qwen4-35b-staging-20261230'
    for name, digest in PINS.items():
        folder = {'plain.json': plain, 'probe-regarea.json': ORIGINAL}.get(name, CONTROL)
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)


def pilots():
    before = json.loads((CONTROL / 'pilot-rowpair.json').read_bytes())
    info = json.loads((CONTROL / 'pilot-rowpair-modes.json').read_bytes())
    require(info['source'] == '1d922a3398e6165fc6ef0f7bfe7b876fd8c96fa0'
            and before['binary'] == 'c78420bbe4013570fcff356e51438951965e4ea21066f9d45c4c2d6811f145d9'
            and info['workspace'] == before['workspace'] and info['lines'] == MODES
            and info['server_log_sha256'] == before['server_log_sha256']
            and not before['server']['effective_q4t_environment'], 'ordinary control')
    ids = {row['response_id'] for row in before['rows']}
    tag = 'pilot-splitmask'
    data, log = read(tag), read(tag + '-modes')
    mode(data, log, True)
    end, port = lease(tag, 0, [log['pid']], data['rows'])
    require(http(data, before, port) == [(1024, 'TTFT'), (4096, 'TTFT')], 'first decision')
    ids.update(row['response_id'] for row in data['rows'])
    probe = read('probe-splitmask')
    child = probe['child']
    end, _ = lease('probe-splitmask', end, [child['child_pid']], child=child)
    require(probe['workspace'] == FIRST[1] and probe['program'] == PROBE
            and probe['study'] == [MARKERS[1], MARKERS[0], MARKERS[2]]
            and probe['cases'] == AREA['read']('probe-regarea')['cases'], 'original probe results')
    AREA['check_cases'](probe['cases'])
    for k in (256, 2048, 4096):
        for sign in (-1, 1):
            AREA['within_interval'](k, sign)
    report = read('profile-splitmask')
    end, _ = lease('profile-splitmask', end, [report['pid']])
    ids.update(profile_check(report, json.loads((CONTROL / 'natural.json').read_bytes()),
                             json.loads((HERE.parent / 'qwen4-35b-staging-20261230' /
                                         'plain.json').read_bytes())))
    results = totals((HERE / 'samples.txt').read_text().splitlines())
    require(results == read('projection-totals'), 'sample accounting')
    print('16 differential fixtures, 2 diagnostic streams and 1155 projections verified')
    tag = 'pilot-inputmask'
    data, log = read(tag), read(tag + '-modes')
    mode(data, log, False)
    end, port = lease(tag, end, [log['pid']], data['rows'])
    require(http(data, before, port) == [], 'second decision')
    ids.update(row['response_id'] for row in data['rows'])
    require(len(ids) == 20, 'distinct response IDs')
    return end, ids


def verify():
    evidence()
    previous, ids = pilots()
    result, _ = cold(previous, ids)
    require(result['missed'] == ['total', 'decode'], 'unexpected 44K decision')
    strict = read('strict-rebuild')
    require(strict['q4t']['original'] == json.loads(
                (CONTROL / 'pilot-rowpair.json').read_bytes())['binary']
            and all(len(v['segments']) == 2 for v in strict.values()), 'strict control')
    print('NO_GO. First candidate missed both short TTFT thresholds. '
          'Second missed 44K median total and decode.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path, metavar='DIR')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
