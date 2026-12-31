"""Replay the 35B non-speculative BF16 prefix-area study, offline by default."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
import struct
import subprocess

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-kv-stride-20261231'
PEAK = runpy.run_path(str(HERE.parent / 'qwen4-35b-prefix-peak-20261231/verify.py'))
ROUND, BASE, RUN, TILES = (PEAK[k] for k in ('ROUND', 'BASE', 'RUN', 'TILES'))
GDN = TILES['GDN']
require = RUN.require
PARENT = '6c5781454c3dc2bde0c36c102790fd10548cd2af'
FLAG = 'Q4T_STUDY_PREFIX_AREA'
MARKERS = [
    '[study] prefix_area=1 k=256 sample=16 tile=32 stages=1',
    '[study] prefix_area=1 k=2048 sample=16 tile=64 stages=2',
    '[study] prefix_area=1 k=4096 sample=16 tile=64 stages=2',
]
PROBE_MARKERS = [MARKERS[1], MARKERS[0], MARKERS[2]]
SOURCES = {
    'area': ('785daa9819cfc7c59d80d9ed9d70deba010451e2', 'b2cf4d86c46af918ba19c337267fbba01490811a'),
    'regarea': ('770de4f708341ac0ebb0452512d6d724755050aa', '8546827cdf31c9ea9611bf6557b141a403a2a304'),
}
CHANGES = {
    'area': {
        'include/q4t/model/linear.h': '8332d20bb2370db8707cc05fe2d7b694ef240d55047fc30cfbb225439f266ee8',
        'src/model/ordered_projection.cu': 'acbbaf184172c5093a30ee0ed671d8058ed3b958af5f3772d234b63af8b17be4',
        'src/model/projection_area.cuh': '6a2eecbb99d9a34e5bc9795923dacdcab19a8b969ba0e34364d96b585908edb5',
    },
    'regarea': {
        'src/model/projection_area.cuh': '035eeedf61008f71d9c576096179b87dab1485c6d696fb62fad0db0151a118f8',
    },
}
PROGRAMS = {
    'area': {
        'q4t': '8db321324e02cbcaf6faa3267f5497991cd71b73469d315215eec9fd447410ca',
        'probe': '9c44e4c948d686039ce3ff72d7e7dd38a4a742ac3863a769f2e8bc25c409bfe6',
        'q4t_text_capture': '6b4f3306bb54128f55ee533e8e480c644c45c73c0cd19f414e50e2ff69e3cea3',
    },
    'regarea': {
        'q4t': '524bae53eb061c69595a518c83c6ec4930eb9d794430af47d2fa252363991644',
        'probe': 'c4b04a4b28692247ef6a5e476695bc79a6928a659ebe4c3566d99f1210a3dfea',
    },
}
PINS = {
    'numeric-area-lease.json': '132693798c97a40fecf2df9987e09bdd8611d4deae7aea7e71a7ee84d39bd72e',
    'numeric-area-queries.jsonl': '92862b8a52ab44c33481e98e703dadb61e737e688e1166eecd0bee82a93e179f',
    'numeric-area-window.json': 'ff8ebede6a0442de9440875a649ed58dab9fca1acfe2e645adddb32a5ab02573',
    'numeric-area.json': 'a2b0a179cfdd4af457bd0836c3ec10c8be4ef63771a5e7050669c83870339366',
    'pilot-area-lease.json': '873374cfa9d7950c673b0f3fc0f88c54a5e630095ea859425353d9141b1506b7',
    'pilot-area-modes.json': 'a8075b8dda6b1500236ff2e8e4f1fc63c45cfcc4249aa3628854b32e4a6706a9',
    'pilot-area-queries.jsonl': '59c4caf053e351bbe4978cd73cd6714223f19257cc9923d6c8d6e6d60deb9c31',
    'pilot-area-window.json': '2cfdbbc923466ac1a706d6a10b607c0c66f6429118a02aa8894a61d6a33d8d73',
    'pilot-area.json': '98ccbfdba9531ac2a60558fc53175b36716b24b55a5470ed7e3487b4bc30928c',
    'pilot-regarea-lease.json': 'ac526cf9133ba75da88950dc170723e86896da68fbf7d4db42741acc979be6c6',
    'pilot-regarea-modes.json': '66ee8adfa80ea1d608ee362f2fb559a1a1835fb9af5164202bd4170522bf18b8',
    'pilot-regarea-queries.jsonl': 'fba345795ab99f597e5e588df462ff17d0fb20f4346be256b3033beed071833c',
    'pilot-regarea-window.json': '6b348e4be31cffbdd6df8de702dcfbd6f7cef83ed6a24c2f6e0b6cebbdd2bd4e',
    'pilot-regarea.json': '500cd9ef6a45ac2cadeff456cf1503699203aa957d0d6f8607d9424c5b66d673',
    'probe-regarea-lease.json': '1e23853d2e09031d4ef6148896e974fce0691d3f6de4fc8fdfa475b337db1b25',
    'probe-regarea-queries.jsonl': 'ca1ad3c96ed3e50357ef6ad1367bba63fe2ef7151df55373b8ddd66f6bbf751b',
    'probe-regarea-window.json': 'd0128c16933c3984501b125bafd2b28e3d6df75c5ef2b2bea3ba179319a32816',
    'probe-regarea.json': '9829b0226e7a728c398ed0d88ff95d88a229ef30eadf54599f880e5acd0e63d2',
    'probe.cu.in': '16619cd0739d204f001f55899d600fb0fc2a0d27bcc785419c41c0aaed6d5017',
    'static.json': 'a270abb760bf9f1963ee38fc12471ef84ccd9d5ac19a340e72c8fa750c416624',
    'pilot-kvstride.json': 'c6b1af3f4fa04964dac0cf57f0201e6df2f0f0b80ba95d0db9e66d21309dce9f',
    'numeric-kvstride.json': 'c804ce2ea8217b997a59e948b7345fef972a6b5512bbb69496646af830d11c41',
    'pilot-kvstride-modes.json': 'c3d2f17b7016140cdcf227ec974d1a9b8b7f0d6f5e40eb192122fd1039ced4a2',
}
FIELDS = ('label', 'm', 'n', 'k', 'raw', 'redo', 'end_redo', 'end_misses')
CASES = [
    ('short', 5, 8192, 2048, 40, 4536, 2254, 0),
    ('tail', 257, 4096, 2048, 959, 119180, 59382, 0),
    ('tile', 512, 8192, 2048, 3795, 473059, 237011, 0),
    ('half_ulp', 128, 4096, 2048, 114688, 311296, 147456, 40960),
    ('narrow', 65, 1024, 2048, 64, 7604, 3798, 0),
    ('signed', 64, 1024, 2048, 65536, 65536, 65536, 0),
    ('grouped', 64, 1024, 2048, 65536, 65536, 0, 65536),
    ('shifted', 128, 1024, 2048, 131072, 131072, 0, 131072),
    ('repeated', 32, 1024, 2048, 32768, 32768, 2048, 30720),
    ('up_tail', 65, 8192, 256, 61, 15880, 29863, 0),
    ('up_signed', 33, 8192, 256, 270336, 270336, 270336, 0),
    ('out_tail', 129, 2048, 4096, 512, 47978, 14904, 0),
    ('out_grouped', 64, 2048, 4096, 131072, 131072, 0, 131072),
    ('inside_up', 33, 8192, 256, 98304, 270336, 270336, 0),
    ('inside_input', 64, 1024, 2048, 43008, 65536, 65536, 0),
    ('inside_out', 64, 2048, 4096, 86016, 131072, 131072, 0),
]


def project_resources(exe):
    """Read static instruction counts for each Project kernel in the linked binary."""
    output = subprocess.check_output(['cuobjdump', '-res-usage', exe], text=True)
    resources = {}
    for fn, stats in re.findall(r'Function (\S+):\n([^\n]+)', output):
        if '11prefix_area7ProjectI' not in fn:
            continue
        resources[fn] = {key: int(x) for key, x in
                         re.findall(r'\b(REG|STACK|LOCAL|SHARED):(\d+)', stats)}
    # cuobjdump also visits unrelated translation units with no matching symbols.
    sass = subprocess.run(['cuobjdump', '-sass', '-fun', ','.join(resources), exe],
                          capture_output=True, text=True, check=True).stdout
    result = {}
    for block in re.split(r'Function : ', sass)[1:]:
        fn = block.split()[0]
        match = re.search(r'7ProjectILi(\d+)E(?:Lb([01])E)?E', fn)
        if fn not in resources or not match:
            raise ValueError(fn)
        key = match[1] + ('-trace' if match[2] == '1' else '')
        if key in result:
            raise ValueError(key)
        stats = resources[fn]
        for op in ('HMMA', 'STL', 'LDL'):
            stats[op] = len(re.findall(r'\b' + op + r'[\s.]', block))
        result[key] = stats
    if len(result) != len(resources):
        raise ValueError('incomplete kernel disassembly')
    return result


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    parent = PARENT
    for name, (source, _) in SOURCES.items():
        require(git('rev-parse', source + '^').decode().strip() == parent, 'research parent')
        delta = set(git('diff', '--name-only', parent, source).decode().splitlines())
        require(delta == CHANGES[name].keys() | {'docs/STATUS.md', 'docs/log/2026-12-31.md'},
                'research scope')
        for path, digest in CHANGES[name].items():
            require(sha256(git('show', source + ':' + path)).hexdigest() == digest, path)
        parent = source


def check_programs(root):
    for name, files in PROGRAMS.items():
        folder = root / (name + '-program')
        for file, digest in files.items():
            require(sha256((folder / file).read_bytes()).hexdigest() == digest, file)
        require(project_resources(folder / 'q4t') == read('static')[name]['kernels'],
                'linked kernel resources')


def read(tag):
    return json.loads((HERE / f'{tag}.json').read_bytes())


def expect_command(tag, port):
    kind, name = tag.split('-')
    old = 'pilot-screen' if kind == 'pilot' else 'numeric-screen'
    args = [arg.replace(old, tag).replace('/round/', f'/{name}/')
            .replace('round-numeric.py', 'area-numeric.py').replace(ROUND['FLAG'], FLAG)
            .replace('/balance/.q4t-work/pilot-balance/', '/kvstride/.q4t-work/pilot-kvstride/')
            for arg in ROUND['command'](old, port)]
    if kind == 'probe':
        return [*args[:5], ROUND['ROOT'] + '/regarea-program/probe', '--port', port]
    return args


def lease(tag, previous, pids, rows=(), child=None):
    record = read(tag + '-lease')
    start, stop = read(tag + '-window')
    raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    lo, hi = start['monotonic'], stop['monotonic']
    finished, port = record['finished'], record['command'][-1]
    seconds = {'pilot': 520, 'numeric': 600, 'probe': 150}[tag.split('-')[0]]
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


def mode(name, data, log):
    source, workspace = SOURCES[name]
    require(log['source'] == source and log['workspace'] == data['workspace'] == workspace
            and data['binary'] == PROGRAMS[name]['q4t']
            and data['server_log_sha256'] == log['server_log_sha256']
            and log['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and log['study'] == MARKERS and '--no-mtp' in data['server']['argv']
            and data['server']['effective_q4t_environment'] == {FLAG: '1'}
            and sorted(log['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'source, mode or instrumentation')


def decide(before, after):
    misses = ROUND['decisions'](before, after)
    for tier in (1024, 4096):
        a, b = (ROUND['metrics'](rows, tier) for rows in (before, after))
        require(all(math.isfinite(x) and x > 0 for row in (a, b) for x in row.values()),
                'ordinary metrics')
        if b['decode'] < a['decode']:
            misses.append((tier, 'decode'))
    return misses


def http(name, data, base, port):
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
    require(BASE['ARENA']['peak'](base, data) == 0
            and data['reservation'][-1]['plan_sha256'] == base['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA peak or cleanup')
    for row, ref in zip(data['rows'], base['rows'], strict=True):
        require(all(row[k] == ref[k] for k in ('length', 'actual_input', 'actual_output',
                                               'finish', 'prompt_sha256', 'output_sha256')),
                'input, emitted text and termination')
    misses = decide(base['rows'], data['rows'])
    expected = [(1024, 'TTFT'), (4096, 'TTFT')]
    if name == 'area':
        expected.append((4096, 'first'))
    require(misses == expected + [(4096, 'total'), (4096, 'decode')], 'pilot outcome')
    print(name, 'NO_GO', misses)


def check_resources(kernels, fixed):
    depths = {'256', '2048', '4096'}
    extra = {k + '-trace' for k in depths} if fixed else set()
    require(kernels.keys() == depths | extra, 'Project specializations')
    for key, stats in kernels.items():
        short = key.startswith('256')
        require(all(type(x) is int and x >= 0 for x in stats.values())
                and stats['HMMA'] == (32 if short else 16)
                and stats['SHARED'] == (36100 if short else 42500)
                and stats['LOCAL'] == 0 and 0 < stats['REG'] <= 128, 'kernel shape')
        local = tuple(stats[k] for k in ('STACK', 'STL', 'LDL'))
        if not fixed:
            require(local == ((64, 4, 4) if short else (128, 16, 8)), 'original stack')
        elif key in extra and not short:
            require(local == (16, 6, 3), 'trace stack')
        else:
            require(local == (0, 0, 0), 'local accesses in production of provisional pairs')


def schedule(case):
    m, n, k = case['m'], case['n'], case['k']
    require((k == 256 and n == 8192) or (k == 4096 and n == 2048)
            or (k == 2048 and n in (1024, 4096, 8192)), 'projection width')
    side = 32 if k == 256 else 64
    tiles = case['tiles']
    require(0 < m <= 512 and len(tiles) == ((m + side - 1) // side) * (n // side), 'tile count')
    total = active = 0
    for i, (count, groups) in enumerate(tiles):
        rows = min(side, m - side * (i // (n // side)))
        require(type(count) is int and type(groups) is int and 0 <= count <= side * rows
                and (count + 3) // 4 <= groups <= min(count, side * rows // 4, (count + 3 * rows) // 4),
                'row queues')
        total += count
        active += count > 0
    require(total == case['redo'], 'correction count')
    return active if k != 256 else 0


def check_cases(cases):
    loads = 0
    for case, expected in zip(cases, CASES, strict=True):
        require({k: v for k, v in case.items() if k != 'tiles'}
                == dict(zip(FIELDS, expected, strict=True), missed=0)
                and all(type(case[k]) is int for k in (*FIELDS[1:], 'missed')), 'probe outcomes')
        again = schedule(case)
        if case['label'] in ('short', 'tail', 'tile', 'narrow'):
            loads += again
    require(loads == 1504, 'second passes')
    print('coordinates', sum(c['m'] * c['n'] for c in cases), 'redo', sum(c['redo'] for c in cases),
          '2048 random blocks requiring reload', loads)


def radius(area, norm):
    # The probe checks the binary32 radius for every observed MMA result.
    # This offline calculation illustrates the scale on constructed inputs.
    require(all(math.isfinite(v) and v >= 0 for v in (area, norm)), 'finite radius inputs')
    return 1.25 * 2**-20 * (area + .5 * norm)


def within_interval(k, sign):
    # Four ones, eight half-ULP increments and four negative ones sum to
    # zero in the ordered path. The first row ends at an exact BF16 tie.
    require(k in (256, 2048, 4096) and sign in (-1, 1), 'tie shape')
    cycle = [1.] * 4 + [2**-22] * 8 + [-1.] * 4
    values = cycle * (k // 16 - 1) + [.5, 2**-9] + [0.] * 14
    total = area = 0.
    for i, x in enumerate(values, 1):
        total = struct.unpack('f', struct.pack('f', total + sign * x))[0]
        if i % 16 == 0:
            area += abs(total)
    exact = math.fsum(values)
    norm = math.sqrt(k * math.fsum(x * x for x in values))
    gap = exact - abs(total)
    require(area == abs(total) == .5 + 2**-9 and round(abs(total) * 256) == 128
            and round(exact * 256) == 129
            and radius(area, 0) < gap < radius(area, norm), 'between-checkpoint cancellation')


def numeric(data, base):
    require(data['workspace'] == SOURCES['area'][1] and data['probe_marker'] == PROBE_MARKERS
            and data['study'] == MARKERS
            and data['driver'] == 'c43b631cb5cba254508ca1ff6acb0470b2f209211c1383593cce85d95435647d'
            and data['reference'] == '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f'
            and set(data['pid']) == {'reference', 'probe', 'capture'} and len(set(data['pid'].values())) == 3
            and all(type(x) is int and x > 0 for x in data['pid'].values()), 'numeric identity')
    comp = data['comparison']
    require(data['binary'] == PROGRAMS['area']['q4t_text_capture']
            and data['probe'] == PROGRAMS['area']['probe'] and base['binary'] == BASE['CAPTURE']
            and data['capture'] == ['ordered_projection=pass cases=24', base['capture'][2], base['capture'][-1]]
            and len(data['captures']) == 45 and data['captures'] == base['captures']
            and comp == base['comparison']
            and comp['first'] == comp['native_first'] == 11751
            and comp['second'] == comp['native_second'] == 13
            and all(0 <= comp[k] <= .15 for k in ('logits_l2', 'decode_l2'))
            and data['assessment'] == dict(changed=[], reference_returncode=0, probe_misses=0),
            'short capture or CPU comparison')
    check_cases(data['cases'])


def evidence_files(names):
    meta = {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    local = {n for n in PINS if '-kvstride' not in n}
    require(set(names) - meta == local, 'record set')


def verify():
    evidence_files(p.name for p in HERE.iterdir())
    for name, digest in PINS.items():
        path = (CONTROL if '-kvstride' in name else HERE) / name
        require(sha256(path.read_bytes()).hexdigest() == digest, name)
    base = json.loads((CONTROL / 'pilot-kvstride.json').read_bytes())
    log = json.loads((CONTROL / 'pilot-kvstride-modes.json').read_bytes())
    require(log['source'] == 'c28b7c890cb05165d68af79f376fa8be10b3450f'
            and base['binary'] == '4feab92d9e0a14b13e51b9d74e1708c77fe04cf53dd8c9df2540d4dd2713d960'
            and log['workspace'] == base['workspace']
            and log['server_log_sha256'] == base['server_log_sha256']
            and not base['server']['effective_q4t_environment'] and '--no-mtp' in base['server']['argv'],
            'ordinary control')
    ids = [row['response_id'] for row in base['rows']]
    end = 0
    original = read('numeric-area')
    for name in SOURCES:
        tag = 'pilot-' + name
        data, meta = read(tag), read(tag + '-modes')
        mode(name, data, meta)
        require(log['lines'] == meta['lines'], 'ordinary control capabilities')
        end, port = lease(tag, end, [meta['pid']], data['rows'])
        http(name, data, base, port)
        ids.extend(row['response_id'] for row in data['rows'])
        if name == 'area':
            pid = original['pid']
            end, _ = lease('numeric-area', end, [pid['probe'], pid['capture']])
            numeric(original, RUN.read(BASE['NUMERIC']))
            control = json.loads((CONTROL / 'numeric-kvstride.json').read_bytes())
            require(all(original[k] == control[k] for k in ('captures', 'comparison')),
                    'numerical control for the HTTP baseline')
        else:
            result = read('probe-regarea')
            child = result['child']
            end, _ = lease('probe-regarea', end, [child['child_pid']], child=child)
            require(result['program'] == PROGRAMS[name]['probe'] and result['study'] == PROBE_MARKERS
                    and result['workspace'] == SOURCES[name][1] and result['cases'] == original['cases'],
                    'register and original operator results')
        resources = read('static')[name]
        require(resources['binary'] == PROGRAMS[name]['q4t'], 'disassembly source')
        check_resources(resources['kernels'], name == 'regarea')
    require(len(set(ids)) == len(ids) == 18, 'repeated HTTP ID')
    PEAK['check_ties'](16)
    for k in (256, 2048, 4096):
        for sign in (-1, 1):
            within_interval(k, sign)
    print('16 operator cases per candidate. Only the first candidate has model captures.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path, help='optional retained binaries, requires cuobjdump')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
