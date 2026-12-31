"""Audit ordered 35B HC down and injection projections in ordinary mode."""

from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
GDN = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-xor-20261231/verify.py'))
STORAGE, CHECK, TILES, B, Q = (GDN[k] for k in ('STORAGE', 'CHECK', 'TILES', 'B', 'Q'))
require = CHECK.require
BASE = '72f8426292aae090cc8d6d68b033708d4088abc9'
CANDIDATE = ('4f5712cef162420fa34ab10768ec4031f3d95bd7',
             'ebd7efbc04bfb56d6deac37cc0fd1127e7114526',
             '77bc3d7e4cb3ee24bb0773e73f37bbaefb3e4146bb3e68e23cf408df6be8268e')
FILES = {
    'include/q4t/model/ordered_projection.h': '8467bebcf5b1dca797952cec28fec7b19c3d65f6fbacad249d44358ddeb2dd18',
    'src/model/hyperconnection.cu': '7c15024e8452d351312f3071dbe2ef62b3b5838150e5b948d08abc35a50609d2',
    'src/model/ordered_projection.cu': '87ae9ad80acb36f9935dc040f7b82c8cde90620d705882907a26b8c3cb21b794',
}
PINS = {
    'pilot-hcsplit-lease.json': 'f9d0e184b9972a757ed5e0352588cb4c2764652bdd641dc9fde7834a74fe547e',
    'pilot-hcsplit-modes.json': 'aa56985fbb8ea787696d3d8e05155e2a7e8dc3d4e29120193de8e0cd577e9db1',
    'pilot-hcsplit-queries.jsonl': 'e2a7d6e68bcc951fa0b959ec95e7129d526c57fb7af69016e705af2020f04bce',
    'pilot-hcsplit-result.json': '7fda6465709b7d7304017c72b289862f8c49423ebef5067ce27a2ca8f29913f1',
    'pilot-hcsplit-window.json': 'b72143e67383739022fd7e2226fd1e3ec18b0a918fbe51dc2580c547c091cf63',
    'pilot-hcsplit.json': '443c10ad8b374b64e38bc14831eed3510d48b055971b321abc90d60a29a564a6',
    'profile-hcsplit-queries.jsonl': '20838016243dd92a2f563228f7aeb7eec0ef7e6644c1fde4da2120601d03c1bf',
    'profile-hcsplit-timing.txt': 'f6d52c5331be439909b3468b1c04fa4ab81ef902b10c95fa55848b7a1223f386',
    'profile-hcsplit-window.json': '4acf7dfa2d4c66cf030d728cefedaf687a5255bd26888a20296332bcf149de34',
    'profile-hcsplit.json': 'fdb3dffe6c97b6cac2eff3d9c1da99489d6aa2ba84bf6a9ebffb0e81a59571b2',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['uncached first token'], []]
HC = runpy.run_path(str(HERE.parent / 'qwen4-35b-hc-stage-20261231/verify.py'))
PROFILE = 'profile-hcsplit'


def check_sources(engine):
    GDN['check_sources'](engine)

    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', CANDIDATE[0] + '^').decode().strip() == BASE,
            'unexpected source parent')
    changed = git('diff', '--name-only', GDN['CANDIDATE'][0], CANDIDATE[0], *domain)
    require(changed.decode().splitlines() == sorted(FILES), 'changed domain')
    for file, digest in FILES.items():
        require(sha256(git('show', CANDIDATE[0] + ':' + file)).hexdigest() == digest, file)
    print('HC projection, caller and research ancestor verified')


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def grid(rows):
    """Each block produces half of both projections, with 104 rows."""
    require(type(rows) is int and 128 <= rows <= 8192, 'prefill range')
    return (rows + 103) // 104, 2


def cells(rows, offset=13, first=224, split=2):
    """Visit output coordinates as (token, logical column, input row).

    Place four injection columns immediately after the 256 regular ones
    for enumeration. The real kernel stores them in the gate buffer.
    """
    require(1 <= rows <= 104, 'tail rows')
    for block in (0, 1):
        for tid in range(256):
            ty, tx = divmod(tid, 16)
            if ty < 13:
                for i in range(8):
                    row = 4 * ty + i % 4 + (i // 4) * 52
                    if row < rows:
                        src = 4 * (ty + (i // 4) * offset) + i % 4
                        for j in range(8):
                            c = 128 * block + 4 * tx + j % 4 + (j // 4) * 64
                            yield row, c, src
            elif 0 <= tid - first < 26:
                for i in range(4):
                    row = 4 * (tid - first) + i
                    if row < rows:
                        for j in range(2):
                            yield row, 256 + split * block + j, row


def check_cells(rows, **kwargs):
    seen = bytearray(260 * rows)
    for r, c, src in cells(rows, **kwargs):
        require(0 <= r < rows and src == r and 0 <= c < 260, 'HC coordinate')
        require(not seen[260 * r + c], 'duplicate HC output')
        seen[260 * r + c] = 1
    require(all(seen), 'missing HC output')


def staging(count, gate=104, stride=2):
    """Recover the physical shared locations of a single K slice."""
    require(1 <= count <= 104, 'stage row count')
    for block in (0, 1):
        for operand in ('x', 'w'):
            memory = {}
            for tid in range(256):
                group = tid % 4
                for i in (0, 1):
                    row = tid // 4 + 64 * i
                    if operand == 'w':
                        source = ('down', 128 * block + row)
                    elif i and gate <= row < gate + 2:
                        source = ('inject', stride * block + row - gate)
                    else:
                        source = ('input', row if row < count else 0)
                    for value in range(8):
                        channel = 8 * group + value
                        address = (channel, (row // 4) ^ (2 * group), row % 4)
                        require(address not in memory, 'shared collision')
                        memory[address] = (source, channel)
            require(len(memory) == 4096, 'shared coverage')
            for channel in range(32):
                limit = 128 if operand == 'w' else 106
                for row in range(limit):
                    address = (channel, (row // 4) ^ ((channel // 8) * 2), row % 4)
                    if operand == 'w':
                        expected = ('down', block * 128 + row)
                    elif row >= 104:
                        expected = ('inject', block * 2 + row - 104)
                    else:
                        expected = ('input', row if row < count else 0)
                    require(memory[address] == (expected, channel), 'shared operand')


def check_layout():
    for count in range(1, 105):
        check_cells(count)
    for count in (1, 51, 52, 53, 103, 104):
        staging(count)
    sizes = set()
    for n in range(128, 8193):
        blocks, halves = grid(n)
        tail = n - 104 * (blocks - 1)
        require(1 <= tail <= 104 and halves == 2, 'block range')
        sizes.add(tail)
    require(sizes == set(range(1, 105)), 'all tail sizes covered')
    print('HC output maps, gate slots and 8065 prefill lengths verified')


def resources(programs):
    path = programs / 'hcsplit-program/q4t'
    require(sha256(path.read_bytes()).hexdigest() == CANDIDATE[2], 'binary identity')
    listing = subprocess.check_output(['cuobjdump', '--dump-resource-usage', path], text=True)
    for symbol, expected in (
            ('ProjectHcPrefill', (128, 32, 50176, 0)),
            ('ProjectHcInject', (37, 0, 4480, 0)),
            ('ProjectTileILb1', (127, 0, 50176, 0))):
        pattern = (r' Function \w+' + symbol + r'\w+:\n'
                   r'  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)')
        require(re.findall(pattern, listing) == [tuple(map(str, expected))],
                'compiled footprint ' + symbol)
    print('HC down, injection and paired kernel resources verified')


def totals(row):
    hc = row['prefill_ms']['hc-mix-subtiming']
    sub = row['prefill_ms']['sub-timing']
    return dict(hc=round(sum(r['down_gemm'] + r['inject'] for r in hc), 3),
                gdn=round(sum(r['lin_inproj'] + r['lin_outproj'] for r in sub), 3))


def check_profile(previous):
    HC['strict_profile']()
    baseline = HC['read'](HC['PROFILE'])
    require(all(sha256((HC['HERE'] / name).read_bytes()).hexdigest() == digest
                for name, digest in HC['PINS'].items()
                if name.startswith(HC['PROFILE'])), 'profile control')

    profile = read(PROFILE)
    server = profile['server']
    raw = (Q['CONTROL'] / 'natural.json').read_bytes()
    ref = (HERE.parent / 'qwen4-35b-staging-20261230/plain.json').read_bytes()
    require(sha256(raw).hexdigest() == '5d3f048b60405a8341efade4bc1b4f079461a1cf00db2b537c3baadb6410e4de'
            and sha256(ref).hexdigest() == 'ae5ffe624040d6d5aa60242552742f5661828d22e9ba219827a1234b90a86620',
            'strict and vLLM inputs')
    ctrl, plain = json.loads(raw), json.loads(ref)
    require((profile['source'], profile['workspace'], server['binary']) == CANDIDATE
            and all(server[k] == ctrl['server'][k] for k in ('options', 'tool'))
            and '--no-mtp' in server['options'] and server['exit'] == 0
            and server['reservation'][-1]['freed'] == 1289 and not server['quota']['poisoned']
            and all(server['quota'][k] == 0 for k in ('charged_bytes', 'live_bytes', 'pending_bytes',
                                                       'unknown_bytes', 'contract_failures'))
            and [(e['event'], e['prefix'], e['error']) for e in server['cache']] ==
            [('restore', '0', 'none'), ('save', '16383', 'none')], 'profile configuration')
    modes = read('pilot-hcsplit-modes')
    require(profile['modes'] == [modes['lines'][0], modes['gdn_storage'][0],
                                 modes['storage'][0].replace('split=0', 'split=1'),
                                 modes['lines'][1]], 'effective profile mode')
    require(server['quota']['peak_bytes'] == baseline['server']['quota']['peak_bytes']
            and server['reservation'][-1]['count'] == 1289, 'profile allocation')
    rec, window = profile['lease'], read(PROFILE + '-window')
    sample_bytes = (HERE / (PROFILE + '-queries.jsonl')).read_bytes()
    samples = [json.loads(line) for line in sample_bytes.splitlines()]
    require(profile['driver'] == 'b9382ff423f01497456adfa6162207758fa4d02673262ce14494fdbf5e4b531e'
            and window[0]['monotonic'] > previous, 'driver or order')
    require(rec['status'] == 'COMPLETED' and rec['compute_backend'] == 'nvml'
            and rec['retained_samples_sha256'] == sha256(sample_bytes).hexdigest()
            and rec['retained_samples'] == len(samples) and rec['poll_interval_seconds'] == 1.
            and rec['external_lease'] is False and rec['performance_acceptance'] is False
            and rec['child_returncode'] == 0 and rec['lock_path'] == 'gpu-exclusive.lock',
            'profile lease')
    CHECK.GDN['monitor_session'](rec, samples)
    CHECK.GDN['ordered_pids'](samples, window[0]['monotonic'], window[1]['monotonic'], [profile['server_pid']])
    B['JOINT']['check_window'](window, rec, 240, [])
    port = rec['command'][-1]
    require(port.isdecimal() and 0 < int(port) < 65536, 'profile port')
    root = TILES['ROOT']
    home = f'{root}/hcsplit/.q4t-work/{PROFILE}/isolated-home'
    command = ['env', 'HOME=' + home, 'XDG_CACHE_HOME=' + home + '/.cache',
               'XDG_STATE_HOME=' + home + '/.local/state', 'Q4T_EXEC_DIAGNOSTIC=1',
               'Q4T_LAYER_TIMING=1', 'Q4T_LAYER_SUBTIMING=1', 'Q4T_QSA_SUBTIMING=1',
               '$ENGINE/tools/evalscope/.venv/bin/python', '-IB', f'{root}/{PROFILE}.py', '--port', port]
    require(profile['lease']['command'] == command, 'profile flags')
    rows = profile['rows']
    lines = (HERE / (PROFILE + '-timing.txt')).read_text().splitlines()
    require(len(lines) == 2063, 'profile records')
    HC['timings'](lines, rows)
    for chunks, row, req in zip(([1024], [4096] * 3 + [4095, 1]), rows,
                                server['requests'], strict=True):
        def sample(d):
            match, = [r for r in d['rows'] if r['length'] == sum(chunks) and r['index'] == 2]
            return match

        a, b = sample(ctrl), sample(plain)
        stream = row['q4t']
        require(row['chunks'] == chunks and all(a[k] == b[k] == row[k] for k in
                ('length', 'kind', 'index', 'source_sha256', 'input_sha256'))
                and stream['input_sha256'] == row['input_sha256']
                and stream['output_sha256'] == a['q4t']['output_sha256']
                and stream['prompt_tokens'] == row['length'] and stream['finish'] == 'length'
                and stream['completion_tokens'] == stream['chunks'] == 256
                and req['id'] == stream['request_id'] and req['outcome'] == 'success'
                and req['released'] == '1', 'strict input, stream or release')
        HC['projections'](row)
    for a, b in zip(baseline['rows'], rows, strict=True):
        require(a['length'] == b['length'] and a['chunks'] == b['chunks'], 'pair')
        for key, factor in [('lin_inproj', 1), ('lin_outproj', -1)]:
            before = a['decode_mean_ms']['sub-timing'][key]
            after = b['decode_mean_ms']['sub-timing'][key]
            require((before - after) * factor > 0, 'direction of decode projection cost')
        print(a['length'], 'profile ms (down + injection, GDN)', totals(a), totals(b))


def verify():
    check_layout()
    stage, tag = 'hcsplit', 'pilot-hcsplit'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], hcsplit=CANDIDATE)
    CHECK.scope(HERE, [tag], [PROFILE + suffix for suffix in (
        '.json', '-window.json', '-queries.jsonl', '-timing.txt')])
    for name, digest in PINS.items():
        folder = control if name.startswith('pilot-burst') else HERE
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    parent = json.loads((control / 'pilot-burst.json').read_bytes())
    meta = json.loads((control / 'pilot-burst-modes.json').read_bytes())
    data, modes = read(tag), read(tag + '-modes')
    require('gdn_storage' not in meta, 'control storage')
    layout = STORAGE['read']('layout')
    require(sha256((STORAGE['HERE'] / 'layout.json').read_bytes()).hexdigest()
            == STORAGE['PINS']['layout.json'], 'prior layout')
    saved = STORAGE['layout'](layout, modes['gdn_storage'])
    seen = set()
    for key, report, log in [('burst', parent, meta), (stage, data, modes)]:
        CHECK.ordinary(key, report, log)
        require(not log['layer_save'], 'unexpected layer writes')
        Q['cache_window'](report['rows'])
        TILES['check_streams'](report['rows'])
        CHECK.RUN.OLD['cleanup'](report)
        Q['PRIOR']['STORE']['record_ids'](report['rows'], seen, 6)
    TILES['check_plan'](data, parent, False)
    require(B['ARENA']['peak'](parent, data) <= 0 and
            data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rows = data['rows']
    rec, port = CHECK.exclusive(tag, 520, [(modes['server_pid'], rows)], 0)
    expected = TILES['pilot_command'](tag)
    expected[-2] = TILES['ROOT'] + '/burst/.q4t-work/pilot-burst/http/results.json'
    argv = parent['server']['argv'].copy()
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(parent['server'], argv=argv), 'ordinary command')
    result = STORAGE['decide'](parent['rows'], rows, [1024, 4096])
    misses = [v['misses'] for v in result.values()]
    require(result == read(tag + '-result') and misses == EXPECTED, 'HTTP decision')
    check_profile(read(tag + '-window')[-1]['monotonic'])
    print('ordinary HC prefill pilot', misses, 'logical bytes saved', saved)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        resources(args.programs)
