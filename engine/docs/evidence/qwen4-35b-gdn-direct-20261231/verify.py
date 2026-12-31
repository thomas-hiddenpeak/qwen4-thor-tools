"""Reconstruct direct reads of stored 35B GDN rows without speculation."""

from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
SCAN = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-scan-20261231/verify.py'))
STORAGE = SCAN['STORAGE']
CHECK, TILES, B, Q = (SCAN[k] for k in ('CHECK', 'TILES', 'B', 'Q'))
require = CHECK.require
BASE = '077f138aae97883fa26ef2542726060b8e1ad119'
CANDIDATE = ('3a5dc583b53b806aa244132ea4ef823a54b2d167',
             'f1aaf534ab4869dba4e17cfc60550d35b4dc7fa1',
             '59ac7cdc9a9d3e119f6434f873c6a3599981884727fd3a274103687c622ec712')
FILES = {
    'src/model/gdn_storage.cuh': 'e5f4af7031c6cad1fdb277d0e0b62830346d5d682ee32c949023a73dfed3f10e',
    'src/model/gdn_storage_impl.cuh': '51b74803780155b3690d857b4800bfa69841d3c786b07688a7a07e9b9e988586',
    'src/model/linear_attention.cu': '21c141e370ea619c707732baf432d672c07281b02acfdd13c36d7b9ff5c71c6d',
    'src/model/ordered_projection.cu': '82d7f3e209e1726587e8f3167a3a68461605bf34de88042a3a4ed026caead85b',
}
PINS = {
    'pilot-gdndirect-lease.json': '340bb51f29af75a71afd296f46a9c20f8fa0e9ea0dd3371a740bdae9a958e18b',
    'pilot-gdndirect-modes.json': 'd05785b408597d2c99a42768bbcd2f9c4ace150e5031a758077f4cc6848a55ba',
    'pilot-gdndirect-queries.jsonl': 'c09d18dd5d56df1008c0ad805ccd4641a182813e9942742db3c3ed3608d552f1',
    'pilot-gdndirect-window.json': '233785ca6f6999c536665258cf13489ebe28cce27444c162cef8362367ca6616',
    'pilot-gdndirect.json': 'a624ebad5f680a165f1e24fde1f6a713e4f8906245259585dec421e1bcabae81',
    'tiles.json': '8c07e0891b630c7569c66015a007d070355a11f311bbccd25d38fed93b03b244',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['uncached first token'], ['uncached first token']]


def check_sources(engine):
    SCAN['check_sources'](engine)

    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(not git('diff', '--name-only', SCAN['BASE'], BASE, *domain), 'changed parent')
    paths = git('diff', '--name-only', SCAN['CANDIDATE'][0], CANDIDATE[0], *domain)
    require(paths.decode().splitlines() == sorted(FILES), 'unexpected source set')
    for name, expected in FILES.items():
        require(sha256(git('show', CANDIDATE[0] + ':' + name)).hexdigest() == expected, name)
    print('direct projection sources match')


def tile_mapping(side=128, depth=32):
    """Reconstruct both 64-row halves of the shared FP32 tile."""
    require((side, depth) == (128, 32), 'tile dimensions')
    offsets = set()
    for i in range(2):
        for tid in range(256):
            warp, lane = divmod(tid, 32)
            group = warp % 4
            row = i * 64 + (warp // 4) * 32 + lane
            quad = row // 4 ^ (group * 2)
            for j in range(8):
                k = group * 8 + j
                addr = 128 * k + 4 * quad + row % 4
                require(0 <= addr < side * depth and addr not in offsets, 'shared collision')
                offsets.add(addr)
                owner = 4 * (quad ^ (k // 8 * 2)) + addr % 4
                require((owner, addr // 128) == (row, k), 'wrong ordered value')
    require(len(offsets) == side * depth, 'incomplete FP32 tile')
    return len(offsets)


def coverage(n, k):
    """Check each group and also the wrapped descriptor read on the last pass."""
    require((n, k) in STORAGE['SHAPES'].values(), 'GDN shape')
    groups = n * k // 256
    packs = k // 8
    seen = set()
    for col in range(0, n, 128):
        for warp in range(8):
            first = (col // 32 + warp // 4) * packs + warp % 4
            for i in range(2):
                desc = first + i * 2 * packs
                for base in range(0, packs, 4):
                    g = first + i * 2 * packs + base
                    require(g == desc and 0 <= g < groups and g not in seen, 'group index')
                    seen.add(g)
                    desc = first + i * 2 * packs + (base + 4) % packs
                    require(desc // packs == g // packs, 'descriptor lookahead')
    require(len(seen) == groups, 'missing groups')
    return groups


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def instructions(chunk):
    # CUDA 13.3 pads each of these kernels with a self-branch and optional
    # NOPs. Keep every body instruction regardless of whitespace before ';'.
    rows = [(int(m[1], 16), m[2].strip()) for m in re.finditer(
        r'/\*([0-9a-f]{4,6})\*/[ \t]+([^;\n]+);', chunk)]
    while rows and rows[-1][1] == 'NOP':
        rows.pop()
    require(len(rows) >= 2 and rows[-1][1] == f'BRA {rows[-1][0]:#x}'
            and rows[-2][1] == 'EXIT', 'unexpected kernel tail')
    return [op for _, op in rows[:-1]]


def inspect(binary):
    def dump(*args):
        return subprocess.run(['cuobjdump', *args, binary], capture_output=True,
                              text=True, check=True).stdout
    symbols = re.findall(
        r' Function (\w+ordered_projection_cu_\w+ProjectTileILb([01])\w+):\n'
        r'  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',
        dump('--dump-resource-usage'))
    require(len(symbols) == 4, 'expected four tiled kernels')
    sass = dump('--dump-sass', '--function', ','.join(row[0] for row in symbols))
    result = {}
    for name, vector, regs, stack, shared, local in symbols:
        direct = re.search(r'DirectReaderILi(256|512)E', name)
        require(not direct or vector == '1', 'invalid direct shape')
        key = 'direct' + direct[1] if direct else 'dense' + vector
        marker = 'Function : ' + name + '\n'
        require(key not in result and sass.count(marker) == 1, 'projection symbol')
        chunk = sass.split(marker)[1].split('Function : ')[0]
        inst = instructions(chunk)
        counts = {}
        for instruction in inst:
            op = re.sub(r'^@!?P\w*\s+', '', instruction).split(' ')[0]
            counts[op] = counts.get(op, 0) + 1
        result[key] = dict(registers=int(regs), stack=int(stack), shared=int(shared),
                           local=int(local), instructions=len(inst), opcodes=counts,
                           sha256=sha256('\n'.join(inst).encode()).hexdigest())
    return dict(program=sha256(binary.read_bytes()).hexdigest(), kernels=result)


def check_tiles(folder):
    summary = read('tiles')
    require(summary['program'] == CANDIDATE[2], 'tile program')
    kernels = summary['kernels']
    require(set(kernels) == {'dense0', 'dense1', 'direct256', 'direct512'}, 'missing kernel')
    for key, expected in [('dense1', 960), ('direct256', 1103), ('direct512', 1102)]:
        kernel = kernels[key]
        ops = kernel['opcodes']
        require(sum(ops.values()) == kernel['instructions'] == expected
                and kernel['registers'] == 127 and kernel['shared'] == 50176
                and kernel['local'] == kernel['stack'] == 0 and ops['FFMA'] == 512
                and ops['BRA'] == (7 if key == 'dense1' else 21)
                and ops['LOP3.LUT'] == (9 if key == 'dense1' else 34), 'kernel counts')
    if folder is not None:
        path = folder / 'gdndirect-program/q4t'
        require(sha256(path.read_bytes()).hexdigest() == CANDIDATE[2], 'candidate program')
        require(inspect(path) == summary, 'program disassembly')
    counts = [coverage(n, k) for n, k in STORAGE['SHAPES'].values()]
    require(sum(counts) * 30 == 3932160 and tile_mapping() == 4096, 'layout')
    print('GDN group coverage and direct tile instruction records match')


def verify():
    stage, tag = 'gdndirect', 'pilot-gdndirect'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], gdndirect=CANDIDATE)
    CHECK.scope(HERE, [tag], ['tiles.json'])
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
    print('ordinary GDN direct pilot', misses, 'logical bytes saved', saved)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    check_tiles(args.programs)
