"""Check ordered HC down and GDN restore blocks without speculation."""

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
BASE = '04e83b94e2f6c48bb0a5b2ce579376a587ffb04f'
CANDIDATE = ('d1b14778380cd9a07b264db07ce69043b61f80c9',
             '5b8cc797ff80563ff375d575b1ee1f0e0e4873cb',
             'a29beec4ef46ddcacca3f9231bf4abe2f8fb29cd8edbe60f8b51317f749f8ee9')
FILES = {
    'include/q4t/model/hyperconnection.h': '0dbb0e94bd67be1358d78af2fe09bd62a89e5f1a3b221d235b127def3b05e54b',
    'src/model/decoder_layer.cu': '6a1d5801a924c5fb37b15d1d70d3fe1711d89211d45790abf4d342534a4365f0',
    'src/model/gdn_storage.cuh': 'c5935712042e7007c49dc43565cb238bd6255efbc9bb2469a0b06e94c6f1b75e',
    'src/model/gdn_storage_impl.cuh': '232d32dd26807dd4984901cde1489c21111cfcf98bd24195a6f25014fbff0f39',
    'src/model/hyperconnection.cu': 'b2fc30579f4b3638a7a18b4da0bffb4b665c3cf50f888ab769500ce5eca9b2f4',
    'src/model/ordered_projection.cu': 'cf893a8f260842fc15c752d2c43c4dce3a64d94c108df5b1cdcc080fc6b5f993',
}
PINS = {
    'grid.json': '1d614bdd2123b14833b007c4cbbf2b7a929c9d2f1a7b20ae24c13996ae3b4852',
    'pilot-gdnmix-lease.json': 'e433cfb1cebd0a9a11f8635d7bca8290d4d5e87d54f47448d6b74f288bacf55b',
    'pilot-gdnmix-modes.json': '0ef820d38b57c9dc6520ec86675a1f6624cfd92aa2908ab820ee3d0c0211d3e7',
    'pilot-gdnmix-queries.jsonl': 'a1089f792c41fa41b682ae1352937219457108370c24dafd58ca0a44fd83ef1a',
    'pilot-gdnmix-window.json': 'ec0cc43490e521f0492c6e597d700319dc8041bdf58132ea0f260f8a56c722e8',
    'pilot-gdnmix.json': '3d5172ae8ed63cfe65589e3902647b369fa67816f56c0381e3fc7072a66e7603',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['uncached first token'], []]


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
    print('HC and restore sources match')


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


MIB = 1 << 20
RESTORE = (8192, 4096, 4096)


def placement(rows, gemm=32 * MIB, tail=None):
    """Reconstruct only the linear-layer regions that can alias a restore."""
    require(isinstance(rows, int) and 128 <= rows <= 8192, 'inactive row count')
    routes = 8 * rows
    sf = ((routes + 127) // 128) * 32 * 512
    moe = routes * (1024 + 2048 + 4096) + sf
    moe += rows * (512 + 64 + 8192 + 2048 + 1024 + 4096)
    hc = rows * (16384 + 512 + 16384)
    linear = (rows * (2 * 8192 + 2 * 4096 + 64) * 2 + 255) & ~255
    require(linear <= moe and hc <= moe, 'insufficient activation region')
    # The HC and linear activation intervals are used successively, never
    # together. HC GEMM starts immediately after the MoE GEMM allocation.
    start = gemm + ((max(moe, hc) + 255) & ~255)
    z = start if tail is None else tail
    end = z + 2 * 4096 * 2048 * 2
    require(8192 * 2048 * 2 <= gemm and
            gemm + max(linear, hc) <= z and start <= z and
            end <= start + gemm and z % 256 == 0, 'restore alias')
    tiles = (rows + 127) // 128
    require((tiles - 1) * 128 < rows <= tiles * 128, 'HC tail')
    return 2 * tiles, z, end


def grid(blocks=RESTORE):
    """Each CTA transposes eight packs of 32 rows into a disjoint 4 KiB."""
    require(len(blocks) == 3 and all(n > 0 for n in blocks), 'restore counts')
    require({(t % 8, t // 8) for t in range(256)}
            == {(t // 32, t % 32) for t in range(256)}, 'warp transpose')
    seen = [set() for _ in blocks]
    shapes = [(8192, 256), (4096, 256), (2048, 512)]
    for i in range(sum(blocks)):
        k = 0 if i < blocks[0] else 1 if i < sum(blocks[:2]) else 2
        b = i - sum(blocks[:k])
        n, packs = shapes[k]
        row, pack = divmod(b * 8, packs)
        require(row * 32 + 31 < n and pack + 7 < packs, 'matrix bounds')
        seen[k].add((row * 32, pack))
    for got, (n, packs) in zip(seen, shapes, strict=True):
        require(got == {(r, p) for r in range(0, n, 32)
                        for p in range(0, packs, 8)}, 'incomplete restore')
    return sum(len(x) for x in seen)


def resources(binary):
    text = subprocess.run(['cuobjdump', '--dump-resource-usage', binary],
                          capture_output=True, text=True, check=True).stdout
    kernels = {}
    for name, regs, stack, shared, local in re.findall(
            r' Function (\w+):\n  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', text):
        key = ('mixed' if 'DownRestoreGrid' in name else
               'dense' if 'ordered_projection_cu_' in name and 'ProjectTileILb1' in name
               else 'restore' if 'gdn_storage' in name and '7RestoreE' in name else None)
        if key:
            require(key not in kernels, 'duplicate kernel')
            kernels[key] = dict(registers=int(regs), stack=int(stack),
                                shared=int(shared), local=int(local))
    require(set(kernels) == {'mixed', 'dense', 'restore'}, 'kernel names')
    return dict(program=sha256(binary.read_bytes()).hexdigest(), kernels=kernels)


def check_grid(programs):
    require(grid() == 16384, 'wrong matrix coverage')
    for rows in range(128, 8193):
        hc, _, _ = placement(rows)
        require(2 <= hc <= 128, 'down grid')
    report = read('grid')
    require(report['program'] == CANDIDATE[2], 'unexpected program')
    if programs:
        path = programs / 'gdnmix-program/q4t'
        require(resources(path) == report, 'unexpected compiled kernels')
    print('checked three matrices, 16384 restore blocks, 8065 workspace sizes')


def verify():
    stage, tag = 'gdnmix', 'pilot-gdnmix'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], gdnmix=CANDIDATE)
    CHECK.scope(HERE, [tag], ['grid.json'])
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
    print('ordinary GDN restore pilot', misses, 'logical bytes saved', saved)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    check_grid(args.programs)
