"""Reconstruct the ordinary 35B GDN storage trial."""

from hashlib import sha256
import json
import re
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
ROUTE = runpy.run_path(str(HERE.parent / 'qwen4-35b-route-pack-20261231/verify.py'))
Q, decide, verdict = ROUTE['Q'], ROUTE['decide'], ROUTE['verdict']
CHECK, TILES, B = Q['CHECK'], Q['TILES'], Q['B']
require = CHECK.require
BASE = '0443ee50ca12933fa5301a87994aedb638d9db23'
CANDIDATE = ('43629986280aa292c0fbd36a04c826ee57f66dd6',
             '8c529ef19ef781f9ee7829b105207cd1402b0889',
             '832bb6b22706a85f7a2e89d0e08cbaf284180dbd0b7c77ad3b0051f691e8c395')
FILES = {
    'include/q4t/model/linear_attention.h': (
        'e61b8348ccbe96325d321c86194e3ca7a987e4496ccbce59b9658c4ffd678fdd',
        '79dd0242d41eb441d760748c9eff1f28268d0b004a1b23f5302f539c6bbceb42'),
    'src/model/gdn_storage.cuh': (
        None,
        'eac56f992980e49c027c4366ae02681caec3ecd2892a5d129de171ddd98c0967'),
    'src/model/gdn_storage_impl.cuh': (
        None,
        '81c95e193d6d6282f2e94925022ea544817959146dd89642341aaecef6f5256c'),
    'src/model/linear_attention.cu': (
        '86f6fded29ba10633591912f403c930331c589eaff4fd18bce45e7ce40755088',
        'e58afcf49d55ac2366b827fb8382dc5c4274dae5bcae81a6b7087e96163db3fe'),
    'src/model/model.cu': (
        'cd52f4059248fad8b30a1d312babd87659f374cb1076564d4e9b00feb66de4aa',
        'b9851524e42644cf6817cba162232f268b500a0f6e3b98c63bf0297dadb48058'),
    'src/model/ordered_projection.cu': (
        '13d80fed65a5e9247ca62d1711feed3337a04e751b4692aab88509988d16396c',
        '152b03864b54de0872e769126c260fc0cf919323521c5463308a85a515dc9efb'),
    'src/model/vocab_bits.cuh': (
        'c7eba37ef040c1e5c3cf2e907befaca8755ff2748cfa379633fa8fde8eb3cbe3',
        '55c3782ed66ef9e48afa53547e43ef1819e635f50b7b42df9aaa1fd8295d85a7'),
}
PINS = {
    'layout.json': '008128009177ee4f55822d8a465acfd89695ddcd30f38d8d755e2067902827f0',
    'pilot-gdnstore-lease.json': '6840e04c194984fb294718c21433083ad81e35fc9cf6b3a07ac273654ee6b043',
    'pilot-gdnstore-modes.json': '59b701f0c82f6592f181c6d4097ab641a52809e9372f9a4db938a5bb6f02ead7',
    'pilot-gdnstore-queries.jsonl': '87acdd7d1d6edc1919539c01ab1d37b22dc3dc482733bb17051bb6b728e75c08',
    'pilot-gdnstore-window.json': '5caa33ee7cc20a479febe1fca3d81fc5c994d3c04bcb55af0755c856d2618159',
    'pilot-gdnstore.json': 'bcd33735d7d05b48bdd988a191598912e1c9d849cfa7faae3f76d56a533f8f70',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['uncached first token'], ['uncached first token']]


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])
    domain = ['src', 'include', 'tools/verify', 'CMakeLists.txt', 'cmake']
    paths = git('diff', '--name-only', BASE, CANDIDATE[0], '--', *domain)
    require(paths.decode().splitlines() == sorted(FILES), 'unexpected runtime changes')
    for name, hashes in FILES.items():
        for ref, expected in zip((BASE, CANDIDATE[0]), hashes, strict=True):
            if expected is None:
                require(not git('ls-tree', ref, '--', name), name)
            else:
                require(sha256(git('show', ref + ':' + name)).hexdigest() == expected, name)
    print('GDN storage sources match')


INDEX = 'd9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c'
SHAPES = {'in_proj_qkv': (8192, 2048), 'in_proj_z': (4096, 2048),
          'out_proj': (2048, 4096)}


def layout(stats, markers):
    require(stats['index'] == INDEX and set(stats['logical']) == set(SHAPES),
            'unexpected index or projections')
    dense = stored = 0
    for name, (rows, cols) in SHAPES.items():
        entry = stats['logical'][name]
        groups = 30 * rows * cols // 256
        fits = entry['eligible256']
        require(set(entry) == {'tensors', 'groups256', 'eligible256', 'bytes'}
                and all(type(x) is int for x in entry.values())
                and entry['tensors'] == 30 and entry['groups256'] == groups
                and entry['bytes'] == groups * 512 and 0 <= fits <= groups,
                'invalid group counts')
        # Every group has one 32-bit descriptor and a 384-byte body.
        size = groups * (4 + 384) + (groups - fits) * 128
        require(size < entry['bytes'], 'dense fallback required')
        stored += size
        dense += entry['bytes']
    require(markers == [f'[35b] stored_gdn layers=30 bytes={stored} dense={dense}'],
            'GDN startup accounting')
    return dense - stored


def survey(root):
    """Optionally recount actual 32-row by 8-channel groups, read-only."""
    import numpy as np

    raw = (root / 'model.safetensors.index.json').read_bytes()
    require(sha256(raw).hexdigest() == INDEX, 'different model index')
    records = {k: dict(tensors=0, groups256=0, eligible256=0, bytes=0) for k in SHAPES}
    layers = {k: set() for k in SHAPES}
    headers = {}
    for key, shard in json.loads(raw)['weight_map'].items():
        match = re.fullmatch(r'model\.language_model\.layers\.(\d+)\.linear_attn\.'
                             r'(in_proj_qkv|in_proj_z|out_proj)\.weight', key)
        if not match:
            continue
        layer, name = match.groups()
        require(layer not in layers[name] and Path(shard).name == shard, 'index entry')
        layers[name].add(layer)
        rows, cols = SHAPES[name]
        with (root / shard).open('rb') as f:
            if shard not in headers:
                n = int.from_bytes(f.read(8), 'little')
                require(0 < n <= 64 << 20, 'shard header')
                headers[shard] = 8 + n, json.loads(f.read(n))
            offset, table = headers[shard]
            tensor = table[key]
            start, end = tensor['data_offsets']
            require(tensor['dtype'] == 'BF16' and tensor['shape'] == [rows, cols]
                    and start >= 0 and end - start == rows * cols * 2, 'BF16 tensor')
            f.seek(offset + start)
            count = records[name]
            count['tensors'] += 1
            count['bytes'] += end - start
            for _ in range(rows // 512):
                buf = np.frombuffer(f.read(512 * cols * 2), dtype='<u2')
                require(buf.size == 512 * cols, 'truncated tensor')
                exp = (buf >> 7).astype(np.uint8).reshape(16, 32, cols // 8, 8)
                require(exp.max() < 255, 'nonfinite BF16')
                span = exp.max(axis=(1, 3)) - exp.min(axis=(1, 3))
                count['groups256'] += span.size
                count['eligible256'] += int(np.count_nonzero(span <= 15))
    require(all(ids == layers['out_proj'] and len(ids) == 30 for ids in layers.values()),
            'unexpected GDN layers')
    return dict(index=INDEX, logical=records)


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def verify():
    stage, tag = 'gdnstore', 'pilot-gdnstore'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], gdnstore=CANDIDATE)
    CHECK.scope(HERE, [tag], ['layout.json'])
    for name, digest in PINS.items():
        folder = control if name.startswith('pilot-burst') else HERE
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    parent = json.loads((control / 'pilot-burst.json').read_bytes())
    meta = json.loads((control / 'pilot-burst-modes.json').read_bytes())
    data, modes = read(tag), read(tag + '-modes')
    require('gdn_storage' not in meta, 'control storage')
    saved = layout(read('layout'), modes['gdn_storage'])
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
    result = decide(parent['rows'], rows, [1024, 4096])
    misses = [v['misses'] for v in result.values()]
    require(result == read(tag + '-result') and misses == EXPECTED, 'HTTP decision')
    print('ordinary GDN pilot', misses, 'logical bytes saved', saved)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--model-dir', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.model_dir:
        require(survey(args.model_dir) == read('layout'), 'local group counts')
        print('local GDN layout matches')
