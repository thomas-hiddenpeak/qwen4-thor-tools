"""Audit ordered 35B eight-row GDN input stripes in ordinary mode."""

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
BASE = '6566fc11ab88197389066b0ce19f91a12ca7ee85'
CANDIDATE = ('1c4b187f23e186eef7c13b4bbcbed332ea2b8e2c',
             'b3b76b5d8395802e4c5941835e294ba0408bf14b',
             'b8bab2441770af624f98c626ddd1801e7baa97b25b7e331d2c1e1937ecd9fa8d')
FILES = {
    'include/q4t/model/linear_attention.h': '0bb659353844effc320e8ab9c572800dd771137a488b32cf56adc593dd6b04ca',
    'include/q4t/model/ordered_projection.h': 'e7bcb67dc2ad7df2dce900de8ca2488c5d3237248649d92913cd9779c0afe8b4',
    'src/model/decoder_layer.cu': 'cfda754de508437f82772029d27c1e952b42277aeb3d2e5521daa5f981ea6b9f',
    'src/model/linear_attention.cu': '78c03cfdedbd6abc0746d3ddf3e776ee8ee19e234b8a315363a3e3ba05d6e392',
    'src/model/ordered_projection.cu': '5b957b5dfdf291fbf35a686560fd0b9cb296b944c3298d40185c932a23a32949',
}
PINS = {
    'pilot-gdnstripe-lease.json': 'ae8f34c46feef3bc8d49cb3b4ab967e2d7a0bf8b1e57c4f7bddae0df69e784f5',
    'pilot-gdnstripe-modes.json': '2f2b1c42597fd44706fa0a2c09c62035df440544d6b86f8c1a5d269539d1b65e',
    'pilot-gdnstripe-queries.jsonl': '2b7618734fbdf12763330cf674e5462808c77cfced22ce1014dbb7eb01510d75',
    'pilot-gdnstripe-result.json': '66bc0cd332d15154b6c90c015158aceab6725c16c40da82c33f82fb704cf4c21',
    'pilot-gdnstripe-window.json': '5696c09654a5dda57da786dc1f420962f40ef6f09ba01f49e38027ce2ad6d746',
    'pilot-gdnstripe.json': 'ab46789d162d3e7bab74a2e43b4e43841593e90e23d0c28dd3bb8ddae825f9e0',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['uncached first token', 'decode'], []]


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', CANDIDATE[0] + '^').decode().strip() == BASE,
            'unexpected source parent')
    changed = git('diff', '--name-only', BASE, CANDIDATE[0], *domain)
    require(changed.decode().splitlines() == sorted(FILES), 'changed domain')
    for file, digest in FILES.items():
        require(sha256(git('show', CANDIDATE[0] + ':' + file)).hexdigest() == digest, file)

    def scan(rev):
        data = git('show', rev + ':src/model/linear_attention.cu')
        start = data.index(b'// Lane L keeps column j')
        return data[start:data.index(b'// ---- Chunked tensor-core', start)]

    require(scan(GDN['CANDIDATE'][0]) == scan(CANDIDATE[0]), 'XOR scan')
    print('35B ordered input stripe and XOR sources verified')


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def stripe(row, pack):
    return (row // 8 * 256 + pack) * 8 + row % 8


def packed_source(address):
    row, pack = divmod(address, 8 * 256)
    return row * 8 + pack % 8, pack // 8


def check_stripe(reorder=packed_source, read=stripe, step=8, skew=2):
    """Prove one full 128-column tile, translated by whole stripes.

    The load kernel has one block per stripe. All 256 threads read
    eight packs before the barrier. Small tiles index independently by
    output column. In a full tile the same packs go through shared FP32
    memory. Row and column tiles have independent output ownership.
    """
    writes = {thread + i * 256 for thread in range(256) for i in range(8)}
    require(writes == set(range(2048)), 'load ownership')
    for address in writes:
        row, pack = reorder(address)
        require(0 <= row < 8 and 0 <= pack < 256 and
                stripe(row, pack) == address, 'in-place permutation')
    for row in range(128):
        for pack in range(256):
            require(packed_source(read(row, pack)) == (row, pack), 'small tile')
    for base in range(0, 256, 4):
        tile = {}
        for thread in range(256):
            for half in (0, 1):
                row, group = thread // 4 + 64 * half, thread % 4
                ptr = (row // 8 * 256 + group) * 8 + row % 8
                source = packed_source(ptr + base * step)
                key = (group, row // 4 ^ (skew * group), row % 4)
                require(key not in tile, 'shared write')
                tile[key] = source
        for row in range(128):
            for group in range(4):
                key = (group, row // 4 ^ (2 * group), row % 4)
                require(tile[key] == (row, base + group), 'shared read')
    for n in (4096, 8192):
        require(read(n - 1, 255) == n * 256 - 1 and n % 128 == 0, 'matrix end')
    for count in range(1, 129):
        offsets = [4 * lane + i % 4 + (i // 4) * 64
                   for lane in range(16) for i in range(8)]
        require(sorted(i for i in offsets if i < count) == list(range(count)),
                'output tail')
        require(all(i % 4 == 0 for i in offsets[::4]), 'vector alignment')
    for count in range(2, 128):
        rows = [group * 4 + i for group in range((count + 3) // 4)
                for i in range(4) if group * 4 + i < count]
        require(rows == list(range(count)), 'small row tail')


def check_decode(wide_stride=8, gate_stride=1, lead=2):
    """Reconstruct each asynchronous consumer and both gate blocks."""
    outputs = []
    for block in range(386):
        tag = 'a' if block == 0 else 'b' if block == 1 else 'qkv' if block < 258 else 'z'
        first = 0 if block < 2 else (block - (2 if block < 258 else 258)) * 32
        outputs.extend((tag, first + lane) for lane in range(32))
    expected = {(key, row) for key, count in (
        ('a', 32), ('b', 32), ('qkv', 8192), ('z', 4096)) for row in range(count)}
    require(len(outputs) == len(expected) and set(outputs) == expected, 'grid')
    for gate in (True, False):
        stride = gate_stride if gate else wide_stride
        for lane in range(32):
            start = lane * 256 if gate else (lane // 8) * 8 * 256 + lane % 8
            ring = [0, 1]
            for burst in range(32):
                slot = burst % 2
                require(ring[slot] == burst, 'pipeline slot')
                for p in range(8):
                    pack = burst * 8 + p
                    address = start + stride * pack
                    owner = divmod(address, 256) if gate else packed_source(address)
                    require(owner == (lane, pack), 'decode owner')
                ring[slot] = burst + lead if burst + lead < 32 else None
            require(ring == [None, None], 'drain')


def resources(programs):
    path = programs / 'gdnstripe-program/q4t'
    require(sha256(path.read_bytes()).hexdigest() == CANDIDATE[2], 'binary identity')
    listing = subprocess.check_output(['cuobjdump', '--dump-resource-usage', path], text=True)
    for symbol, expected in (
            ('ProjectTileILb1ELb1', (128, 0, 50176, 0)),
            ('ProjectTileILb0ELb1', (128, 0, 50176, 0)),
            ('ProjectGdnILb1', (148, 0, 9216, 0)),
            ('InterleaveGdn', (38, 0, 0, 0)),
            ('Gdn35PrefillScan', (72, 0, 1024, 0))):
        pattern = (r' Function \w+' + symbol + r'\w+:\n'
                   r'  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)')
        require(re.findall(pattern, listing) == [tuple(map(str, expected))],
                'compiled footprint ' + symbol)
    print('35B GDN kernel resources verified')


def verify():
    check_stripe()
    check_decode()
    GDN['check_order']()
    stage, tag = 'gdnstripe', 'pilot-gdnstripe'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], gdnstripe=CANDIDATE)
    CHECK.scope(HERE, [tag])
    for name, digest in PINS.items():
        folder = control if name.startswith('pilot-burst') else HERE
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    parent = json.loads((control / 'pilot-burst.json').read_bytes())
    meta = json.loads((control / 'pilot-burst-modes.json').read_bytes())
    data, modes = read(tag), read(tag + '-modes')
    require('gdn_storage' not in meta, 'control storage')
    require('gdn_storage' not in modes, 'unexpected compressed weights')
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
    print('ordinary striped GDN pilot', misses)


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
