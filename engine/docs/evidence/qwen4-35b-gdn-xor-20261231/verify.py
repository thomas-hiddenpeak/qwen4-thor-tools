"""Replay the Thor 35B GDN lane-permutation pilot with speculation off."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
SCAN = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-scan-20261231/verify.py'))
STORAGE, CHECK, TILES, B, Q = (SCAN[k] for k in ('STORAGE', 'CHECK', 'TILES', 'B', 'Q'))
require = CHECK.require
BASE = '535a3366850f7933df80de7fd0e2cb4b0a2c3114'
CANDIDATE = ('eb8f81b464936d109b84f56dbf0441953f108c22',
             'f6743ca9dc4e1f4837dbd9e99f55b5cb96b9b8c7',
             '21200d4ccd146db6e72fe52ba3058abb5468d6df8a8a04a1d1d9621454bf6985')
SCAN_FILE = 'src/model/linear_attention.cu'
SCAN_SHA = 'f5a5a63529d74d73e283c3acd71a4493b2fe267e551c800028ef7c7e1f0ab7f2'
PINS = {
    'pilot-gdnxor-lease.json': '3ce6dccc6e28591cd210edea97fa155c5718d99e41b8fe512d861a1868705574',
    'pilot-gdnxor-modes.json': '346a376abe8cbdaabe62320dc8df169cd9e89f865659a7e13d83977196e766cb',
    'pilot-gdnxor-queries.jsonl': 'b6fe8a17c2aa83a7e445962b996cb999c3e07211cb551e7fe304c8a382c4a226',
    'pilot-gdnxor-result.json': 'b043d4aa90056ad1116314517a96481be34848c830069cf2c2b9245fa9ee140a',
    'pilot-gdnxor-window.json': '345801c842c4fd275b067795731f3d5bd745ab7209c5e3f380b97418a43d0ff4',
    'pilot-gdnxor.json': '712ed8980d2fb1c1dbc623ecd242f43bc238f1b4bb40a146b4a9a48e90349d9f',
    'scan.json': '2aa83e5fdef4fdc1a3c25bbd2838fe84bc38635add175818c6549aa5a730c757',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['uncached first token'], []]


def check_sources(engine):
    SCAN['check_sources'](engine)

    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', CANDIDATE[0] + '^').decode().strip() == BASE,
            'unexpected source parent')
    changed = git('diff', '--name-only', SCAN['CANDIDATE'][0], CANDIDATE[0], *domain)
    require(changed.decode().splitlines() == [SCAN_FILE] and sha256(
        git('show', CANDIDATE[0] + ':' + SCAN_FILE)).hexdigest() == SCAN_SHA,
        'lane permutation source')
    print('GDN column permutation and storage sources match')


def column(lane, slot):
    pair, part = divmod(slot, 2)
    return 2 * (pair ^ (lane >> 3)) + (part ^ ((lane >> 2) & 1))


def check_order(load=column, store=column,
                leader=lambda lane, slot: (lane & 28) ^ (4 * slot),
                combine=lambda left, right: (left, right)):
    """Compare ordered expression trees for every lane of one warp.

    Head and column-group indices add constant offsets. The two dot
    products have the same graph. Leaves name each lane's ordered four
    inputs. Nested pairs preserve the order of *both* addends, even when
    the result would round to the same value in a numerical example.
    """
    lanes, columns = range(32), range(8)
    ref = [[tuple((lane * 4 + p, c) for p in range(4)) for c in columns]
           for lane in lanes]
    partial = [[ref[lane][load(lane, j)] for j in columns] for lane in lanes]
    for lane in lanes:
        for j in columns:
            require(store(lane, j) == load(lane, j) == (j ^ (lane >> 2)),
                    'state boundary')
    for offset in (16, 8, 4, 2, 1):
        width = offset // 4
        slots = range(max(width, 1))
        ref = [[(ref[lane][c], ref[lane ^ offset][c]) for c in columns]
               for lane in lanes]
        partial = [[combine(partial[lane][j], partial[lane ^ offset][j + width])
                    for j in slots] for lane in lanes]
        for lane in lanes:
            for j in slots:
                require(partial[lane][j] == ref[lane][j ^ (lane >> 2)],
                        'ordered dot product')
    for lane in lanes:
        for j in columns:
            c = load(lane, j)
            src = leader(lane, j)
            require(src == 4 * c and partial[src][0] == ref[4 * c][c],
                    'correction broadcast')
    print('GDN ordered reduction, 32 lanes, 8 columns, 5 stages')


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_assembly(folder):
    records = read('scan')
    programs = {'burst-program': Q['PROGRAMS']['burst'][2],
                'gdnscan-program': SCAN['CANDIDATE'][2], 'gdnxor-program': CANDIDATE[2]}
    require(records.keys() == programs.keys(), 'unexpected program set')
    for tag, digest in programs.items():
        record = records[tag]
        require(record['binary'] == digest and sum(record['counts'].values()) ==
                record['instructions'] == 1 + (record['loop_end'] - record['loop_begin']) // 16,
                'scan record')
        if folder is not None:
            binary = folder / tag / 'q4t'
            require(sha256(binary.read_bytes()).hexdigest() == digest, 'program identity')
            require(dict(SCAN['disassemble'](binary), binary=digest) == record,
                    'scan disassembly')
    before, prior, after = [records[k] for k in programs]
    require([v['instructions'] for v in (before, prior, after)] == [267, 268, 242]
            and prior['counts']['FSEL'] == 28 and 'FSEL' not in after['counts'],
            'static recurrence counts')
    for op, total in (('FFMA', 97), ('FMUL', 33), ('FADD', 18),
                      ('SHFL.BFLY', 18), ('SHFL.IDX', 8)):
        require(prior['counts'][op] == after['counts'][op] == total, op)
    print('static scan counts', [records[t]['instructions'] for t in programs])


def verify():
    check_order()
    stage, tag = 'gdnxor', 'pilot-gdnxor'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], gdnxor=CANDIDATE)
    CHECK.scope(HERE, [tag], ['scan.json'])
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
    print('ordinary GDN column pilot', misses, 'logical bytes saved', saved)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    check_assembly(args.programs)
