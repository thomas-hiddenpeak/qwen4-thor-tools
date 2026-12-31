"""Compare ordinary Thor prefill with the first completed prefix-burst pilot."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-prefix-burst-20261231'
PRIOR = runpy.run_path(str(CONTROL / 'verify.py'))
CHECK = PRIOR['CHECK']
B = CHECK.BASE
TILES = CHECK.TILES
require = CHECK.require
BASE = 'eb55e6653f6a9877b675284da26f6191baaf517d'
PROGRAMS = {
    'burst': PRIOR['CANDIDATE'],
    'regquad': ('db859935a8a4c941200875e734f341d61e11ea55',
                '7bddb84c30359aeb1c8ebf469c4292575a1bdfe9',
                '4968de889c0345b783e950cf87c0e1114c122624acf5d362c10a2d6baa64c861'),
    'asyncquad': ('b8e1cf3b48b06d72ba1342f62c780ecdb165a461',
                  'cb3393af256ed8f107f12f26caeb3cb7087e1fe1',
                  '3975b7e0d462b0a66219b1e62aaf47a5c0f9a93f31fd52d710aefbeba7c4bbe5'),
}
PROJECTION = 'src/model/ordered_projection.cu'
SOURCES = {
    'burst': '13d80fed65a5e9247ca62d1711feed3337a04e751b4692aab88509988d16396c',
    'regquad': '82df91becca19d3924a3d1fd42769cc2e7b59227ff5ec364ed69a04e63cfb7ce',
    'asyncquad': 'd28687fa161fb569a1c6619193d770ac68c70e252a05660a66e3b4b0b13f7f7d',
}
PINS = {
    'asyncquad-code.json': '94355568cbf97c0fc1017ce68bd534eb422cf54a7180339096ebbeb69a0486a9',
    'burst-code.json': 'e227c0501733a5272bf78b717e2665750c4e3231e74c600d2b3c366131098a10',
    'pilot-asyncquad-lease.json': 'bdf5e52ad1b2f973ded23a75a37281e061d2a42908509086d219444b2bd59637',
    'pilot-asyncquad-modes.json': '610dfe826fc873e48a51803b91b05443ac94d1daf4a63928260a7a772f7874e7',
    'pilot-asyncquad-window.json': '75f8e3ed440a837a96f95465aed91d85170b84452b1605db089986ed09330129',
    'pilot-asyncquad.json': '0e6190c4c1f2d8da5fdc819879dd66998161166003d2b4ad3136318780c99a51',
    'pilot-burst-modes.json': 'a58d2ba705f21d11612353479b04ab6878f6c9488411a29e23920c5fd6df46a9',
    'pilot-burst.json': 'b92a737ab8c1db93b61572722fc6eeee5f6ecb54d07de46f2aa1ff278ceb4d4b',
    'pilot-regquad-lease.json': '16bfbe4411a9eb32fa7ce993dd6f224030748cda4be43e3bcfd20e8259199419',
    'pilot-regquad-modes.json': '149103175a246c35bf6221f7b39957dfcd29023f96462643cde2bbd264b93cb1',
    'pilot-regquad-window.json': 'ee58544738d80f49eca90db65cf755ebba4c57df8da6520b42da86227255fec7',
    'pilot-regquad.json': 'ea1a77d11da23f53c5e649d6313e4bf7741d18740050148662c22f8fc4919d22',
    'regquad-code.json': '70499973a5b396e9b8488cf428cf991d1a9a8ebcbada229af9c21b5400315c58',
}
OUTCOME = {
    'regquad': [
        ['uncached first token', 'decode', 'first total', 'median total'],
        ['uncached first token', 'first total', 'median total']],
    'asyncquad': [
        ['uncached first token', 'first total', 'median total'],
        ['uncached first token', 'first total', 'median total']],
}


def check_code(name, report):
    require(report['program'] == PROGRAMS[name][2] and set(report['kernels']) == {'0', '1'},
            'kernel or binary identity')
    for lane, kernel in report['kernels'].items():
        ops = kernel['opcodes']
        require(ops['FFMA'] == 512 and kernel['stack'] == kernel['local'] == 0 and
                re.fullmatch('[a-f0-9]{64}', kernel['sha256']), 'compute or spill')
        require(ops.get('STG.E.64', 0) == (16 if lane == '1' else 0)
                and ops.get('STG.E.U16', 0) == (64 if lane == '0' else 0),
                'final stores')
        registers = {'burst': (128, 127), 'regquad': (127, 127), 'asyncquad': (123, 123)}
        require(kernel['registers'] == registers[name][int(lane)], 'register count')
        direct = name == 'regquad'
        require(kernel['shared'] == (33792 if direct else 50176) and
                ops.get('LDGSTS.E.BYPASS.128', 0) == (0 if direct else 8) and
                ops.get('LDG.E.128.CONSTANT', 0) == (8 if direct else 0),
                'load dispatch')
        require(ops.get('STS.128', 0) == (0 if name == 'burst' else 8) and
                ops.get('STS', 0) == (32 if name == 'burst' else 0),
                'shared stores')



def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])
    for name, (commit, _, _) in PROGRAMS.items():
        source = git('show', commit + ':' + PROJECTION)
        require(sha256(source).hexdigest() == SOURCES[name], 'projection source')
        if name != 'burst':
            paths = git('diff', '--name-only', BASE, commit, '--',
                        'CMakeLists.txt', 'src', 'include', 'tools/verify')
            require(paths.decode().splitlines() == [PROJECTION], 'unexpected runtime diff')
    require(sha256(git('show', BASE + ':' + PROJECTION)).hexdigest() == SOURCES['burst'],
            'merged control changed')
    print('all projection sources match')


def inspect(binary):
    def dump(*opts):
        # A linked executable has multiple images. Other images may not
        # contain these two kernels, so verify the extracted bodies directly.
        return subprocess.run(['cuobjdump', *opts, binary], check=True,
                              capture_output=True, text=True).stdout
    usage = dump('--dump-resource-usage')
    symbols = re.findall(
        r' Function (\w+ordered_projection_cu_\w+ProjectTileILb([01])EE\w+):\n'
        r'  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', usage)
    require(len(symbols) == 2 and {s[1] for s in symbols} == {'0', '1'}, 'tile symbols')
    sass = dump('--dump-sass', '--function', ','.join(k[0] for k in symbols))
    result = {}
    for name, k, regs, stack, shared, local in symbols:
        marker = 'Function : ' + name + '\n'
        require(sass.count(marker) == 1, 'tile kernel count')
        chunk = sass.split(marker)[1].split('Function : ')[0]
        inst = [m[1].strip() for m in re.finditer(r'/\*[0-9a-f]{4,6}\*/\s+([^;\n]+) ;', chunk)]
        counts = {}
        for instruction in inst:
            op = re.sub(r'^@!?P\w*\s+', '', instruction).split(' ')[0]
            if op.startswith(('LD', 'ST', 'FFMA', 'DEPBAR', 'BAR')):
                counts[op] = counts.get(op, 0) + 1
        result[k] = dict(registers=int(regs), stack=int(stack), shared=int(shared),
                         local=int(local), instructions=len(inst), opcodes=counts,
                         sha256=sha256('\n'.join(inst).encode()).hexdigest())
    return dict(program=sha256(binary.read_bytes()).hexdigest(), kernels=result)


def verdict(n, control, actual):
    """First token uses a no-cache median only for the uncached 1K tier."""
    require(len(control) == len(actual) == 3, 'incomplete tier')
    for series in (control, actual):
        for x in series:
            require(x['length'] == n and all(
                type(x[key]) in (int, float) and math.isfinite(x[key]) and x[key] > 0
                for key in ('latency', 'ttft', 'decode_tps')), 'invalid timing')
    def first(seq):
        return median(x['ttft'] for x in seq) if n == 1024 else seq[0]['ttft']
    def center(seq, key):
        return median(x[key] for x in seq)
    require(n in (1024, 4096), 'unexpected pilot tier')
    target = .05
    misses = []
    if first(actual) > (1 - target) * first(control):
        misses.append('uncached first token')
    if center(actual, 'decode_tps') < center(control, 'decode_tps'):
        misses.append('decode')
    if actual[0]['latency'] >= control[0]['latency']:
        misses.append('first total')
    if center(actual, 'latency') >= center(control, 'latency'):
        misses.append('median total')
    def delta(key):
        return [1000 * (b[key] - a[key]) for a, b in zip(control, actual, strict=True)]
    return dict(first_reduction=1 - first(actual) / first(control),
                decode_gain=center(actual, 'decode_tps') / center(control, 'decode_tps') - 1,
                median_reduction=1 - center(actual, 'latency') / center(control, 'latency'),
                first_ms=delta('ttft'), total_ms=delta('latency'), misses=misses)


def decide(before, after, tiers):
    gains = B['JOINT']['QUAD']['pairs'](before, after, tiers)
    result = {}
    for n in tiers:
        control, actual = ([r for r in rows if r['length'] == n] for rows in (before, after))
        entry = verdict(n, control, actual)
        require(abs(gains[n] - entry['decode_gain']) < 1e-10, 'inconsistent decode')
        result[str(n)] = entry
    return result


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def cache_window(rows):
    for row in rows:
        events = row['cache']
        for ev in events:
            ms = ev['ms']
            require(type(ms) in (int, float) and math.isfinite(ms) and ms >= 0
                    and (ev['event'] != 'save' or ms > 0), 'cache duration')
        require(sum(x['ms'] for x in events) < row['ttft'] * 1000, 'cache duration sum')


def compare(stage, parent, previous, seen):
    tag = 'pilot-' + stage
    data, modes = read(tag), read(tag + '-modes')
    rows = data['rows']
    CHECK.ordinary(stage, data, modes)
    require(not modes['layer_save'], 'unexpected layer writes')
    cache_window(rows)
    TILES['check_plan'](data, parent, False)
    TILES['check_streams'](rows)
    CHECK.RUN.OLD['cleanup'](data)
    require(CHECK.BASE['ARENA']['peak'](parent, data) <= 0 and
            data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rec, port = CHECK.exclusive(tag, 520, [(modes['server_pid'], rows)], previous)
    expected = TILES['pilot_command'](tag)
    expected[-2] = TILES['ROOT'] + '/burst/.q4t-work/pilot-burst/http/results.json'
    argv = parent['server']['argv'].copy()
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(parent['server'], argv=argv), 'ordinary command')
    PRIOR['STORE']['record_ids'](rows, seen, 6)
    result = decide(parent['rows'], rows, [1024, 4096])
    require(result == read(tag + '-result') and
            [v['misses'] for v in result.values()] == OUTCOME[stage], 'HTTP decision')
    print(stage, [v['misses'] for v in result.values()])
    return rec['finished']['monotonic']


def verify():
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(PROGRAMS)
    extra = [key + '-code.json' for key in PROGRAMS]
    CHECK.scope(HERE, ['pilot-' + stage for stage in OUTCOME], extra)
    for name, digest in PINS.items():
        root = CONTROL if name.startswith('pilot-burst') else HERE
        require(sha256((root / name).read_bytes()).hexdigest() == digest, name)
    for name in PROGRAMS:
        check_code(name, read(name + '-code'))
    parent = json.loads((CONTROL / 'pilot-burst.json').read_bytes())
    meta = json.loads((CONTROL / 'pilot-burst-modes.json').read_bytes())
    CHECK.ordinary('burst', parent, meta)
    TILES['check_streams'](parent['rows'])
    CHECK.RUN.OLD['cleanup'](parent)
    cache_window(parent['rows'])
    seen = set()
    PRIOR['STORE']['record_ids'](parent['rows'], seen, 6)
    previous = 0
    for stage in OUTCOME:
        previous = compare(stage, parent, previous, seen)
    print('ordinary HTTP replay passed, candidate decision NO_GO')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path, metavar='DIRECTORY',
                        help='check retained binaries in DIRECTORY/NAME-program/q4t')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        for key in PROGRAMS:
            program = args.programs / (key + '-program') / 'q4t'
            require(sha256(program.read_bytes()).hexdigest() == PROGRAMS[key][2],
                    'unexpected binary')
            require(inspect(program) == read(key + '-code'), 'changed instructions')
        print('all retained binaries match')
