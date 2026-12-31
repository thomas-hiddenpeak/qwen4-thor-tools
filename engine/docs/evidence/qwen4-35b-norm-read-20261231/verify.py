"""Replay ordinary 35B token normalization with the retained kv-stride controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parent / 'qwen4-35b-row-scratch-20261231'
PRIOR = runpy.run_path(str(SCRATCH / 'verify.py'))
PREV, CONTROL, CHECK, Q, TILES, STORE, B, SHADOW, ROOT, require = (
    PRIOR[k] for k in ('PREV', 'CONTROL', 'CHECK', 'Q', 'TILES', 'STORE',
                       'B', 'SHADOW', 'ROOT', 'require'))
BASE = 'c2a7fb7c22bc48f7be196b483587330d6dbc7da9'
CANDIDATE = ('52b1fb52315f173b314fc4bddf65985c278a4ab8',
             'ce23dfc9c082210d1fa8247bc6e1f314d14b7654',
             'd07d9047f5bba9b0e9516d0ab84ac8fdec625813b10208247b0b1d1b1080e7d4')
CHECK.HERE = HERE
CHECK.PROGRAMS['normread'] = CANDIDATE
SOURCE = 'src/model/hyperconnection.cu'

PINS = {
    'kvstride-memory.json': 'f90a25066e2fa23cfd3541e31a56e3c191fe9001a13a6d0e8936d2e0b0da6ea1',
    'normread-memory.json': 'fe8da95b62c170eb06f2a4e9432b832f7c30b97878a608dc7fd1eb98a57a8fc7',
    'pilot-normread-lease.json': '48d2271d7aeae46a02605d62f62c27d0eda2f1fbb5a209985f38b39a2139fa45',
    'pilot-normread-modes.json': '3b659e2eaf4b3f06c3162c2a62ed577479f1a74636f4f759acdc5021864de341',
    'pilot-normread-queries.jsonl': 'b0756da29d6ee2a4f4a7d7195cca0ceba01811c7ab03aaa4c51b18a022fd90a7',
    'pilot-normread-result.json': 'c7a067df4304b04c2d4c71e49f796cc4711e0db984ec5cbdec32f7983f0279ce',
    'pilot-normread-window.json': 'e443e9227e8fcd2541814fb9e6059b65e1d973fab5ea485857a3ec44d8aa6463',
    'pilot-normread.json': '8891005c1070a2ba4bb7de0f6c4ecec49df75eb60d516cac4e2b42ef9e05af1a',
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])
    PRIOR['check_sources'](engine)
    revision = CANDIDATE[0]
    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', revision + '^').decode().strip() == BASE, 'candidate parent')
    require(not git('diff', '--name-only', PRIOR['BASE'], BASE, *domain), 'runtime drift')
    require(git('diff', '--name-only', PRIOR['COMBO'][0], revision, *domain)
            .decode().splitlines() == [SOURCE], 'normalization scope')
    for ref, digest in [(BASE, '43f789f408edc9bac5532d58a9b752e46e9f8c7f1cb86972741089de8e418bd0'),
                        (revision, '34dcbb706e51f09e01b2b0a1a1abc97c8f7f0e128ccc20964a0f44844760eef4')]:
        require(sha256(git('show', ref + ':' + SOURCE)).hexdigest() == digest, SOURCE)
    print('normalization source and inherited buffers verified')


def compare_combo(prefix, data, tiers):
    name = prefix + 'rowunroll.json'
    raw = (SCRATCH / name).read_bytes()
    require(sha256(raw).hexdigest() == PRIOR['PINS'][name], 'comparison digest')
    older = json.loads(raw)
    STORE['paired_ids'](older['rows'], data['rows'], set(), 3 * len(tiers))
    for length in tiers:
        def rate(record):
            return median(r['decode_tps'] for r in record['rows'] if r['length'] == length)
        print('ordinary decode vs prior study', length, rate(data) / rate(older) - 1)


def pilot():
    variant, ids, previous = 'normread', set(), 0
    prefix = 'pilot-'
    tag = prefix + variant
    tiers = [1024, 4096]
    count = 3 * len(tiers)
    raw = (CONTROL / (prefix + 'kvstride.json')).read_bytes()
    require(sha256(raw).hexdigest() == PREV['PINS'][prefix + 'kvstride.json'],
            'control HTTP record')
    base = json.loads(raw)
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary(variant, data, info)
    require(not info['early'] and not info['layer_save'] and 'gdn_storage' not in info,
            'unexpected storage path')
    before, after = base['rows'], data['rows']
    STORE['paired_ids'](before, after, set(), count)
    STORE['record_ids'](after, ids, count)
    SHADOW['check_views'](info['views'], count)
    Q['cache_window'](after)
    TILES['check_streams'](after)
    TILES['check_plan'](data, base, False)
    CHECK.RUN.OLD['cleanup'](data)
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'] == base['reservation'] and
            data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rec, port = CHECK.exclusive(tag, 520, [(info['server_pid'], after)], previous)
    expected = TILES['pilot_command'](tag)
    expected[-2] = f'{ROOT}/kvstride/.q4t-work/{prefix}kvstride/http/results.json'
    argv = list(base['server']['argv'])
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'HTTP invocation')
    # Apply the same short HTTP gates as the prior ordinary decode decision.
    result = PREV['decide'](before, after, tiers)
    require(result == read(tag + '-result'), 'pilot arithmetic')
    compare_combo(prefix, data, tiers)
    return PRIOR['misses'](result, True)


def inspect(binary):
    """Hash the two kernel bodies and locate their LDG/STG ordering."""
    def dump(*opts):
        return subprocess.run(['cuobjdump', *opts, str(binary)], check=True,
                              capture_output=True, text=True).stdout
    usage = dump('--dump-resource-usage')
    symbols = re.findall(
        r' Function (\w+hyperconnection_cu_\w+NormRow35ILb([01])EE\w+):\n'
        r'  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', usage)
    require(len(symbols) == 2 and {row[1] for row in symbols} == {'0', '1'}, 'norm symbols')
    code = dump('--dump-sass', '--function', ','.join(row[0] for row in symbols))
    kernels = {}
    for name, kind, regs, stack, shared, local in symbols:
        marker = 'Function : ' + name + '\n'
        require(code.count(marker) == 1, 'unique kernel')
        body = code.split(marker)[1].split('Function : ')[0]
        instructions = re.findall(r'/\*[0-9a-f]{4,6}\*/\s+([^;\n]+) ;', body)
        ops = [re.sub(r'^@!?P\w*\s+', '', s.strip()).split()[0].split('.')[0]
               for s in instructions]
        require(ops.count('BAR') == 1 and 'STG' in ops and 'LDG' in ops, 'memory operations')
        kernels[kind] = dict(
            registers=int(regs), stack=int(stack), shared=int(shared), local=int(local),
            instructions=len(ops), load_count=ops.count('LDG'), store_count=ops.count('STG'),
            loads_before_store=ops[:ops.index('STG')].count('LDG'),
            loads_before_barrier=ops[:ops.index('BAR')].count('LDG'),
            sha256=sha256('\n'.join(s.strip() for s in instructions).encode()).hexdigest())
    return dict(program=sha256(binary.read_bytes()).hexdigest(), kernels=kernels)


def check_memory(report, program, *, trial):
    require(report['program'] == program and set(report['kernels']) == {'0', '1'},
            'normalization kernels')
    for key, kernel in report['kernels'].items():
        # Each tuple gives all loads, loads before the first store, and
        # loads before the reduction barrier for the pinned binary.
        expected = ({'0': (32, 32, 32), '1': (49, 49, 49)} if trial else
                    {'0': (32, 17, 16), '1': (64, 3, 48)})
        actual = (kernel['load_count'], kernel['loads_before_store'],
                  kernel['loads_before_barrier'])
        require(actual == expected[key] and kernel['stack'] == kernel['local'] == 0
                and kernel['shared'] == 1536 and kernel['store_count'] == (16 if key == '0' else 32),
                'normalization instruction record')


def decision(missed):
    require(missed == {'1024': [], '4096': ['uncached first token', 'first total',
                                            'individual total']}, 'pilot decision')


def verify():
    meta = {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == set(PINS), 'evidence scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    missed = pilot()
    decision(missed)
    check_memory(read('kvstride-memory'), PREV['CANDIDATE'][2], trial=False)
    check_memory(read('normread-memory'), CANDIDATE[2], trial=True)
    print('ordinary 35B normalization pilot verified, no adoption', missed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--inspect', nargs=2, type=Path, metavar=('CONTROL', 'CANDIDATE'))
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.inspect:
        for tag, binary in zip(('kvstride', 'normread'), args.inspect, strict=True):
            require(inspect(binary) == read(tag + '-memory'), 'kernel disassembly identity')
        print('both CUDA programs match the normalization records')
