"""Audit ordered 35B full-vocabulary vector reads in ordinary mode."""

from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
STORAGE = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-store-20261231/verify.py'))
VOCAB = runpy.run_path(str(HERE.parent / 'qwen4-35b-vocab-20261231/verify.py'))
CHECK, TILES, B, Q = (STORAGE[k] for k in ('CHECK', 'TILES', 'B', 'Q'))
require = CHECK.require
BASE = '27ca359ecbfd16ab36369759f614adcb679bb129'
CANDIDATE = ('dac000ca43364f63375d5324e88e69005182546e',
             '4cf0af371c7cdbafc2a8e82fe2af64a9a14d5079',
             '5d565090c0521ad9f1f2c57412bb763634d659ddcd4782d57135a9b209bd25e9')
FILES = {
    'src/model/vocab_storage_impl.cuh': '272016c001e381340e944418e3edcfc2d1d257daf6aafe3cf4990a1b19c64693',
}
PINS = {
    'head.json': '0e771231ef457a3188c9e7ac47e295fdf7286a2789f69e91e61b849d01795f75',
    'pilot-vocabplanes-lease.json': 'c56496ba3ce9e0c41e2480b087e09e63c5a6e8c7a0961d4b736f74374b061681',
    'pilot-vocabplanes-modes.json': '96a6c15bd73bc9585432754979162a282c86e79960c527dfdd56dda37167b8ab',
    'pilot-vocabplanes-queries.jsonl': '9f8a8c306691f40bdacbfadcfd2427e1b44be3da766b40520c061d4ac15364fb',
    'pilot-vocabplanes-result.json': '2aabb81087413836aa58129b1d5b9f174a622b60e647e9ef9a813809f1d3552b',
    'pilot-vocabplanes-window.json': '502ab861f7552b13b016d8e571089907cfd0e84be3f44a76242ec8baf594095c',
    'pilot-vocabplanes.json': '07b8edf819f16bf65f40cb177d768541abfa9b1b768e54fd0ff4b9f3d1348360',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['decode', 'first total'],
            ['uncached first token', 'decode', 'first total', 'median total']]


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

    for path in ('src/model/vocab_bits.cuh', 'src/model/gemv.cu',
                 'src/model/model_head.cu', 'src/model/vocab_storage.cuh'):
        old = git('show', Q['PROGRAMS']['burst'][0] + ':' + path)
        new = git('show', CANDIDATE[0] + ':' + path)
        if path == 'src/model/gemv.cu':
            include = b'#include "vocab_storage_impl.cuh"\n'
            guard = (b'// The standalone audio probes share GEMV but have no language model head.\n'
                     b'#ifndef Q4T_SPEECH_REPLAY_ONLY\n' + include + b'#endif\n')
            require(new.count(guard) == 1, 'speech replay guard')
            new = new.replace(guard, include)
        require(old == new, 'shared source ' + path)
    print('ordinary vocabulary source and shared codec verified')


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def plane(i):
    return 4 * (i % 32) + i // 32


def check_layout(encode=plane, restore=plane, order=(0, 1, 2, 3),
                 width=128, stride=4):
    """Label each encoded word. Do not assume equal data hide a swap."""
    for mask in range(4):
        position = 0
        memory = {}
        for g in (0, 1):
            short = bool(mask & (1 << g))
            start = g * (384 if mask & 1 else 512)
            require(position == start and start % 4 == 0, 'group offset')
            for i in range(128):
                for word in range(3 if short else 4):
                    index = encode(i) + word * width if short else 4 * i + word
                    address = start + index
                    require(address not in memory, 'alias')
                    memory[address] = (g, i, word)
            position += 384 if short else 512
        require(sorted(memory) == list(range(position)), 'coverage')
        for g in (0, 1):
            short = bool(mask & (1 << g))
            start = g * (384 if mask & 1 else 512)
            for i in range(128):
                for word in range(3 if short else 4):
                    index = restore(i) + 128 * word if short else 4 * i + word
                    require(memory.get(start + index) == (g, i, word), 'restore')
        for lane in range(32):
            products = [[], []]
            for g in (0, 1):
                short = bool(mask & (1 << g))
                start = g * (384 if mask & 1 else 512)
                for step in order:
                    pack = lane + 32 * step
                    for word in range(3 if short else 4):
                        vector = (lane + word * 32) if short else pack
                        item = step if short else word
                        addr = start + stride * vector
                        require(addr % 4 == 0 and
                                memory.get(addr + item) == (g, pack, word), 'vector')
                    for k in range(8):
                        products[k % 2].append((g * 128 + pack) * 8 + k)
            for half in (0, 1):
                require(products[half] == [p * 8 + k for p in range(lane, 256, 32)
                                           for k in range(half, 8, 2)], 'lane order')
    require(248320 % 8 == 0 and 248320 * 4 % 16 == 0 and
            248320 * (4 + 4096) < 2 ** 31, 'head bounds')
    print('four storage masks, inverse, all lanes and FP32 pair order')


def instructions(path, digest):
    require(sha256(path.read_bytes()).hexdigest() == digest, 'program identity')

    def dump(*args):
        return subprocess.check_output(['cuobjdump', *args, path], text=True,
                                       stderr=subprocess.PIPE)

    listing = dump('--dump-resource-usage')
    pattern = (r' Function (\w+ProjectStored\w+):\n'
               r'  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)')
    symbol, = re.findall(pattern, listing)
    sass = dump('-sass', '-fun', symbol[0])
    require(sass.count('Function : ') == 1 and 'Function : ' + symbol[0] in sass,
            'one vocabulary kernel')
    lines = [s.strip() for s in re.findall(r'/\*[0-9a-f]+\*/\s+([^;/]+);', sass)]
    ops = [s.split()[int(s.startswith('@'))] for s in lines]
    counts = {k: ops.count(k) for k in sorted(set(ops))}
    return dict(binary=digest, symbol=symbol[0], reg=int(symbol[1]), stack=int(symbol[2]),
                shared=int(symbol[3]), local=int(symbol[4]), instructions=len(ops),
                counts=counts, digest=sha256('\n'.join(lines).encode()).hexdigest())


def resources(programs):
    records = read('head')
    pairs = {'burst': Q['PROGRAMS']['burst'][2], 'vocabplanes': CANDIDATE[2]}
    require(records.keys() == pairs.keys(), 'program set')
    for name, digest in pairs.items():
        saved = records[name]
        counts = saved['counts']
        require(saved['binary'] == digest and saved['stack'] == saved['local'] == 0 and
                saved['shared'] == 5120 and saved['instructions'] == sum(counts.values())
                and counts['FFMA'] == 64 and counts['SHFL.DOWN'] == 5, 'projection ops')
        expected = (9, 8, 9) if name == 'burst' else (1, 0, 15)
        loads = tuple(counts.get('LDG.E.' + width + 'CONSTANT', 0)
                      for width in ('', '64.', '128.'))
        require(loads == expected and len(saved['digest']) == 64,
                'static loads including both group types')
        if programs is not None:
            path = programs / (name + '-program') / 'q4t'
            require(instructions(path, digest) == saved, 'compiled ' + name)
        print(name, saved['reg'], {k: v for k, v in counts.items() if k.startswith('LDG.')})


def verify():
    check_layout()
    layout = VOCAB['HERE'] / 'layout.json'
    require(sha256(layout.read_bytes()).hexdigest() ==
            '44772189da86386c107b4a4a0df94277629c17eb9e09f887c99eedf2a9dd590c'
            and VOCAB['storage'](VOCAB['read']('layout')) == 786929152, 'storage bytes')
    stage, tag = 'vocabplanes', 'pilot-vocabplanes'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], vocabplanes=CANDIDATE)
    CHECK.scope(HERE, [tag], ['head.json'])
    for name, digest in PINS.items():
        folder = control if name.startswith('pilot-burst') else HERE
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    parent = json.loads((control / 'pilot-burst.json').read_bytes())
    meta = json.loads((control / 'pilot-burst-modes.json').read_bytes())
    data, modes = read(tag), read(tag + '-modes')
    require('gdn_storage' not in meta, 'control storage')
    require('gdn_storage' not in modes, 'unexpected GDN compression')
    for log in (meta, modes):
        require(log['storage'] == [
            '[35b] stored_vocab rows=248320 bytes=786929152 dense=1017118720 split=0'
        ], 'header or payload bytes')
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
    print('ordinary vocabulary pilot', misses)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    resources(args.programs)
