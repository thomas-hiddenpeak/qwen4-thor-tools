"""Replay the eight-head sparse attention pilot with the ordinary kv-stride control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-kv-stride-20261231'
PREV = runpy.run_path(str(CONTROL / 'verify.py'))
CHECK, Q, B, TILES, STORE, SHADOW, ROOT = (
    PREV[k] for k in ('CHECK', 'Q', 'B', 'TILES', 'STORE', 'SHADOW', 'ROOT'))
require = CHECK.require
BASE = 'c4308298de1dd277089e442928ae96bac4d811ae'
CANDIDATE = ('6fad145f7bd22b78e31f4bfcea9f3b6792cbedbd',
             'f3a7265dab47a7d093b134adc7f7ca3fa9f69f6f',
             '4d54dc781d9471a1758a4f5b01409cf19612c8917d8067d3e5e7015833526fc6')
CHECK.HERE = HERE
CHECK.PROGRAMS['qsaheads'] = CANDIDATE
ATTENTION = 'src/model/full_attention.cu'
REVISIONS = {
    PREV['CANDIDATE'][0]: '76ed3cb050d26e5e31243612add25c13147c44195fc183d2d7313f7765f6b166',
    BASE: '76ed3cb050d26e5e31243612add25c13147c44195fc183d2d7313f7765f6b166',
    CANDIDATE[0]: 'f842e533d8add62c2597cfbeb0349fbafeec23b84aaaca88783a23a02de9800e',
}
PINS = {
    'kvstride-code.json': '803a37b92d4970e60d734ab4950df656401e67a7a16a72ed50de64c9ffd79f5e',
    'pilot-qsaheads-lease.json': 'cab3f6ac5d9f9210b621a5fd15692045404d7faeb6b55ae49ee0b31cf4e77312',
    'pilot-qsaheads-modes.json': '92742da338ffd6735d017872fb1d2f2e71f03326040ecaf374e79c59175d8f9c',
    'pilot-qsaheads-queries.jsonl': '5d1ec4a18f83669d0bf1774ecfaa8654104077416a2f42636b30b704cc67e90e',
    'pilot-qsaheads-result.json': 'd97315c5985b5d1bf3af98e5bae84914e9946e9379538f67829377b23775ecf1',
    'pilot-qsaheads-window.json': 'e3074e0a8eaa169c6ab53aebd1b487a0c1827a26e01e5a39ca11a95b553ab74f',
    'pilot-qsaheads.json': '991da5a50598e64b59202fa7c6e8f151203ae7241f68860e43803ba7ce738906',
    'qsaheads-code.json': '9e5ecab4f50413dc1d3770217f8b41353655a8530948deaf21459b135682395e',
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])
    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', CANDIDATE[0] + '^').decode().strip() == BASE,
            'candidate parent')
    for ref, digest in REVISIONS.items():
        require(sha256(git('show', ref + ':' + ATTENTION)).hexdigest() == digest,
                'full attention identity')
    prior = git('diff', '--name-only', PREV['CANDIDATE'][0], BASE, *domain)
    require(prior.decode().splitlines() == [
        'cmake/ChatProtocolIdentity.cmake', 'src/server/chat_generation.cpp',
        'src/server/prefix_readback.h'], 'unexpected control differences')
    files = git('diff', '--name-only', BASE, CANDIDATE[0], *domain)
    require(files.decode().splitlines() == [ATTENTION], 'unexpected runtime change')
    print('control and experimental sources verified')


def pilot():
    tag = 'pilot-qsaheads'
    raw = (CONTROL / 'pilot-kvstride.json').read_bytes()
    require(sha256(raw).hexdigest() ==
            'c6b1af3f4fa04964dac0cf57f0201e6df2f0f0b80ba95d0db9e66d21309dce9f',
            'control HTTP record')
    base = json.loads(raw)
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary('qsaheads', data, info)
    require(not info['early'] and not info['layer_save'] and 'gdn_storage' not in info,
            'unexpected storage path')
    before, after = base['rows'], data['rows']
    STORE['paired_ids'](before, after, set(), 6)
    SHADOW['check_views'](info['views'], 6)
    Q['cache_window'](after)
    TILES['check_streams'](after)
    TILES['check_plan'](data, base, False)
    CHECK.RUN.OLD['cleanup'](data)
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'] == base['reservation'] and
            data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rec, port = CHECK.exclusive(tag, 520, [(info['server_pid'], after)], 0)
    expected = TILES['pilot_command'](tag)
    expected[-2] = f'{ROOT}/kvstride/.q4t-work/pilot-kvstride/http/results.json'
    argv = list(base['server']['argv'])
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'HTTP invocation')
    # Apply the same short HTTP gates as the prior ordinary decode decision.
    result = PREV['decide'](before, after, [1024, 4096])
    require(result == read(tag + '-result'), 'pilot arithmetic')
    return {n: x['misses'] for n, x in result.items()}


def inspect(binary):
    """Count emitted instructions in the linked QSA specializations."""
    def dump(*args):
        return subprocess.run(['cuobjdump', *args, binary], capture_output=True,
                              check=True, text=True).stdout
    symbols = re.findall(
        r' Function (\w+full_attention_cu_\w+SparseAttentionKernelILb([01])ELi(8|12)EE\w+):\n'
        r'  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', dump('--dump-resource-usage'))
    require(len(symbols) == 3, 'expected three sparse attention kernels')
    text = dump('--dump-sass', '--function', ','.join(k[0] for k in symbols))
    result = {}
    for name, parallel, heads, regs, stack, shared, local in symbols:
        key = f'{heads}-{parallel}'
        marker = 'Function : ' + name + '\n'
        require(key not in result and text.count(marker) == 1, 'ambiguous kernel')
        piece = text.split(marker)[1].split('Function : ')[0]
        body = [m[1].strip() for m in re.finditer(r'/\*[0-9a-f]{4,6}\*/\s+([^;\n]+) ;', piece)]
        ops = [re.sub(r'^@!?P\w*\s+', '', x).split(' ')[0] for x in body]
        result[key] = dict(registers=int(regs), stack=int(stack), shared=int(shared),
                           local=int(local), instructions=len(ops),
                           matrix=sum(x.startswith('HMMA') for x in ops),
                           block_sync=sum(x.startswith('BAR.SYNC') for x in ops),
                           warp_sync=sum(x.startswith('WARPSYNC') for x in ops),
                           sha256=sha256('\n'.join(body).encode()).hexdigest())
    return dict(program=sha256(binary.read_bytes()).hexdigest(), kernels=result)


def coordinates():
    """Map one KV head's two output tiles per warp back to [head, dim]."""
    for warp in range(8):
        for lane in range(32):
            for tile in range(2):
                for part in range(4):
                    head = lane % 4 * 2 + part % 2
                    dim = (warp + 8 * tile) * 16 + lane // 4 + 8 * (part // 2)
                    yield head, dim


def check_layout(destinations):
    actual = list(destinations)
    expected = {(h, d) for h in range(8) for d in range(256)}
    require(len(actual) == len(expected) and set(actual) == expected,
            'missing, duplicate or out-of-range PV destination')


def check_code(control, candidate):
    require(control['program'] == PREV['CANDIDATE'][2]
            and candidate['program'] == CANDIDATE[2], 'program identity')
    before, after = control['kernels'], candidate['kernels']
    require(set(before) == set(after) == {'12-0', '12-1', '8-1'}, 'kernel coverage')
    for name in ('12-0', '12-1'):
        require(before[name] == after[name], 'changed Flash instruction report')
    for entry, counts in [(before['8-1'], (20, 7, 40, 49488, 1708)),
                          (after['8-1'], (18, 5, 48, 48976, 1656))]:
        require((entry['matrix'], entry['block_sync'], entry['registers'],
                 entry['shared'], entry['instructions']) == counts and
                entry['local'] == entry['stack'] == 0, 'eight-head MMA or synchronization')


def decision(missed):
    require(missed == {'1024': ['decode'],
                       '4096': ['uncached first token', 'decode']}, 'pilot decision')


def verify():
    meta = {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == set(PINS), 'evidence scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    missed = pilot()
    decision(missed)
    check_layout(coordinates())
    check_code(read('kvstride-code'), read('qsaheads-code'))
    print('35B eight-head QSA pilot verified, no adoption', missed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--inspect', nargs=2, type=Path, metavar=('CONTROL', 'CANDIDATE'))
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.inspect:
        for label, path in zip(('kvstride', 'qsaheads'), args.inspect, strict=True):
            require(inspect(path) == read(label + '-code'), 'static code report')
        print('both CUDA programs match the recorded disassembly')
