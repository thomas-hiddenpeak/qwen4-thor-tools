"""Replay the fixed-channel prefill pilot with the ordinary kv-stride control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-kv-stride-20261231'
PREV = runpy.run_path(str(CONTROL / 'verify.py'))
CHECK, Q, B, TILES, STORE, SHADOW, ROOT = (
    PREV[k] for k in ('CHECK', 'Q', 'B', 'TILES', 'STORE', 'SHADOW', 'ROOT'))
require = CHECK.require
BASE = '372c423307cb360d481d4b355c3047b0a471ac10'
CANDIDATE = ('cbfbdaf41f56b2d49a180773c72d9367eb37bbf3',
             '1d08460971c162ce00dd15552166d640189e4b99',
             '8192f6a0f868b613483eb5e8446574c1b45b0509e8e8509f497e79b31913e786')
CHECK.HERE = HERE
CHECK.PROGRAMS['slab'] = CANDIDATE
PROJECTION = 'src/model/ordered_projection.cu'
REVISIONS = {
    PREV['CANDIDATE'][0]: '152b03864b54de0872e769126c260fc0cf919323521c5463308a85a515dc9efb',
    BASE: '152b03864b54de0872e769126c260fc0cf919323521c5463308a85a515dc9efb',
    CANDIDATE[0]: '71864c1b1a0e2bab1244d124e3a215ce57e2013aa69c9bd0177969a659ee9a77',
}
PINS = {
    'kvstride-code.json': '4af013f39b906646c799803ce10eef863d22855278ed625cfdcfb75791e0481d',
    'pilot-slab-lease.json': 'dd759a73dc97d55ea17de583aed9f55ede9d97a0bc6f8e5da55aa7f9ec1e2799',
    'pilot-slab-modes.json': 'c7c9c2a8068acf9e6844fbfd93e9560b897c1a8ff0d9bcde472812746e8d0586',
    'pilot-slab-queries.jsonl': 'ead8e986a214c981463d2b8ecb68c9646586c0e39d1b4f81e728ebf757014837',
    'pilot-slab-result.json': 'f31429f5bbb4cb31da4305240b5fe3a4dadb728bae6fa1ca2f61180dc5681da8',
    'pilot-slab-window.json': 'd04083f0d07b50067d71631f998025e038d53a079d52d8eac7a73a78ee969bc8',
    'pilot-slab.json': '77f5390067413cc940ba0d823b36106a908c3490ca5de6793edbe1ad1351e0df',
    'slab-code.json': '77ae410d9f1e8dc26e9ac34aee61fe4407e07aacbb60bb311152a7f7998a65d1',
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
        require(sha256(git('show', ref + ':' + PROJECTION)).hexdigest() == digest,
                'ordered projection identity')
    prior = git('diff', '--name-only', PREV['CANDIDATE'][0], BASE, *domain)
    require(prior.decode().splitlines() == [
        'cmake/ChatProtocolIdentity.cmake', 'src/server/chat_generation.cpp',
        'src/server/prefix_readback.h'], 'unexpected control differences')
    files = git('diff', '--name-only', BASE, CANDIDATE[0], *domain)
    require(files.decode().splitlines() == [PROJECTION], 'unexpected runtime change')
    print('control and experimental sources verified')


def pilot():
    tag = 'pilot-slab'
    raw = (CONTROL / 'pilot-kvstride.json').read_bytes()
    require(sha256(raw).hexdigest() ==
            'c6b1af3f4fa04964dac0cf57f0201e6df2f0f0b80ba95d0db9e66d21309dce9f',
            'control HTTP record')
    base = json.loads(raw)
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary('slab', data, info)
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
    # Same cold 1K median, first cold 4K and independent protections as quadstage.
    result = Q['decide'](before, after, [1024, 4096])
    require(result == read(tag + '-result'), 'pilot arithmetic')
    return {n: x['misses'] for n, x in result.items()}


def check_code(report, program, width):
    require(report['program'] == program and set(report['kernels']) == {'0', '1'},
            'kernel coverage')
    for lane, kernel in report['kernels'].items():
        ops = kernel['opcodes']
        require(ops['FFMA'] == 64 * width and ops['LDS.128'] == 4 * width + 4
                and kernel['stack'] == kernel['local'] == 0 and kernel['shared'] == 50176,
                'channel code generation')
        require(ops.get('STG.E.64', 0) == (16 if lane == '1' else 0)
                and ops.get('STG.E.U16', 0) == (64 if lane == '0' else 0),
                'store coverage')


def decision(missed):
    require(missed == {'1024': ['uncached first token'],
                       '4096': ['uncached first token', 'first total']},
            'pilot decision')


def verify():
    meta = {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == set(PINS), 'evidence scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    missed = pilot()
    decision(missed)
    check_code(read('kvstride-code'), PREV['CANDIDATE'][2], 8)
    check_code(read('slab-code'), CANDIDATE[2], 32)
    print('35B ordinary prefill pilot verified, no adoption', missed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--inspect', nargs=2, type=Path, metavar=('CONTROL', 'CANDIDATE'))
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.inspect:
        for label, path in zip(('kvstride', 'slab'), args.inspect, strict=True):
            require(Q['inspect'](path) == read(label + '-code'), 'static code report')
        print('both CUDA programs match the recorded disassembly')
