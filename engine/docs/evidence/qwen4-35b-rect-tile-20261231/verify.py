"""Replay the 8 x 16 ordered prefill pilot with the ordinary kv-stride control."""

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
BASE = '4da3aee36b21d32e6254eb2f75422f1f390f6b9d'
CANDIDATE = ('54d1f2d09a6c92151dc8484b075ff6a216383ba5',
             '61ea355b612d1f356e64d24e23e32dabacf35211',
             'e2d11468040849362c2c54eb8ede7d267e38600aed8682e4d3d691bb2a732d40')
CHECK.HERE = HERE
CHECK.PROGRAMS['rect'] = CANDIDATE
PROJECTION = 'src/model/ordered_projection.cu'
REVISIONS = {
    PREV['CANDIDATE'][0]: '152b03864b54de0872e769126c260fc0cf919323521c5463308a85a515dc9efb',
    BASE: '152b03864b54de0872e769126c260fc0cf919323521c5463308a85a515dc9efb',
    CANDIDATE[0]: '657b03ca7f41fb153119caf5b7e7440482094aa2867a45299ac825408752a3ed',
}
PINS = {
    'kvstride-code.json': '4af013f39b906646c799803ce10eef863d22855278ed625cfdcfb75791e0481d',
    'pilot-rect-lease.json': 'eaeb5dfbca521240b0663d5207c2d1af188e2f613804df4332be06ac4f22bd9d',
    'pilot-rect-modes.json': '1407fdd65d3a63e045501cd4465307d2586014d8bf481324d620f59a4504dd03',
    'pilot-rect-queries.jsonl': '30c10271e6bfb94c9bdc7448c175ceac9459e7caca1309c6a3cce14abbdd412c',
    'pilot-rect-result.json': 'd2b57ef3e03c57b3def443e8703dc650265ea72ed77bd32b20a8c56da125470f',
    'pilot-rect-window.json': '50b019d82f727356c4448d9437503a726fede900cb7c9293083696481a92f5cc',
    'pilot-rect.json': '3b94e6a12c945ee7c98862d7b5d339679e3ab6f310f9b72ed796f3870730d4e0',
    'rect-code.json': '942ea8424be27c8a5a64e99326cb670727383a767c60e07a10d08edaaeee6299',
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
    tag = 'pilot-rect'
    raw = (CONTROL / 'pilot-kvstride.json').read_bytes()
    require(sha256(raw).hexdigest() ==
            'c6b1af3f4fa04964dac0cf57f0201e6df2f0f0b80ba95d0db9e66d21309dce9f',
            'control HTTP record')
    base = json.loads(raw)
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary('rect', data, info)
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


def tile_mapping(load_step=32, column_step=8):
    """Check the index arithmetic separately from the measured device code."""
    staged = {}
    written = set()
    for tid in range(128):
        group = tid % 4
        for load in range(4):
            row = tid // 4 + load * load_step
            require(0 <= row < 128, 'input source range')
            for k in range(8):
                p = group * 8 + k
                slot = (p, (row // 4) ^ (2 * group), row % 4)
                require(slot not in staged, 'overlapping input copies')
                staged[slot] = row
    for tid in range(128):
        y, x = divmod(tid, 8)
        rows = [4 * y + i % 4 + 64 * (i // 4) for i in range(8)]
        columns = [4 * x + j % 4 + 32 * (j // 4) for j in range(16)]
        for p in range(32):
            for lane, step, indices in ((y, 16, rows), (x, column_step, columns)):
                for index, expected in enumerate(indices):
                    quad = (lane + step * (index // 4)) ^ (2 * (p // 8))
                    require(staged.get((p, quad, index % 4)) == expected, 'operand mismatch')
        for r in rows:
            for j, c in enumerate(columns):
                require(0 <= r < 128 and 0 <= c < 128 and (r, c) not in written,
                        'overlapping or out-of-range output')
                require(c % 4 == j % 4, 'misaligned output group')
                written.add((r, c))
    require(len(staged) == 128 * 32 and len(written) == 128 * 128, 'tile coverage')
    for valid in range(1, 129):
        # A source outside the last partial tile aliases its first valid row.
        sources = {r if r < valid else 0 for r in staged.values()}
        require(sources == set(range(valid)) and
                sum(r < valid for r, _ in written) == valid * 128, 'tail coverage')
    return len(staged), len(written)


def check_code(report, program, columns):
    require(report['program'] == program and set(report['kernels']) == {'0', '1'},
            'kernel coverage')
    require(columns in (8, 16), 'thread columns')
    for lane, kernel in report['kernels'].items():
        ops = kernel['opcodes']
        expected_registers = 220 if columns == 16 else (127 if lane == '1' else 128)
        require(ops['FFMA'] == 64 * columns and ops['LDS.128'] == {8: 36, 16: 56}[columns]
                and ops['LDGSTS.E.BYPASS.128'] == columns and ops['STS'] == 4 * columns
                and kernel['stack'] == kernel['local'] == 0 and kernel['shared'] == 50176
                and kernel['registers'] == expected_registers, 'tile code generation')
        require(ops.get('STG.E.64', 0) == (2 * columns if lane == '1' else 0)
                and ops.get('STG.E.U16', 0) == (8 * columns if lane == '0' else 0),
                'store coverage')


def decision(missed):
    require(missed == {'1024': ['uncached first token', 'first total', 'median total'],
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
    check_code(read('rect-code'), CANDIDATE[2], 16)
    print('staged inputs per matrix and independent outputs', tile_mapping())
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
        for label, path in zip(('kvstride', 'rect'), args.inspect, strict=True):
            require(Q['inspect'](path) == read(label + '-code'), 'static code report')
        print('both CUDA programs match the recorded disassembly')
