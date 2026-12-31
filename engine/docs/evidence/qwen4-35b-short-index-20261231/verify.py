"""Verify ordinary short index scoring on the 35B pilot, including dense tails."""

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
BASE = '5f629e24a81e8dc92f19987edb5724f27c9198b9'
CANDIDATE = ('5c74b8b5825591deb3cabc655a25d7d52ee77623',
             '65c366ef35104afef2846490b993f3030425975a',
             '2666e7779b3320cd1e55b2529274605b616aefd52809628c2d8a70a9e66848b8')
CHECK.HERE = HERE
CHECK.PROGRAMS['idx35'] = CANDIDATE
SOURCES = {
    'include/q4t/model/indexer_decode.h': 'ebc4c7cb159dc9e67bfe650279314f8520919f74240fa30ae0ad6b25c3c860b3',
    'src/model/full_attention.cu': 'ff8760f95d9cfc1b2d13bace2ad9f83c92b77dacaab13e29094b66f6110ebe30',
    'src/model/indexer_decode.cu': '8dd79464d225a434c3740fe101450223ed7de9b5dd5a6b12df857699111a8faf',
}
PINS = {
    'pilot-idx35-lease.json': '8adb6d8f94d37c4a1c522225b1a071aa65a43b6b69c7e0e7ec756e777b9394a7',
    'pilot-idx35-modes.json': 'cc215d619e33fa2f3802a1b41be8007dc4dcc28722ea08ab9f7553203e0e0f8a',
    'pilot-idx35-queries.jsonl': 'a25d4a73e0772a46d5734b77b471222d708ba8d646359556a42f986805575899',
    'pilot-idx35-result.json': 'f6692c4c0b65094d3879266f56dd05e6a1cff4596c14d7eb2fc442f461fa4d75',
    'pilot-idx35-window.json': 'e38fa0332b2c99d4dec6308edea26db5f6f30e428bc32163719a38596b7143ca',
    'pilot-idx35.json': '3370af42907b7511009ea35671685518b73eeab2e596a10a8d06efde513fb568',
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])
    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', CANDIDATE[0] + '^').decode().strip() == BASE,
            'candidate parent')
    for file, digest in SOURCES.items():
        require(sha256(git('show', CANDIDATE[0] + ':' + file)).hexdigest() == digest,
                'index scoring source')
    prior = git('diff', '--name-only', PREV['CANDIDATE'][0], BASE, *domain)
    require(prior.decode().splitlines() == [
        'cmake/ChatProtocolIdentity.cmake', 'src/server/chat_generation.cpp',
        'src/server/prefix_readback.h'], 'unexpected control differences')
    files = git('diff', '--name-only', BASE, CANDIDATE[0], *domain)
    require(files.decode().splitlines() == sorted(SOURCES), 'unexpected runtime change')
    print('control and experimental sources verified')


def pilot():
    tag = 'pilot-idx35'
    raw = (CONTROL / 'pilot-kvstride.json').read_bytes()
    require(sha256(raw).hexdigest() ==
            'c6b1af3f4fa04964dac0cf57f0201e6df2f0f0b80ba95d0db9e66d21309dce9f',
            'control HTTP record')
    base = json.loads(raw)
    history = (CONTROL / 'pilot-kvstride-modes.json').read_bytes()
    require(sha256(history).hexdigest() ==
            'c3d2f17b7016140cdcf227ec974d1a9b8b7f0d6f5e40eb192122fd1039ced4a2',
            'control identity')
    previous = json.loads(history)
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary('idx35', data, info)
    require((previous['source'], base['workspace'], base['binary']) == PREV['CANDIDATE']
            and previous['workspace'] == base['workspace']
            and previous['server_log_sha256'] == base['server_log_sha256']
            and previous['lines'] == info['lines'], 'ordinary matched control')
    require(not info['early'] and not info['layer_save'] and 'gdn_storage' not in info,
            'unexpected storage path')
    before, after = base['rows'], data['rows']
    for left, right in zip(before, after, strict=True):
        require(all(left[k] == right[k] for k in ('length', 'actual_input', 'actual_output',
                                                 'prompt_sha256', 'output_sha256', 'finish')),
                'input, text or termination')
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


def classify(position):
    # The implementation bounds the group count. The final three
    # positions after an exact multiple of four stay in the same branch.
    if type(position) is not int or position < 0:
        raise ValueError('invalid logical position')
    groups = (position + 1) // 4
    if groups <= 512:
        return 'all'
    if groups <= 2048:
        return 'ranked'
    return 'long'


def output_lanes():
    for block in range(128):
        for lane in range(64):
            group = (block * 64 + lane) // 4
            yield group, lane % 4, block, lane


def check_lanes(mapping):
    lanes = list(mapping)
    require(len(lanes) == 8192, 'lane count')
    for index, (group, head, block, lane) in enumerate(lanes):
        first = group * 4
        require(all(type(v) is int for v in (group, head, lane, block))
                and first + head == index and 0 <= head < 4
                and 64 * block + lane == index and 0 <= lane < 64
                and (lane // 32) == (lane - head) // 32
                and lane % 4 == head, 'head, slot or warp')
        if head == 0:
            require([src[1] for src in lanes[first:first + 4]] == list(range(4)),
                    'FP32 add order')


def score_slots(groups):
    require(type(groups) is int and 512 < groups <= 2048, 'scored group count')
    return [(group, group < groups) for group, head, _, _ in output_lanes() if head == 0]


def selected_slots(position, ranked):
    # The selector preserves sorted block order and the incomplete tail.
    kind = classify(position)
    groups, tail = divmod(position + 1, 4)
    if kind == 'all':
        return list(range(position + 1))
    require(kind == 'ranked' and len(ranked) == len(set(ranked)) == 512
            and all(type(i) is int and 0 <= i < groups for i in ranked), 'ranked groups')
    return ([4 * i + d for i in ranked for d in range(4)]
            + list(range(groups * 4, groups * 4 + tail)))


def check_boundary():
    check_lanes(output_lanes())
    for position in range(8196):
        expected = 'all' if position < 2051 else 'ranked' if position < 8195 else 'long'
        require(classify(position) == expected, 'dense, sparse or long context')
    for groups in (0, 1, 511, 512, 513, 1024, 2047, 2048):
        for tail in range(4):
            length = 4 * groups + tail
            if not length:
                continue
            if groups <= 512:
                require(selected_slots(length - 1, None) == list(range(length)),
                        'dense must not consume scores')
                continue
            ranked = list(reversed(range(groups - 512, groups)))
            scores = score_slots(groups)
            require([g for g, valid in scores if valid] == list(range(groups))
                    and [g for g, valid in scores if not valid] == list(range(groups, 2048)),
                    'visible and masked output slots')
            slots = selected_slots(length - 1, ranked)
            require(len(slots) == len(set(slots)) == 2048 + tail
                    and slots[2048:] == list(range(4 * groups, length))
                    and [slot // 4 for slot in slots[:2048:4]] == ranked
                    and min(slots) >= 0 and max(slots) < length, 'ranked order or tail')


def timeline():
    raw = (HERE.parent / 'qwen4-35b-decode-timeline-20261231/trace.json').read_bytes()
    require(sha256(raw).hexdigest() ==
            'dc5492485c91a5e3a527e1790a24b87027c3ae3c2bc022433dd899fac0894081',
            'prior ordinary decode trace')
    data = json.loads(raw)
    count, ns = data['groups']['steady']['IndexerDecodeLogitsKernel']
    require((count, ns) == (2250, 207125376) and len(data['windows']) == 256,
            'steady score activity')
    print('prior instrumented 4K ms/step', ns / 225e6)


def verify():
    meta = {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == set(PINS), 'evidence scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    timeline()
    check_boundary()
    observed = pilot()
    require(observed == {'1024': [], '4096': ['uncached first token', 'first total']}, 'pilot decision')
    print('short index HTTP pilot, missed gates', observed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
