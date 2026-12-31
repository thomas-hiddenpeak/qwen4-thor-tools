"""Replay 35B prefix transfers at layer boundaries and their non-speculative HTTP gates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
NORM = runpy.run_path(str(HERE.parent / 'qwen4-35b-norm-read-20261231/verify.py'))
PRIOR, PREV, CONTROL, CHECK, Q, TILES, STORE, B, SHADOW, ROOT, require = (
    NORM[k] for k in ('PRIOR', 'PREV', 'CONTROL', 'CHECK', 'Q', 'TILES', 'STORE',
                      'B', 'SHADOW', 'ROOT', 'require'))
BASE = 'bb854877ae3700a4f798589aadffe718321580d2'
CANDIDATE = ('f558bf0355a86b209e913c4bd68845a1238a2637',
             '6ea24751591c38ac988736c23b99b92ac6c05ff8',
             'a5a9870d14f682200202ed458b33d869d51401a56f9753c88097ee830e5e064d')
LATER = ('29dde2e1b0b790b6f76f4d9021e6a4d0b6224800',
         'b56574869665c18ad214d3f423727bdbfeae3b2e',
         '5f8be1d1d5acd0354135d4a8a28bc7eb1fbc228187e13e9c8522ab58f73b4b3b')
CHECK.HERE = HERE
CHECK.PROGRAMS['latewave'] = LATER
CHECK.PROGRAMS['waves'] = CANDIDATE

PINS = {
    'cold-latewave-lease.json':
        '0342fb77ef1ca4f1b4d3f9a2dc087ba0c10ac780894f651f1ef12b124cc690c8',
    'cold-latewave-modes.json':
        '5a310c48f7a87d6ee15567ad8c051595a4e4429c49c3b929880ac53478d1fbd5',
    'cold-latewave-queries.jsonl':
        '3b53a4865d0bca64a481f0fa8d20250ba04ffc655f2529b8c6d1ec4ac36f8c6a',
    'cold-latewave-result.json':
        '227857cfd979462c1af50afe71eb00f5825552d21b9bfbea28639eeea5057960',
    'cold-latewave-window.json':
        'dde269e62fd74eecfe520e5ccac0d28a05d2f962e7798daf12b975404056a501',
    'cold-latewave.json':
        '287cb6a63373f87f082d37213c2fc880ca1352828cc4e2c99eb3b60705a6db47',
    'cold-waves-lease.json':
        'd49b813a15ef8f5b65dde85c273b9d9e1cd769771ddfa75a0bd425775485c678',
    'cold-waves-modes.json':
        '2959f6c0d76b5a6ca7cf1faf8c741243c768f2e39b60b842ca2edd89e560b781',
    'cold-waves-queries.jsonl':
        'c8c43eedb01d7fbfdbb3a718d7d246a9bd6f0d808f12d47cda45402c80acfe8f',
    'cold-waves-result.json':
        '7084f96e5237ba7b3ac769134f279624cfc318bf91593efde7be3bc6c2beab13',
    'cold-waves-window.json':
        '3c6b18705a7069d79c604e83a15b2189251fc546dd046429311d79ebd32ba676',
    'cold-waves.json':
        '2dd37c6b82b1241161461dd7f021fb494c21c89af77a5200663a841c813f278a',
    'continuation-first.txt':
        '5835ecd7b7bb94a824a959170ab4e21b6cd4ef5c5ce1c7b2151a05ea056bd813',
    'continuation.cpp.in':
        'fff9f1c3750245f7ff00fddeabd2dabdcdbbe340b7c3c2901c4803d98155ac44',
    'continuation.txt':
        'fa8890ae63dd8ccd9ec773786de9b0f5ceb7e3e0fb88f3bfbf8d035f9ad860ad',
    'contracts.txt':
        '207245865012b2796f43602a44684594bd8446afb2e437d4c138086f4378ac3f',
    'events-first.txt':
        'facae2b7054da5d40287342af72317c191c11710f1c17b77f799d0a983c85fe4',
    'events.cpp.in':
        '272cf96e6f1404170ba2799545a7925111e8d54701d4e2cd9eaf80a3aa8daf15',
    'events.txt':
        'eb55d7a37dced53bcc0c8336a8e82bb2da0f4f159deae18b58bdd789cb0c5f91',
    'pilot-waves-lease.json':
        'e6d8dddb35e582d0cbeeceb4f5a4c5c4ddc90d34b8c76134419c68b5978a96ac',
    'pilot-waves-modes.json':
        '376d89739582ecd598134bf80aa248e6a5735d5dd9901062ea0c03a68ba2d72c',
    'pilot-waves-queries.jsonl':
        '643f1a336074ca43acd6383acab2eb7bc40b7f2e994d49169666bb0dfd85fedb',
    'pilot-waves-result.json':
        '7bb8fd58d46c8106d12f7fd47db985aa3e72bd72fe1e5058f998e32e0b301395',
    'pilot-waves-window.json':
        '309b8711629c692af4de2af3210216cf66e39153b95ba85d4f194e0646b40f31',
    'pilot-waves.json':
        'abead7ab922c0be135012c81586ea8570659f4624ecd296360876d803c6141cf',
    'probe.txt':
        '2ed6807b6ced041f49a77dd58674e152533f4d3291b5d031be47eba2261b0762',
    'stream.txt':
        '702c29dc7503b40eec9dd1795698c9d7bfe487358d70a6b1f6fc3aca3a2c13cb',
}
FIRST_FILES = {
    'cmake/ChatProtocolIdentity.cmake':
        '221c44b734b74520c7c75890d71721f18fdc7abb7674c6bf2099980ad30d852d',
    'include/q4t/model/model.h':
        'c693dfc97bd3403a7488ca882c7783e4dbecd14e761f4c6c7ee6d2f99a616b62',
    'include/q4t/server/session_cache.h':
        'e517f58404d929288a29c3ee9b5e37081a385b6d1d7160b20c0f92e14b97277c',
    'include/q4t/server/session_state.h':
        '564ded350f9ffbc85294f78f7ced4e28e8c1c315004276ae1d582a1227a80b66',
    'src/model/model.cu':
        'fcabfc9c3fb2e27c082b366a31a203b0cb43608944530fba9e3fd6c4241d123d',
    'src/server/chat_generation.cpp':
        'cff15b253a81e1a3fdeb46f5ebbc2bc07c35cfbff05d5fbd90ac7aba7806d6d4',
    'src/server/prefix_checkpoints.h':
        '7e6e60b5ff23ed029a274636561cdc407f2366216d9997ebdb89206b7705896e',
    'src/server/prefix_readback.h':
        '9b01bb2da8b3f9c883bd61b75ec7c5e60fdbb08dbbb48aa0c0233dda74f79eaf',
    'src/server/session_cache.cpp':
        'bb1e6b15d4997991797c1a150bafd1e00ff60838e3c22b6307b6d11cdfd2733f',
    'src/server/session_state.cpp':
        'cd6abb4c7b0c8e91a5eef68860da31bfaa6829ed9e95b93ecc7b3333babc9ebf',
}
LATER_FILES = {
    'src/model/model.cu':
        '65af6ffa91e0260ed00ab0513dd56040d6b95745958b8a62d83addf5c76d42bd',
    'src/server/chat_generation.cpp':
        '2a523abe903e066c0c4a78942fcda7ae6b012f92736b5fd12224ecfc55a8eb7b',
    'src/server/prefix_checkpoints.h':
        '810549cc2f272dfe1c37d5223adf9163e19b1d62f5e87ff853e286050654ecc4',
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def checkpoint(info, request, save, later):
    prefix = request['actual_input'] - 1
    require(prefix in (4074, 45049), 'pilot shape')
    total = TILES['RULES']['aligned_bytes'](prefix)
    require(save['prefix'] == prefix and save['disk_bytes'] >= total and
            save['error'] == 'none', 'saved prefix')
    if not later and prefix == 45049:
        require(info['waves'] == [], 'unexpected continuation')
        return
    require(len(info['waves']) == 1, 'one cold transfer')
    first = 12 if prefix == 4074 else 24
    producer = rf'first_layer={first} producer_ms=(?P<producer>\d+\.\d{{3}}) ' if later else ''
    event = re.fullmatch(
        rf'\[prefix-waves\] request=(?P<id>\S+) prefix={prefix} events=5 ' + producer +
        r'early_bytes=(?P<early>\d+) disk_bytes=(?P<total>\d+) wait_ms=(?P<wait>\d+\.\d{3}) '
        r'committed=1 saved=1', info['waves'][0])
    early = (30 * (32 * 128 * 128 * 4 + 8192 * 3 * 2) + 8192 * 3 * 3 * 2 +
             9 * (prefix * 2048 + prefix * 256 + (prefix // 4) * 256))
    require(event and event['id'] == request['response_id'] and
            int(event['early']) == early and int(event['total']) == total and
            0 <= float(event['wait']) <= save['ms'], 'checkpoint identity, coverage or time')
    ready = float(event['producer']) if later else 0
    require(0 <= ready and ready + save['ms'] <= 1000 * request['ttft'] + 0.002,
            'producer and save within cold wait')


def pilot(variant, ids, previous, cold=False):
    prefix = 'cold-' if cold else 'pilot-'
    tag = prefix + variant
    tiers = [45056] if cold else [1024, 4096]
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
    TILES['check_plan'](data, base, cold)
    saved = [(row, e) for row in after for e in row['cache'] if e['event'] == 'save']
    require(len(saved) == 1 and saved[0][0] is after[0 if cold else 3], 'single cold save')
    checkpoint(info, *saved[0], variant == 'latewave')
    CHECK.RUN.OLD['cleanup'](data)
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'] == base['reservation'] and
            data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rec, port = CHECK.exclusive(tag, 320 if cold else 520, [(info['server_pid'], after)], previous)
    expected = TILES['pilot_command'](tag)
    expected[-2] = f'{ROOT}/kvstride/.q4t-work/{prefix}kvstride/http/results.json'
    argv = list(base['server']['argv'])
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'HTTP invocation')
    result = PREV['decide'](before, after, tiers)
    require(result == read(tag + '-result'), 'pilot arithmetic')
    return PRIOR['misses'](result, not cold), rec['finished']['monotonic']


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    NORM['check_sources'](engine)
    require(git('rev-parse', CANDIDATE[0] + '^').decode().strip() == BASE and
            git('rev-parse', LATER[0] + '^').decode().strip() == CANDIDATE[0],
            'research parents')
    scope = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify', 'tests']
    require(not git('diff', '--name-only', NORM['BASE'], BASE, *scope), 'control drift')
    for before, after, expected in [(NORM['CANDIDATE'][0], CANDIDATE[0], FIRST_FILES),
                                    (CANDIDATE[0], LATER[0], LATER_FILES)]:
        require(git('diff', '--name-only', before, after, *scope).decode().splitlines()
                == sorted(expected), 'layer transfer source scope')
        for filename, identity in expected.items():
            require(sha256(git('show', after + ':' + filename)).hexdigest() == identity, filename)
    print('both producer and transfer sources verified')


def host():
    def lines(name):
        return (HERE / (name + '.txt')).read_text().splitlines()

    tests = lines('contracts')
    require(tests[-1] == '33 tests, 33 passed, 0 failed, 0 skipped' and
            len({t for t in tests if t.startswith('[PASS] ')}) == 33, 'cache tests')
    require(lines('stream') == ['PASS 16 cases: 2 optional refusals, 13 fatal, 1 normal'],
            'copy stream failures')
    require(lines('probe')[-2:] == [
        'PASS canonical offsets, split checks, mutable tail, exact restore',
        'PASS 10 unpublished, mismatched, cancelled and failed writes'], 'staged writes')
    require(lines('events-first') == ['line 119, cache.Open(".", 1, 64 << 20, false, false, true)'],
            'first fixture failure')
    events = ['PASS 5 optional refusals and 6 genuine device errors',
              'PASS 5 ordered barriers, 88 early ranges, 6 committed, exact restore',
              'PASS abort, commit failure, cancel, wait, copy, free, layout and record faults']
    require(lines('events') == events, 'single chunk event contracts')
    events.insert(1, 'PASS both chunk paths and first producer wait errors')
    require(lines('continuation') == events, 'multi-chunk event contracts')

    require("error: expected ‘}’ at end of input" in (HERE / 'continuation-first.txt').read_text(),
            'initial continuation fixture diagnostic')


def decision(short, cold, continuation):
    require(short == {'1024': [], '4096': []}, 'first chunk short pilot')
    require(cold == {'45056': ['uncached first token']}, 'first chunk cold rejection')
    require(continuation == {'45056': ['save']}, 'continuation storage rejection')


def verify():
    meta = {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == set(PINS), 'record set')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    ids = set()
    short, end = pilot('waves', ids, 0)
    cold, end = pilot('waves', ids, end, True)
    continuation, _ = pilot('latewave', ids, end, True)
    decision(short, cold, continuation)
    host()
    print('ordinary HTTP decisions', short, cold, continuation)
    print('first and subsequent chunk host contracts verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    opts = parser.parse_args()
    verify()
    if opts.check_sources:
        check_sources(opts.check_sources)
