"""Replay grouped 35B prefix writes and their non-speculative HTTP gates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
NORM = runpy.run_path(str(HERE.parent / 'qwen4-35b-norm-read-20261231/verify.py'))
PRIOR, PREV, CONTROL, CHECK, Q, TILES, STORE, B, SHADOW, ROOT, require = (
    NORM[k] for k in ('PRIOR', 'PREV', 'CONTROL', 'CHECK', 'Q', 'TILES', 'STORE',
                      'B', 'SHADOW', 'ROOT', 'require'))
BASE = '271903db9ec3e406b9f1e9089f3b22a3715f63ec'
CANDIDATE = ('7393bb6d90ddd7776c6a137539d0c7f9761bff76',
             '632d46ce00b0c0ef7bf328cbef0329a45194b965',
             '8983193cd830ae36bdd6e221688afb0b5c800f84c749ae3c750e3a0ac6f70a75')
CHECK.HERE = HERE
CHECK.PROGRAMS['packio'] = CANDIDATE

PINS = {
    'contracts.txt': '8ed8c6033428fd3ddadf3843ae6b580f4745c942ccda5e7ae592be9b005db5d8',
    'control-calls.txt': 'c69352d087c3fbed03bd50e1cc64a66980234ac048fcc144b45a46fc6f1c43f7',
    'control-timing.txt': '29c4ac52d1d025cf5cb42597b193aaafe94b7c654d45a8dd87f7fe90746b3748',
    'grouped-calls.txt': 'cdd6c49bf68844fcda9e291c34112b7f80d14832e0f6ed5d4989cf93fc969124',
    'grouped-timing.txt': '2ef0608fe92f07661ce6eafc5d2cce03fb9020ffc6fd42d790d4d9daef376bf7',
    'pilot-packio-lease.json': '4f4a1d862e0c507aba0a9ecbd0a81d92cd2bf0718f8373c6cc1c9ac8d2e00e44',
    'pilot-packio-modes.json': '704b11de30b63042962a2b34e89cf9fd8e0fbf1658fe5903a6ee0abfdde7ca58',
    'pilot-packio-queries.jsonl': '23a3ce4a0efa29fcae7e9029b4486b0b2c1f3a357ede93d533999097027e5578',
    'pilot-packio-result.json': '03b2ef40218974cfd2ede8dbd38d127edacd61ec7e791fc590bd33cd64f9c183',
    'pilot-packio-window.json': 'c2d759d0fd42dc6da76c3599deebcfe06c9d179743d6e609dd293ae8386091ed',
    'pilot-packio.json': 'ea47d04a9d07aeb2525ec3c535f676096aee2a73153bade65de1bee272b0262c',
    'probe.txt': '9b5c6f64167269462bab0095d4dd5c631437a37087b9f7d11dee32681892ee04',
    'short-group.cpp.in': 'ce2043d640bc932703d7439e9de7bae9d1bdb1e00940373b7776a703b24a4e0b',
    'short.txt': '666b0720f9e226a8b8037bdc42e890cc6ebb37770dec9fbb7a5539c4899f320e',
    'worker.cpp.in': '37d47b88822c2d18f502bc81e6ff66dd532b83175405a22451f1100979affd89',
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def layout(prefix):
    """Walk logical ranges in TargetSessionStateRanges order, including padding."""
    require(type(prefix) is int and 4 <= prefix <= 262144, 'prefix range')
    sizes = []
    for layer in range(40):
        if layer % 4 == 3:
            sizes.extend([prefix * 2048, prefix * 256, (prefix // 4) * 256])
        else:
            sizes.extend([32 * 128 * 128 * 4, 8192 * 3 * 2])
        if layer == 1:
            sizes.append(8192 * 3 * 3 * 2)
    sizes.extend([prefix * 4] * 3)
    batches = []
    limit = 8 << 20
    for size in sizes:
        for start in range(0, size, limit):
            aligned = ((min(limit, size - start) + 4095) // 4096) * 4096
            if not batches or len(batches[-1]) == 16 or sum(batches[-1]) + aligned > limit:
                batches.append([])
            batches[-1].append(aligned)
    parts = [x for b in batches for x in b]
    require(sum(parts) == TILES['RULES']['aligned_bytes'](prefix), 'original byte count')
    return batches


def groups(prefix):
    batches = layout(prefix)
    parts = [x for b in batches for x in b]
    return len(parts), len(batches), sum(parts), sum(1 + (x >= 1 << 20) for x in parts)


def check_groups(info, rows, prefix):
    blocks, writes, total, hashes = groups(prefix)
    expected = (f'[prefix-group] blocks={blocks} writes={writes} '
                f'bytes={total} hashes={hashes}')
    require(info['groups'] == [expected], 'grouped writes')
    saves = [e for r in rows for e in r['cache'] if e['event'] == 'save']
    require(len(saves) == 1 and saves[0]['prefix'] == prefix and
            saves[0]['disk_bytes'] >= total, 'saved prefix')


def pilot():
    prefix = 'pilot-'
    tag = prefix + 'packio'
    tiers = [1024, 4096]
    count = 3 * len(tiers)
    raw = (CONTROL / (prefix + 'kvstride.json')).read_bytes()
    require(sha256(raw).hexdigest() == PREV['PINS'][prefix + 'kvstride.json'],
            'control HTTP record')
    base = json.loads(raw)
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary('packio', data, info)
    require(not info['early'] and not info['layer_save'] and 'gdn_storage' not in info,
            'unexpected storage path')
    before, after = base['rows'], data['rows']
    STORE['paired_ids'](before, after, set(), count)
    STORE['record_ids'](after, set(), count)
    SHADOW['check_views'](info['views'], count)
    Q['cache_window'](after)
    TILES['check_streams'](after)
    TILES['check_plan'](data, base, False)
    check_groups(info, after, 4074)
    CHECK.RUN.OLD['cleanup'](data)
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'] == base['reservation'] and
            data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rec, port = CHECK.exclusive(tag, 520, [(info['server_pid'], after)], 0)
    expected = TILES['pilot_command'](tag)
    expected[-2] = f'{ROOT}/kvstride/.q4t-work/{prefix}kvstride/http/results.json'
    argv = list(base['server']['argv'])
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'HTTP invocation')
    result = PREV['decide'](before, after, tiers)
    require(result == read(tag + '-result'), 'pilot arithmetic')
    return PRIOR['misses'](result, True)


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    NORM['check_sources'](engine)
    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify', 'tests']
    revision = CANDIDATE[0]
    require(git('rev-parse', revision + '^').decode().strip() == BASE, 'source parent')
    require(not git('diff', '--name-only', NORM['BASE'], BASE, *domain), 'control drift')
    changed = {
        'include/q4t/server/cache_io.h':
            'e9c6372c69145a3f8e3a45433d777cd8ba3db93d8db3b441f0c262540bc326a7',
        'src/server/cache_io.cpp':
            '0df2b40d90abd70b89616f0525d6faff67eb0d335db9f1d51bdc2b78fd30b0b7',
        'src/server/session_cache.cpp':
            'c5a5a3850c0b5c50429758abdf14385c420915adc97929c9e2a4ef75ea1371e6',
        'tests/server_session_isolation_test.cpp':
            '0dff404a3b45061fb23316aa34443bf5e6dd46216d523bbca7f1257cdbc93611',
    }
    require(git('diff', '--name-only', NORM['CANDIDATE'][0], revision, *domain)
            .decode().splitlines() == sorted(changed), 'grouped change scope')
    for name, digest in changed.items():
        require(sha256(git('show', revision + ':' + name)).hexdigest() == digest, name)
    print('grouped source and cache tests verified')


def fields(text):
    return dict(item.split('=', 1) for item in text.split())


def worker(calls, timing, grouped):
    """Check every fixture syscall against the canonical, padded byte stream."""
    header, *lines = calls.splitlines()
    stats = {k: int(v) for k, v in fields(header).items()}
    batches = layout(4074)
    sizes = [sum(batch) for batch in batches] if grouped else [x for b in batches for x in b]
    require(len(sizes) == len(lines) == stats['calls'] and
            stats['span'] == sum(sizes) == 161087488 and
            stats['allocated'] == 161091584 and stats['extents'] > 0, 'worker file')
    pos, values = 0, {}
    for size, line in zip(sizes, lines, strict=True):
        start, length, wall, cpu = map(int, line.split())
        require(start == pos and length == size and wall > 0 and cpu > 0, 'write boundary')
        values[start, length] = wall, cpu
        pos += length
    events = timing.splitlines()
    if grouped:
        require(events.pop(0) == '[prefix-group] blocks=94 writes=21 bytes=161087488 hashes=134',
                'fixture grouping')
    require(len(events) == 2 and events[0].startswith('[session-save-timing] ') and
            events[1] == 'fixture 4074 ranges 94 digests 134 restore exact', 'fixture restore')
    meta = fields(events[0].split(' ', 1)[1])
    require(meta['request'] == 'fixture' and meta['pool'] == 'shared' and
            meta['valid'] == meta['success'] == '1' and int(meta['data_bytes']) == 161056504 and
            int(meta['disk_bytes']) == int(meta['file_span']) == pos and
            int(meta['allocated_bytes']) == stats['allocated'] and int(meta['copy_api_calls']) == 94 and
            int(meta['in_write_sha256_calls']) == int(meta['pwrite_calls']) == len(lines),
            'worker accounting')
    wall = sum(x[0] for x in values.values()) / 1e6
    cpu = sum(x[1] for x in values.values()) / 1e6
    require(0 < wall <= float(meta['pwrite_ms']) <= float(meta['wall_ms']) and
            0 < float(meta['in_write_sha256_ms']) <= float(meta['pwrite_ms']), 'overlap window')
    return values, wall, cpu


def host():
    def text(name):
        return (HERE / (name + '.txt')).read_text()

    datasets = []
    for name in ('control', 'grouped'):
        data, wall, cpu = worker(text(name + '-calls'), text(name + '-timing'), name == 'grouped')
        datasets.append(data)
        print(name, 'worker pwrite ms', wall, 'thread CPU ms', cpu)
    common = datasets[0].keys() & datasets[1].keys()
    require(len(common) == 10 and all(n == 8343552 for _, n in common), 'common writes')
    for data in datasets:
        print('common medians ms', [median(data[k][i] for k in common) / 1e6 for i in range(2)])
    tests = text('contracts').splitlines()
    require(tests.count('[prefix-group] blocks=20 writes=4 bytes=16846848 hashes=23') == 2 and
            '[PASS] target_prefix_groups_preserve_offsets_and_original_checksums' in tests and
            '[PASS] target_prefix_group_failure_never_publishes_a_partial_write' in tests and
            tests[-1] == '35 tests, 35 passed, 0 failed, 0 skipped', 'storage contracts')
    short = text('short').splitlines()
    require(short.count('worker_short_count requested=8388608 returned=4194304 file_size=4194304') == 2
            and short[-1] == '2 tests, 2 passed, 0 failed, 0 skipped', 'real short counts')
    require(text('probe').splitlines()[-2:] == [
        'PASS canonical offsets, split checks, mutable tail, exact restore',
        'PASS 10 unpublished, mismatched, cancelled and failed writes'], 'staged writes')


def decision(missed):
    require(missed == {'1024': [], '4096': ['uncached first token', 'first total',
                                            'individual total']}, 'unexpected decision')


def verify():
    meta = {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == set(PINS), 'record set')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    missed = pilot()
    decision(missed)
    host()
    print('ordinary pilot rejected', missed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    opts = parser.parse_args()
    verify()
    if opts.check_sources:
        check_sources(opts.check_sources)
