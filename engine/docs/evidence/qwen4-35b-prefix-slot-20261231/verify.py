"""Replay ordinary 35B isolated prefix writes without starting the server."""

import argparse
from hashlib import sha256
import importlib.util
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
BASE = 'c9544b17d7a33283f9cf607602cf9ad9e91ef0dc'
CONTROL = '49eb7eddc12d20b52cd344e58722377826b00fd3ea5e1929496f96726b7a189c'
MANIFEST = 'a8787ccea8c97b5ee6903ff8c93fe403fb4d91da6fe058c32e7554e0de029ad3'
CANDIDATE = ('bc761f9e1e1a3606b17962e9bab274bf0ce65b0c',
             '26e3bf06fa72d49a5dbc79bf720e1c2c82162977',
             'a53d9ef20c64c86de0e1529dd3fb701bf41abb55391108dd75f6581ede3c17e7')


def load_control():
    path = HERE.parent / 'qwen4-35b-live-keys-20261231/verify.py'
    if sha256(path.read_bytes()).hexdigest() != CONTROL:
        raise ValueError('ordinary HTTP rules')
    spec = importlib.util.spec_from_file_location('live_keys', path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api


def check_sources(engine):
    api = load_control()
    api.check_sources(engine)

    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args], text=True).splitlines()

    api.require(git('rev-parse', CANDIDATE[0] + '^') == [BASE], 'candidate base')
    expected = ['include/q4t/server/cache_io.h', 'include/q4t/server/grammar_process.h',
                'src/server/cache_io.cpp', 'src/server/cache_protocol.h',
                'src/server/cache_worker.cpp', 'src/server/chat_generation.cpp',
                'src/server/grammar_process.cpp', 'src/server/session_cache.cpp',
                'tests/server_cache_io_test.cpp']
    api.require(git('diff', '--name-only', api.CORRECTED, CANDIDATE[0], '--', 'src',
                    'include', 'cmake', 'CMakeLists.txt', 'tests', 'tools/verify') == expected,
                'transport source scope')
    api.require(not git('diff', '--name-only', api.BASE, BASE, '--', 'src', 'include',
                        'cmake', 'CMakeLists.txt', 'tests', 'tools/verify'), 'strict control')
    print('Transport research commit and strict runtime checked')


def candidate():
    # A fresh module keeps the ordinary control and the earlier decision intact.
    api = load_control()
    api.HERE = api.CHECK.HERE = HERE
    api.CANDIDATE = CANDIDATE
    api.MANIFEST = MANIFEST
    return api



def blocks(prefix):
    def count(size):
        return (size + (8 << 20) - 1) // (8 << 20)

    # 30 SSM and convolution pairs, one PLE and three RoPE ranges.
    return 64 + 10 * (count(prefix * 2048) + count(prefix % 4 * 256)
                      + count((prefix // 4) * 256))


def check_slot(api, rows, records):
    saves = [(r, e['prefix']) for r in rows for e in r['cache'] if e['event'] == 'save']
    api.require(len(records) == len(saves), 'missing or extra write record')
    generation = None
    total = writes = 0
    for (row, prefix), line in zip(saves, records, strict=True):
        entry = re.fullmatch(r'\[prefix-slot\] request=(\S+) prefix=(\d+) generation=([1-9]\d*) '
                             r'writes=(\d+) bytes=(\d+)', line)
        total += api.coverage(prefix)[1]
        writes += blocks(prefix)
        api.require(entry and entry[1] == row['response_id'] and int(entry[2]) == prefix and
                    int(entry[4]) == writes and int(entry[5]) == total, 'incomplete slot writes')
        if generation is None:
            generation = entry[3]
        api.require(generation == entry[3], 'unexpected replacement')
    return writes, total


def host(api, lines):
    passed = [line[7:] for line in lines if line.startswith('[PASS] ')]
    expected = {'cache_io_read_only_slot_is_private_to_one_prefix_worker',
                'cache_io_prefix_slot_rejects_unsealed_writable_or_wrong_size',
                'cache_io_prefix_hash_cancellation_throw_and_deadline',
                'session_cache_partial_restore_loss_evicts_generation_and_rebuilds',
                'target_prefix_pair_corruption_is_rejected_before_copy'}
    api.require(len(passed) == len(set(passed)) == 35 and expected <= set(passed)
                and lines[-1] == '35 tests, 35 passed, 0 failed, 0 skipped',
                'transport isolation, integrity, cancellation and recovery')


def verify():
    api = candidate()
    api.evidence()
    ids = set()
    misses, _ = api.pilot('slotio', ids, 0, cold=True)
    tag = 'cold-slotio'
    rows = api.read(tag)['rows']
    info = api.read(tag + '-modes')
    writes, total = check_slot(api, rows, info['slot'])
    api.require((writes, total) == (194, 1016578048) and len(ids) == 3,
                'complete write path')
    api.require(misses == {'45056': ['uncached first token', 'first total', 'save']},
                'ordinary cold decision')
    host(api, (HERE / 'cache.txt').read_text().splitlines())
    print('Verified 35 host cases and three non-speculative 44K streams')
    print(f'{writes} writes, {total} bytes, rejected on', misses['45056'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
