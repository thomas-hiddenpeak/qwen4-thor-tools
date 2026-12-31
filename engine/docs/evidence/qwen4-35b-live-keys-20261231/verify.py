"""Verify 35B shared index histories and the non-speculative HTTP decision."""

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
BASE = '12613020d7ce1f28a34831517c2915adfdfb00f0'
CANDIDATE = ('e40e08498e4db1977ec5a8b4bd8f1b8bc4e3bb5d',
             '078c5f095e5da9050646f0f7496d6d1751f4c639',
             '50167328d4bf75dc3a190f9794faf71a96dfbbcece6de998be26eab79cb7c2f5')
CHECK.HERE = HERE


def coverage(prefix):
    tail = raw_tail(prefix)
    row = len(tail)
    groups = live_keys(prefix, tail)

    def aligned(n):
        return ((n + 4095) // 4096) * 4096

    fixed = 30 * (32 * 128 * 128 * 4 + 8192 * 3 * 2) + 8192 * 3 * 3 * 2
    early = fixed + 9 * (prefix * 2048 + row * 256 + groups * 256)
    total = (fixed + 3 * aligned(prefix * 4) + 10 * (
        aligned(prefix * 2048) + aligned(row * 256) + aligned(groups * 256)))
    old = TILES['RULES']['aligned_bytes'](prefix)
    require(old - total == 10 * (aligned(prefix * 256) - aligned(row * 256)),
            'aligned byte reduction')
    return early, total


def account(rows):
    # This pool has room for the full sequence of snapshots without eviction.
    previous = 0
    for row in rows:
        for event in row['cache']:
            if event['event'] == 'save':
                _, minimum = coverage(event['prefix'])
                charged = event['disk_bytes']
                require(type(charged) is int and charged % 512 == 0 and
                        previous + minimum <= charged <= 8 << 30, 'shared disk charge')
                previous = charged


def ordinary(data, info):
    source, workspace, program = CANDIDATE
    require(data['workspace'] == workspace == info['workspace'] and info['source'] == source
            and data['binary'] == program and info['server_log_sha256'] == data['server_log_sha256']
            and info['storage'] == [CHECK.PRIOR['STORAGE'] + '0'] and info['preallocated'] == []
            and info['lines'] == ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                                  '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
            and sorted(info['projections']) == sorted(CHECK.BASE['ARENA']['PROJECTIONS'])
            and '--no-mtp' in data['server']['argv']
            and not data['server']['effective_q4t_environment']
            and not data['server']['removed_environment'], 'non-speculative program or vocabulary')
    account(data['rows'])
    for row in data['rows']:
        require(sum(ev['ms'] for ev in row['cache']) < 1000 * row['ttft'], 'cache beyond TTFT')


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def checkpoint(info, request, save):
    prefix = request['actual_input'] - 1
    require(prefix in (4074, 4095, 8158, 8191, 16383, 45049, 45055), 'layer snapshot shape')
    early, total = coverage(prefix)
    require(save['prefix'] == prefix and save['disk_bytes'] >= total and
            save['error'] == 'none', 'saved prefix')
    require(len(info['waves']) == 1, 'one cold transfer')
    first = 12 if prefix <= 8191 else 24
    producer = rf'first_layer={first} producer_ms=(?P<producer>\d+\.\d{{3}}) '
    event = re.fullmatch(
        rf'\[prefix-waves\] request=(?P<id>\S+) prefix={prefix} events=5 ' + producer +
        r'early_bytes=(?P<early>\d+) disk_bytes=(?P<total>\d+) wait_ms=(?P<wait>\d+\.\d{3}) '
        r'committed=1 saved=1', info['waves'][0])
    require(event and event['id'] == request['response_id'] and
            int(event['early']) == early and int(event['total']) == total and
            0 <= float(event['wait']) <= save['ms'], 'checkpoint identity, coverage or time')
    ready = float(event['producer'])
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
    ordinary(data, info)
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
    checkpoint(info, *saved[0])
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


NUMERIC = 'numeric-livekeys'
VALIDATION = 'livekeys-validation'
STAGING = PREV['STAGING']
PROGRAM = STAGING['HC']['rules']()
PROGRAM.HERE = HERE
PROGRAM.OLD['RUNNER'] = PREV['PROGRAM'].OLD['RUNNER']
PROGRAM.PROGRAM['livekeys'] = CANDIDATE[2]
PROGRAM.WORKSPACE['livekeys'] = CANDIDATE[1]


def stage_command(tag, record, port):
    home = f'{ROOT}/livekeys/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-livekeys', VALIDATION: 'full-livekeys'}[tag]
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{ROOT}/{driver}.py', CANDIDATE[2], '--port', port],
            'stage driver or binary')


def control(name):
    raw = (CONTROL / (name + '.json')).read_bytes()
    require(sha256(raw).hexdigest() == PREV['PINS'][name + '.json'], name)
    return json.loads(raw)


def check_scores(line):
    # Two offset layouts, ordinary data and equal-score ties. Group zero
    # has no zero-length query. Each other group has four possible tails.
    dense, sparse = 4 * (4 * 4 - 1), 4 * 6 * 4
    cases = dense + sparse
    require(line == (f'cases={cases} sparse={sparse} dense={dense} ties={cases // 2} '
                     f'scores={sparse * 2048} slots={cases * 2052}'), 'device score coverage')


def processes(window, samples, records):
    small, scan, capture = records
    # The score probe ran entirely between the second and third samples.
    # No process observation is imputed to it. The full scan and capture
    # must still satisfy the original two-process ownership contract.
    require(type(small['pid']) is int and small['pid'] > 0 and
            small['pid'] not in (scan['pid'], capture['pid']) and
            window[0]['monotonic'] < samples[1]['monotonic'] < small['begin'] <
            small['end'] < scan['begin'] < samples[2]['monotonic'] and
            samples[1]['pids'] == [], 'score probe window')
    STORE['numeric_processes'](window, samples, [scan, capture])


def diagnostics(previous):
    lease, port = CHECK.exclusive(NUMERIC, 900, [], previous)
    stage_command(NUMERIC, lease, port)
    samples = [json.loads(line) for line in
               (HERE / (NUMERIC + '-queries.jsonl')).read_bytes().splitlines()]
    obs = read(NUMERIC)
    processes(read(NUMERIC + '-window'), samples, obs['processes'])
    base = control('numeric-kvstride')
    for k in ('capture_source', 'mix_source', 'scan_source', 'reference_script',
              'hc', 'gdn', 'capture', 'captures', 'comparison', 'storage', 'views'):
        require(obs[k] == base[k], k)
    require(obs['score_source'] == sha256((HERE / 'score.cu.in').read_bytes()).hexdigest(),
            'score probe source')
    check_scores(obs['score'])
    for k in ('expanded', 'binary', 'driver', 'scan_program', 'score_program', 'contracts'):
        require(re.fullmatch('[0-9a-f]{64}', obs[k]), k)
    require((HERE / 'contracts.txt').read_bytes() == (CONTROL / 'contracts.txt').read_bytes(),
            '61 text cases')
    require(len(obs['captures']) == 45 and obs['gdn']['cases'] == 36 and
            obs['gdn']['mismatches'] == obs['gdn']['nonfinite'] == 0 and
            all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'GDN, captures and CPU threshold')
    print('156 score cases, 45 captures, 36 GDN cases, CPU and text contracts passed')
    return lease['finished']['monotonic']


def host():
    cases = ['target_session_ranges_preserve_effective_state_and_slot_offsets',
             'shared_35b_restores_only_live_raw_rows_and_all_completed_keys',
             'target_session_layout_is_not_a_shifted_draft_snapshot',
             'target_session_storage_checks_layout_before_copy_and_publication',
             'target_session_shared_selection_and_incremental_layout_switch']
    require((HERE / 'target.txt').read_text().splitlines() ==
            ['[PASS] ' + name for name in cases] + ['5 tests, 5 passed, 0 failed, 0 skipped'],
            'real cache restore coverage')
    cache = (HERE / 'cache.txt').read_text().splitlines()
    require(cache[-1] == '33 tests, 33 passed, 0 failed, 0 skipped'
            and len({line for line in cache if line.startswith('[PASS] ')}) == 33,
            'cache isolation and publication')


def transfer(rows, info):
    staged = [(r, e) for r in rows for e in r['cache']
              if e['event'] == 'save' and e['prefix'] * 20480 >= 2 << 30]
    layers = [(r, e) for r in rows for e in r['cache']
              if e['event'] == 'save' and e['prefix'] * 20480 < 2 << 30]
    require(len(staged) == len(info['early']) and len(layers) == len(info['waves']),
            'missing or extra staged transfers')
    for (row, save), line in zip(staged, info['early'], strict=True):
        PREV['early_transfer'](row, line, total=coverage(save['prefix'])[1])
    for (row, save), line in zip(layers, info['waves'], strict=True):
        checkpoint({'waves': [line]}, row, save)


def five(before, after):
    result = PREV['five'](before, after)
    for tier in (1024, 4096):
        if max(result['changes'][str(tier)]['total_ms']) >= 0:
            result['misses'].append([tier, 'individual total'])
    return result


def retrievals(load):
    name = 'qwen4-35b-perf-20261229/quality.json'
    raw = load(name)
    require(sha256(raw).hexdigest() == PREV['REFERENCE_PINS'][name], 'retrieval manifest')
    return json.loads(raw)


def validation(previous, ids):
    tasks = retrievals(lambda name: (HERE.parent / name).read_bytes())
    servers = []
    ports = []
    for tag, batch in [('small', tasks[:9]), ('long', tasks[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = control(tag)
        ordinary(data, info)
        SHADOW['check_views'](info['views'], 15 if batch is None else 0)
        require(B['ARENA']['peak'](parent, data) <= 0 and all(
                parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity',
                                               'runner', 'evalscope', 'reservation'))
                and data['server_log_sha256'] != parent['server_log_sha256']
                and data['results_sha256'] != parent['results_sha256'], 'validation conditions')
        before = PREV['PROGRAM'].http(tag, 'kvstride')
        after = PROGRAM.http(tag, 'livekeys')
        STORE['paired_ids'](before, after, ids, 15 if batch is None else len(batch))
        require(all((x['prompt_sha256'], x['output_sha256']) ==
                    (y['prompt_sha256'], y['output_sha256'])
                    for x, y in zip(before, after, strict=True)), 'validation I/O')
        if batch is not None:
            require(PROGRAM.OLD['quality'](before, batch) == PROGRAM.OLD['quality'](after, batch)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        require(not info['layer_save'], 'unexpected layer writes')
        transfer(after, info)
        servers.append((info['server_pid'], after))
        ports.append(data['server']['argv'][5])
    lease, port = CHECK.exclusive(VALIDATION, 4800, servers, previous)
    stage_command(VALIDATION, lease, port)
    # Only the first launch inherits the lease port. The driver requests
    # a fresh loopback port for each subsequent server under the same lease.
    require(ports[0] == port and len(set(ports)) == len({p for p, _ in servers}) == 3
            and all(p.isdecimal() and 0 < int(p) < 65536 for p in ports),
            'validation endpoints')
    result = five(before, after)
    require(PREV['five'](before, after) == read(VALIDATION + '-result'), 'five-tier HTTP decision')
    print('11 retrievals and 15 performance streams verified', result['misses'])
    return result['misses'], lease['finished']['monotonic']


def raw_tail(prefix):
    require(type(prefix) is int and 0 < prefix < 208896, 'prefix')
    return list(range(prefix - prefix % 4, prefix))


def live_keys(prefix, rows):
    # Only positions below the current prefix can require historical raw
    # state. Later groups are populated by the write kernel on continuation.
    require(rows == raw_tail(prefix), 'missing tail or obsolete raw row')
    next_end = (prefix // 4 + 1) * 4
    first_group = range(next_end - 4, next_end)
    require(rows + list(range(prefix, next_end)) == list(first_group),
            'continuation reads')
    return prefix // 4


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args]).decode().splitlines()

    waves = '29dde2e1b0b790b6f76f4d9021e6a4d0b6224800'
    index = '5c74b8b5825591deb3cabc655a25d7d52ee77623'
    score = ['include/q4t/model/indexer_decode.h', 'src/model/full_attention.cu',
             'src/model/indexer_decode.cu']
    session = ['include/q4t/server/session_state.h', 'src/server/session_state.cpp',
               'src/server/chat_generation.cpp', 'tests/server_session_target_test.cpp']
    require(git('rev-parse', CANDIDATE[0] + '^') == [BASE], 'candidate parent')
    # The measured binary still has the previous build input inventory.
    # The research branch adds the layer header after the HTTP run.
    cmake_id = 'cmake/ChatProtocolIdentity.cmake'
    require(not git('diff', '--name-only', BASE, CANDIDATE[0], '--', cmake_id),
            'measured protocol metadata')
    require(git('diff', '--name-only', waves, CANDIDATE[0], '--', 'src', 'include',
                'tests', 'cmake', 'CMakeLists.txt', 'tools/verify') == sorted(score + session + [cmake_id]),
            'prior event, hash, publication and decode sources')
    require(not git('diff', '--name-only', index, CANDIDATE[0], '--', *score),
            'short score source')
    require(not git('diff', '--name-only', PREV['CANDIDATE'][0], BASE, '--', 'src/model',
                    'include/q4t/model', 'src/quant', 'include/q4t/quant'),
            'ordinary model control')
    header = 'src/server/prefix_checkpoints.h'
    require(git('rev-parse', CORRECTED + '^') == [CANDIDATE[0]]
            and git('diff', '--name-only', CANDIDATE[0], CORRECTED, '--', 'src', 'include',
                    'tests', 'cmake', 'CMakeLists.txt', 'tools/verify') == [cmake_id]
            and not git('diff', '--name-only', waves, CORRECTED, '--', cmake_id, header),
            'metadata-only correction')
    content = subprocess.check_output(['git', '-C', engine, 'show', CORRECTED + ':' + header])
    require(sha256(content).hexdigest() == read('identity')['header_sha256'], 'checkpoint header')
    print('Pinned source families, ordinary control and live index candidate checked')

CORRECTED = 'be935d3d70adc87aa2893c0cce05c5bcff594353'
REBUILT = 'b3cfa194838bba3da67adb203e05b49df9e26652821e13c9cfe85d0b4468c19c'
MANIFEST = '1f32bcfca5492d283dc3daf30ad7be8d5dc617d0327666b36b8096b1edb1489c'
FIVE_MISSES = [[45056, '44K prefix save']]


def identity(data):
    a, b = data['before'], data['after']
    require(data['source'] == CANDIDATE[0] and data['entries'] == [1217, 1218]
            and data['header'] == 'src/server/prefix_checkpoints.h'
            and a['binary'] == CANDIDATE[2] and b['binary'] == REBUILT
            and a['binary'] != b['binary'] and a['protocol'] != b['protocol']
            and a['occurrences'] == b['occurrences'] > 0
            and data['equal_except_identity_and_build_id'] is True
            and a['size'] == b['size'] > 0, 'measured and rebuilt identities')
    for key in ('.text', '.nv_fatbin'):
        require(a['sections'][key] == b['sections'][key] and
                re.fullmatch('[a-f0-9]{64}', a['sections'][key]), 'executable sections')
    for item in (a, b):
        note = bytes.fromhex(item['build_id'])
        require(sha256(note).hexdigest() == item['sections']['.note.gnu.build-id'],
                'build ID note')

def inventory(names, expected):
    extras = {'README.md', 'verify.py', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require(set(names) - extras == expected, 'evidence scope')


def evidence():
    manifest = HERE / 'SHA256SUMS'
    require(sha256(manifest.read_bytes()).hexdigest() == MANIFEST, 'manifest identity')
    expected = set()
    for line in manifest.read_text().splitlines():
        digest, file = line.split()
        path = HERE / file
        require(path.parent == HERE and path.is_file() and not path.is_symlink() and
                file not in expected and sha256(path.read_bytes()).hexdigest() == digest, file)
        expected.add(file)
    inventory((p.name for p in HERE.iterdir()), expected)


def verify():
    evidence()
    identity(read('identity'))
    ids = set()
    prior = 0
    for cold in (True, False):
        verdict, prior = pilot('livekeys', ids, prior, cold)
        require(not any(verdict.values()), 'ordinary pilot gate')
    require(len(ids) == 9, 'pilot response identity')
    host()
    prior = diagnostics(prior)
    misses, prior = validation(prior, ids)
    require(misses == FIVE_MISSES, 'five-tier decision')
    require([45056, '44K prefix save'] in misses, 'save protection')
    print('Stopped after five tiers. No speed acceptance or natural comparison.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
