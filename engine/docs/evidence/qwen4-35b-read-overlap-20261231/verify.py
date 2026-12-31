"""Replay the ordinary 35B shared KV read and ordered attention study."""

import argparse
from hashlib import sha256
import json
import re
from pathlib import Path
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
PREVIOUS = runpy.run_path(str(HERE.parent / 'qwen4-35b-qsa-order-20261231/verify.py'))
PARENT, PREV, CHECK, Q, TILES, STORE, B, SHADOW, ROOT, require = (
    PREVIOUS[k] for k in ('PARENT', 'PREV', 'CHECK', 'Q', 'TILES', 'STORE',
                          'B', 'SHADOW', 'ROOT', 'require'))
CONTROL = PARENT['read']
BASE = 'a31efd6f6990b4af49a904a515c8f10c9fec6917'
CANDIDATE = ('f7f6b6272cf8d2a98e7932456bce6905ab49fa04',
             '9932318c38c2de2aba454159c94ed0fff5eb2f36',
             '13ccfdfd315e607a1d47706196eca702421fd2aaf464ec79e9de721263216774')
CHECK.HERE = HERE
CHECK.PROGRAMS['readpipe'] = CANDIDATE
PILOT = 'deep-readpipe'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args], text=True).splitlines()
    candidate = CANDIDATE[0]
    changed = {'src/server/session_cache.cpp', 'src/server/cache_io.cpp',
               'include/q4t/server/cache_io.h'}
    runtime = ('src', 'include', 'cmake', 'CMakeLists.txt', 'tools/verify')
    require(git('rev-parse', candidate + '^') == [BASE] and
            not git('diff', '--name-only', PARENT['CANDIDATE'][0], BASE, '--', *runtime)
            and set(git('diff', '--name-only', PREVIOUS['CANDIDATE'][0], candidate,
                        '--', *runtime)) == changed, 'strict and attention source identities')
    print('Strict control and ordered attention sources verified')


def check_hits(before, after):
    require(len(before) == len(after) == 3, '200K sample count')
    observations = []
    for rows in [before, after]:
        empty, save = rows[0]['cache']
        require(empty['event'] == 'restore' and empty['prefix'] == 0 and
                empty['error'] == 'none' and save['event'] == 'save' and
                save['prefix'] == 204788 and save['error'] == 'none', 'cold prefix')
        times = []
        for row in rows[1:]:
            receipt, = row['cache']
            ms = receipt['ms']
            require(0 < ms < row['ttft'] * 1000 and
                    receipt == dict(event='restore', source='shared', prefix=204788,
                                    layout='target', error='none', ms=ms), 'shared restore')
            times.append(ms)
        observations.append(times)
    for a, b in zip(before, after, strict=True):
        require(all(b[k] == a[k] for k in ('actual_input', 'actual_output',
                                            'prompt_sha256', 'output_sha256')),
                'changed input or output')
    old, new = map(median, observations)
    misses = ['restore time'] if new > .90 * old else []
    for i in range(1, 3):
        if after[i]['ttft'] >= before[i]['ttft']:
            misses.append(f'hit {i} first token')
    for i in range(3):
        if after[i]['latency'] >= before[i]['latency']:
            misses.append(f'individual total {i + 1}')
    return dict(ms=observations, reduction=1 - new / old, misses=misses)


def pilot():
    base, template = CONTROL('performance'), CONTROL('pilot-rowpair')
    data, info = read(PILOT), read(PILOT + '-modes')
    CHECK.ordinary('readpipe', data, info)
    require(not info['layer_save'] and 'gdn_storage' not in info, 'unexpected storage')
    Q['cache_window'](data['rows'])
    TILES['check_streams'](data['rows'])
    CHECK.RUN.OLD['cleanup'](data)
    SHADOW['check_views'](info['views'], 3)
    before, after = base['rows'][-3:], data['rows']
    ids = set()
    STORE['paired_ids'](before, after, set(), 3)
    STORE['record_ids'](after, ids, 3)
    plan = dict(template['plan'], lengths=[204800], requests=[
        dict(input_tokens=204800, max_tokens=256, total_tokens=205056, repeats=3)])
    TILES['check_plan'](data, dict(template, plan=plan, exit=dict(template['exit'], completed=1)),
                        False)
    PREV['check_writes'](info['early'], after, 'performance')
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'] == base['reservation'] and
            data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    record, port = CHECK.exclusive(PILOT, 600, [(info['server_pid'], after)], 0)
    template = TILES['pilot_command']('pilot-readpipe')
    expected = [s.replace('pilot-readpipe', PILOT) for s in template]
    expected[expected.index('--perf-lengths') + 1] = '204800'
    expected[-2] = f'{ROOT}/rowpair/.q4t-work/rowpair-validation/performance/results.json'
    argv = base['server']['argv'].copy()
    argv[5] = port
    require(record['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'ordinary command')
    result = PREV['decide'](before, after, [204800])
    result['hits'] = check_hits(before, after)
    require(result == read(PILOT + '-result'), 'pilot arithmetic')
    misses = result['204800']['misses'] + result['hits']['misses']
    print('200K ordinary HTTP', misses or 'pass')
    return record['finished']['monotonic'], ids, misses


NUMERIC = 'numeric-readpipe'
VALIDATION = 'readpipe-validation'
NATURAL = 'readpipe-natural'
STAGING = PREV['STAGING']
PROGRAM = STAGING['HC']['rules']()
PROGRAM.HERE = HERE
PROGRAM.OLD['RUNNER'] = PREV['PROGRAM'].OLD['RUNNER']
PROGRAM.PROGRAM['readpipe'] = CANDIDATE[2]
PROGRAM.WORKSPACE['readpipe'] = CANDIDATE[1]


def stage_command(tag, record, port):
    home = f'{ROOT}/readpipe/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-readpipe', VALIDATION: 'full-readpipe',
              NATURAL: 'natural-readpipe'}[tag]
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{ROOT}/{driver}.py', CANDIDATE[2], '--port', port],
            'stage driver or binary')


check_scores = PARENT['check_scores']
processes = PARENT['processes']
retrievals = PARENT['retrievals']


def diagnostics(previous):
    lease, port = CHECK.exclusive(NUMERIC, 900, [], previous)
    stage_command(NUMERIC, lease, port)
    samples = [json.loads(line) for line in
               (HERE / (NUMERIC + '-queries.jsonl')).read_bytes().splitlines()]
    obs = read(NUMERIC)
    processes(read(NUMERIC + '-window'), samples, obs['processes'])
    base = CONTROL('numeric-rowpair')
    for k in ('capture_source', 'mix_source', 'scan_source', 'reference_script',
              'hc', 'gdn', 'capture', 'captures', 'comparison', 'storage', 'views'):
        require(obs[k] == base[k], k)
    require(obs['score_source'] == sha256((HERE / 'score.cu.in').read_bytes()).hexdigest(),
            'score probe source')
    check_scores(obs['score'])
    cpu = obs['comparison']
    require(cpu['first'] == cpu['native_first'] == 11751
            and cpu['second'] == cpu['native_second'] == 13, 'two greedy CPU choices')
    for k in ('expanded', 'binary', 'driver', 'scan_program', 'score_program', 'contracts'):
        require(re.fullmatch('[0-9a-f]{64}', obs[k]), k)
    require((HERE / 'contracts.txt').read_bytes() ==
            (PARENT['HERE'] / 'contracts.txt').read_bytes(),
            '61 text cases')
    require(len(obs['captures']) == 45 and obs['gdn']['cases'] == 36 and
            obs['gdn']['mismatches'] == obs['gdn']['nonfinite'] == 0 and
            all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'GDN, captures and CPU threshold')
    print('156 score cases, 45 captures, 36 GDN cases, CPU and text contracts passed')
    return lease['finished']['monotonic']


def validation(previous, ids):
    tasks = retrievals(lambda name: (HERE.parent / name).read_bytes())
    servers = []
    ports = []
    for tag, batch in [('small', tasks[:9]), ('long', tasks[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = CONTROL(tag)
        CHECK.ordinary('readpipe', data, info)
        SHADOW['check_views'](info['views'], 15 if batch is None else 0)
        require(B['ARENA']['peak'](parent, data) <= 0 and all(
                parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity',
                                               'runner', 'evalscope', 'reservation'))
                and data['server_log_sha256'] != parent['server_log_sha256']
                and data['results_sha256'] != parent['results_sha256'], 'validation conditions')
        before = PARENT['PROGRAM'].http(tag, 'rowpair')
        after = PROGRAM.http(tag, 'readpipe')
        STORE['paired_ids'](before, after, ids, 15 if batch is None else len(batch))
        require(all((x['prompt_sha256'], x['output_sha256']) ==
                    (y['prompt_sha256'], y['output_sha256'])
                    for x, y in zip(before, after, strict=True)), 'validation I/O')
        if batch is not None:
            require(PROGRAM.OLD['quality'](before, batch) == PROGRAM.OLD['quality'](after, batch)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        require(not info['layer_save'], 'unexpected layer writes')
        require(not info['waves'], 'unexpected checkpoint transfer')
        PREV['check_writes'](info['early'], after, tag)
        servers.append((info['server_pid'], after))
        ports.append(data['server']['argv'][5])
    lease, port = CHECK.exclusive(VALIDATION, 4800, servers, previous)
    stage_command(VALIDATION, lease, port)
    # Only the first launch inherits the lease port. The driver requests
    # a fresh loopback port for each subsequent server under the same lease.
    require(ports[0] == port and len(set(ports)) == len({p for p, _ in servers}) == 3
            and all(p.isdecimal() and 0 < int(p) < 65536 for p in ports),
            'validation endpoints')
    result = PARENT['five'](before, after)
    require(result == read(VALIDATION + '-result'), 'five-tier HTTP decision')
    hits = check_hits(before[-3:], after[-3:])
    require(hits == read(VALIDATION + '-hits'), '200K restoration decision')
    misses = result['misses'] + [[204800, name] for name in hits['misses']]
    print('11 retrievals and 15 performance streams verified', misses)
    return misses, lease['finished']['monotonic']



def digest_lines(name):
    pairs = [line.split('  ', 1) for line in (HERE / name).read_text().splitlines()]
    result = {path: digest for digest, path in pairs}
    require(len(result) == len(pairs) and
            all(re.fullmatch('[0-9a-f]{64}', digest) for digest in result.values()), name)
    return result


def host_checks():
    # The two storage fixtures share one included harness. The incremental
    # target carries its own copy with additional checks.
    lines = (HERE / 'host.txt').read_text().splitlines()
    require(lines[:9] == [
        'PASS caller ownership, failure, throw, cancel, timeout, short read',
        'PASS 4 exact layouts, 7 corruptions, 2 copy errors, 2 cancels',
        'PASS canonical offsets, split checks, mutable tail, exact restore',
        'PASS 10 unpublished, mismatched, cancelled and failed writes',
        'PASS checks=49 direct_io=1 staging_bytes=8388608',
        'PASS checks=49 direct_io=1 staging_bytes=8388608',
        'PASS shared_checks=39 disk_budget=32768',
        'PASS checks=55 direct_io=1 staging_bytes=8388608',
        'PASS incremental_checks=137 staging_bytes=8388608',
    ] and len(lines) == 14 and all(x.startswith('[PASS] target_session_') for x in lines[9:13])
            and lines[-1] == '4 tests, 4 passed, 0 failed, 0 skipped', 'host contracts')
    failures = (HERE / 'host-attempts.txt').read_text().splitlines()
    require(failures[:2] == ['FAIL checks=28 error=TTL expiry'] * 2 and
            failures[-1] == '4 tests, 2 passed, 2 failed, 0 skipped', 'original attempts')
    require(set(digest_lines('host-programs.sha256')) == {
        'overlap', 'staging', 'q4t_session_storage_contract', 'q4t_prefix_storage_contract',
        'q4t_incremental_storage_contract', 'q4t_session_target_contract'}, 'host binaries')
    require(set(digest_lines('host-sources.sha256')) == {
        'CMakeLists.txt', 'tools/session_cache/storage_contract.cpp',
        'tools/session_incremental/base_storage_contract.cpp'}, 'test-only changes')
    reuse = read('qsa-reuse')
    previous = PREVIOUS['read']
    PREVIOUS['check_probe']('qsapipe', previous('probe-qsapipe')['lines'])
    require(reuse['q4t_qsa_35b_exact']['original'] == PREVIOUS['PROBES']['qsapipe']
            and reuse['q4t_text_capture']['original'] == previous('numeric-qsapipe')['binary']
            and reuse['q4t_text_capture']['rebuilt'] == read(NUMERIC)['binary'],
            'inherited attention or capture program')
    print('Host storage, interrupted writes, corrupt reads and retained probe checked')


def check_programs(folder):
    compare = runpy.run_path(str(HERE.parent / 'qwen4-35b-split-mask-20261231/verify.py'))

    def segments(source, dest, names):
        return {name: compare['compare_elf']((folder / source / name).read_bytes(),
                                             (folder / dest / name).read_bytes()) for name in names}

    require(segments('qsapipe-program', 'readpipe-program',
                     ['q4t_qsa_35b_exact', 'q4t_text_capture']) == read('qsa-reuse'),
            'ordered attention reuse')
    for name, digest in digest_lines('host-programs.sha256').items():
        require(sha256((folder / 'readpipe-host' / name).read_bytes()).hexdigest() == digest, name)
    obs = read(NUMERIC)
    for name, digest in [('rowpair-program/q4t', PARENT['CANDIDATE'][2]),
                         ('verify-readpipe.py', obs['driver']),
                         ('readpipe-program/q4t_text_contracts', obs['contracts'])]:
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    for name, digest in [('q4t', CANDIDATE[2]), ('compare', obs['scan_program']),
                         ('score', obs['score_program']), ('q4t_capture_expanded', obs['expanded'])]:
        require(sha256((folder / 'readpipe-program' / name).read_bytes()).hexdigest() == digest, name)
    if STOPPED:
        require(segments('rowpair-program', 'readpipe-strict', ['q4t', 'q4t_text_capture'])
                == read('strict-rebuild'), 'strict control recovery')
    print('Retained host, GPU and numeric binaries verified')


def evidence():
    # Pin the inventory before using any measurements or accepting a negative result.
    require(sha256((HERE / 'SHA256SUMS').read_bytes()).hexdigest() == MANIFEST,
            'manifest identity')
    expected = digest_lines('SHA256SUMS')
    PARENT['inventory']((p.name for p in HERE.iterdir()), set(expected))
    for name, value in expected.items():
        path = HERE / name
        require(path.parent == HERE and path.is_file() and not path.is_symlink() and
                sha256(path.read_bytes()).hexdigest() == value, name)
    PARENT['evidence']()
    PREVIOUS['evidence']()


def natural(previous, ids):
    PREV['check_references'](lambda name: (HERE.parent / name).read_bytes())
    before, after = CONTROL('natural'), read('natural')
    info = read('natural-modes')
    lease, port = CHECK.exclusive(NATURAL, 900, [], previous)
    stage_command(NATURAL, lease, port)
    window = read(NATURAL + '-window')
    samples = [json.loads(line) for line in
               (HERE / (NATURAL + '-queries.jsonl')).read_bytes().splitlines()]
    CHECK.GDN['ordered_pids'](samples, window[0]['monotonic'], window[1]['monotonic'],
                              [info['server_pid']])
    B['natural_window'](after['rows'], window)
    # The older report binds the prompts. Its speculative timings never
    # enter the ordinary comparison below.
    parent = PARENT['PROGRAM']
    parent.PROGRAM['expert'] = PARENT['CANDIDATE'][2]
    parent.reference_report(before)
    PROGRAM.PROGRAM['expert'] = CANDIDATE[2]
    PROGRAM.reference_report(after)
    STAGING['HC']['same_responses'](before['rows'], after['rows'])
    STAGING['plain']()
    plain = STAGING['RUN'].read('plain')
    matched = STAGING['plain_summary'](plain, after)
    isolated = PARENT['ordinary_comparison'](before, after, plain)
    require(isolated == read('ordinary') and
            all(isolated[str(k)]['meets_reference'] == v for k, v in matched.items()),
            'non-speculative reference comparison')
    server = after['server']
    require(B['ARENA']['peak'](before['server'], server) <= 0
            and info['source'] == CANDIDATE[0] and info['workspace'] == CANDIDATE[1]
            and info['lines'] == read(PILOT + '-modes')['lines']
            and sorted(info['projections']) == sorted(B['ARENA']['PROJECTIONS'])
            and info['storage'] == [CHECK.PRIOR['STORAGE'] + '1'] and not info['preallocated']
            and info['server_log_sha256'] == server['server_log']
            and re.fullmatch('[0-9a-f]{64}', info['server_log_sha256'])
            and not info['early'] and info['views'] == [
                '[35b] gdn_decode_views layers=16 front=134435072 '
                'slot=50725120 workspace=958726144'] * 15
            and not info['layer_save'] and not info['waves'], 'natural mode, process or peak')
    PREV['PRIOR']['natural_cache'](before, ids)
    PREV['PRIOR']['natural_cache'](after, ids)
    misses = PREV['natural_gains'](before['q4t'], after['q4t'])
    print('natural medians vs strict', misses or 'pass', 'vs non-speculative vLLM', matched)
    return misses


MANIFEST = '625d9150a6c18255bfd38c63387defb8b9573b2b4a67976b2430592bbebbe869'
FIVE_MISSES = []
NATURAL_MISSES = []
STOPPED = False


def verify():
    evidence()
    previous, ids, misses = pilot()
    require(not misses, 'numeric stage requires the full 200K pilot')
    host_checks()
    previous = diagnostics(previous)
    misses, previous = validation(previous, ids)
    require(misses == FIVE_MISSES, 'unexpected five-tier verdict')
    comparison = None
    if not misses:
        comparison = natural(previous, ids)
    require(comparison == NATURAL_MISSES and bool(misses or comparison) == STOPPED,
            'unexpected natural comparison or decision')
    require((HERE / 'strict-rebuild.json').exists() == STOPPED and
            (HERE / 'natural.json').exists() == (not misses), 'candidate disposition')
    print('Ordinary 35B decision verified', 'stopped' if STOPPED else 'accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path, metavar='DIR')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
        for name, value in digest_lines('host-sources.sha256').items():
            require(sha256((args.check_sources / name).read_bytes()).hexdigest() == value, name)
        print('Test target and lifetime fixtures verified')
    if args.programs:
        check_programs(args.programs)
