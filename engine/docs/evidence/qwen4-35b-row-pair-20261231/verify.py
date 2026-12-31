"""Replay ordinary 35B row and short index execution on the original cache."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(HERE.parent / 'qwen4-35b-row-scratch-20261231/verify.py'))
PREV, CONTROL, CHECK, Q, TILES, STORE, B, SHADOW, ROOT, require = (
    PRIOR[k] for k in ('PREV', 'CONTROL', 'CHECK', 'Q', 'TILES', 'STORE',
                       'B', 'SHADOW', 'ROOT', 'require'))
BASE = '60cec4a12bc273bc0436c413bbdde639238834bf'
CANDIDATE = ('1d922a3398e6165fc6ef0f7bfe7b876fd8c96fa0',
             '902d04f3fc546cff1740ae816a25b903b2262213',
             'c78420bbe4013570fcff356e51438951965e4ea21066f9d45c4c2d6811f145d9')
CHECK.HERE = HERE
CHECK.PROGRAMS['rowpair'] = CANDIDATE
NORMAL = '52b1fb52315f173b314fc4bddf65985c278a4ab8'
INDEX = '5c74b8b5825591deb3cabc655a25d7d52ee77623'
FILES = {
    NORMAL: {
        'include/q4t/model/decoder_workspace.h',
        'include/q4t/model/linear_attention.h',
        'include/q4t/model/moe.h',
        'include/q4t/quant/moe_decode.h',
        'include/q4t/quant/moe_gemm.h',
        'src/model/decoder_layer.cu',
        'src/model/hyperconnection.cu',
        'src/model/linear_attention.cu',
        'src/model/model_head.cu',
        'src/model/moe.cu',
        'src/model/ordered_projection.cu',
        'src/quant/moe_decode.cu',
        'src/quant/moe_gemm.cu',
    },
    INDEX: {
        'include/q4t/model/indexer_decode.h',
        'src/model/full_attention.cu',
        'src/model/indexer_decode.cu',
    },
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args], text=True).splitlines()

    revision = CANDIDATE[0]
    require(git('rev-parse', revision + '^') == [BASE], 'candidate parent')
    names = FILES[NORMAL] | FILES[INDEX]
    require(len(FILES[NORMAL]) == 13 and len(FILES[INDEX]) == 3 and len(names) == 16, 'scope')
    require(set(git('diff', '--name-only', BASE, revision)) ==
            names | {'docs/STATUS.md', 'docs/log/2026-12-31.md'}, 'candidate files')
    for ref, paths in FILES.items():
        require(not git('diff', '--name-only', ref, revision, '--', *sorted(paths)),
                'calculation source drift')
    require(not git('diff', '--name-only', PRIOR['CANDIDATE'][0], revision,
                    '--', PRIOR['EXPERT']), 'borrowed buffer ownership')
    print('All 16 files match, including the previously tested scratch release.')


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
    require(not info['early'] and not info['layer_save'] and not info.get('waves')
            and 'gdn_storage' not in info,
            'unexpected storage path')
    before, after = base['rows'], data['rows']
    STORE['paired_ids'](before, after, set(), count)
    STORE['record_ids'](after, ids, count)
    SHADOW['check_views'](info['views'], count)
    Q['cache_window'](after)
    TILES['check_streams'](after)
    TILES['check_plan'](data, base, cold)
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
    # Apply the same short HTTP gates as the prior ordinary decode decision.
    result = PREV['decide'](before, after, tiers)
    require(result == read(tag + '-result'), 'pilot arithmetic')
    return PRIOR['misses'](result, not cold), rec['finished']['monotonic']


def reached(cold, initial):
    require(initial.keys() == {'1024', '4096'}, 'short tiers')
    ok = not any(initial.values())
    require(cold == ok, 'only passing short tiers may advance')
    return ok


NUMERIC = 'numeric-rowpair'
VALIDATION = 'rowpair-validation'
NATURAL = 'rowpair-natural'
STAGING = PREV['STAGING']
PROGRAM = STAGING['HC']['rules']()
PROGRAM.HERE = HERE
PROGRAM.OLD['RUNNER'] = PREV['PROGRAM'].OLD['RUNNER']
PROGRAM.PROGRAM['rowpair'] = CANDIDATE[2]
PROGRAM.WORKSPACE['rowpair'] = CANDIDATE[1]


def stage_command(tag, record, port):
    home = f'{ROOT}/rowpair/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-rowpair', VALIDATION: 'full-rowpair',
              NATURAL: 'natural-rowpair'}[tag]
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
        CHECK.ordinary('rowpair', data, info)
        SHADOW['check_views'](info['views'], 15 if batch is None else 0)
        require(B['ARENA']['peak'](parent, data) <= 0 and all(
                parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity',
                                               'runner', 'evalscope', 'reservation'))
                and data['server_log_sha256'] != parent['server_log_sha256']
                and data['results_sha256'] != parent['results_sha256'], 'validation conditions')
        before = PREV['PROGRAM'].http(tag, 'kvstride')
        after = PROGRAM.http(tag, 'rowpair')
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
    result = five(before, after)
    require(result == read(VALIDATION + '-result'), 'five-tier HTTP decision')
    print('11 retrievals and 15 performance streams verified', result['misses'])
    return result['misses'], lease['finished']['monotonic']


def pilots():
    for name in ('ownership.txt', 'ownership.cpp.in'):
        require(sha256((PRIOR['HERE'] / name).read_bytes()).hexdigest() == PRIOR['PINS'][name],
                'prior host injection evidence')
    ids = set()
    first, end = pilot('rowpair', ids, 0)
    require(reached(True, first), 'short gates')
    cold, end = pilot('rowpair', ids, end, True)
    require(not any(cold.values()) and len(ids) == 9, 'cold gate or response identity')
    return diagnostics(end), ids


def combined():
    end, ids = pilots()
    misses, previous = validation(end, ids)
    return misses, previous, ids


def ordinary_comparison(control, candidate, plain):
    """Keep only the same-prompt non-speculative timing series."""
    from statistics import median
    columns = ('first_s', 'decode_tps', 'elapsed_s')
    result = {}
    for n in (1024, 4096, 16384):
        tier = {}
        for label, data, key in [('previous_q4t', control, 'q4t'),
                                 ('candidate_q4t', candidate, 'q4t'),
                                 ('vllm_without_speculation', plain, 'plain')]:
            samples = [r[key] for r in data['rows'] if r['length'] == n and r['kind'] == 'measure']
            require(len(samples) == 3, 'ordinary sample count')
            tier[label] = {k: median(x[k] for x in samples) for k in columns}
        ours, target = tier['candidate_q4t'], tier['vllm_without_speculation']
        tier['meets_reference'] = {
            key: ours[key] >= target[key] if key == 'decode_tps' else ours[key] <= target[key]
            for key in columns}
        result[str(n)] = tier
    return result


MANIFEST = '964eec0ac91325d239706c7764f00d97a71af03607c860f0d24f1c58286bde87'
FIVE_MISSES = []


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


NATURAL_MISSES = []


def natural(previous, ids):
    PREV['check_references'](lambda name: (HERE.parent / name).read_bytes())
    before, after = control('natural'), read('natural')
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
    parent = PREV['PROGRAM']
    parent.PROGRAM['expert'] = PREV['CANDIDATE'][2]
    parent.reference_report(before)
    PROGRAM.PROGRAM['expert'] = CANDIDATE[2]
    PROGRAM.reference_report(after)
    STAGING['HC']['same_responses'](before['rows'], after['rows'])
    STAGING['plain']()
    plain = STAGING['RUN'].read('plain')
    matched = STAGING['plain_summary'](plain, after)
    isolated = ordinary_comparison(before, after, plain)
    require(isolated == read('ordinary') and
            all(isolated[str(k)]['meets_reference'] == v for k, v in matched.items()),
            'non-speculative reference comparison')
    server = after['server']
    require(B['ARENA']['peak'](before['server'], server) <= 0
            and info['source'] == CANDIDATE[0] and info['workspace'] == CANDIDATE[1]
            and info['lines'] == read('cold-rowpair-modes')['lines']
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


def verify():
    evidence()
    misses, previous, ids = combined()
    require(misses == FIVE_MISSES, 'unexpected five-tier decision')
    require(not misses, 'natural trial requires all five tiers')
    require(natural(previous, ids) == NATURAL_MISSES, 'natural comparison')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
