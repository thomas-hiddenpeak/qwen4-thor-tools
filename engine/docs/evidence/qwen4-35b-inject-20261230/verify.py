"""Replay the 35B ordered HC injection experiment. No model or GPU needed."""
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
STAGING_PATH = HERE.parent / 'qwen4-35b-staging-20261230/verify.py'
STAGING = runpy.run_path(str(STAGING_PATH))
QUAD = STAGING['QUAD']
PARENT = STAGING['PARENT']
RUN = STAGING['HC']['rules']()
ROOT = STAGING['ROOT']
TIERS = STAGING['TIERS']
middle = STAGING['middle']
require = RUN.require
PROGRAM = '985009f324f7fc384d1b0d5bc910db28fa8338b23869c2a80cf3e30a3bc8672e'
WORKSPACE = 'addc7d5b9cf450036f31a0c4d9f5f9b40924a63e'
CAPTURE = 'ee8bdb69d77e9a7bd3104a88473dfee6a7e8ff01392d1d0e9837f6ff86bb56a5'
QSA = 'dea6b864e9fc4f5f8bc046021e90db27c377058aedcfdbf1d1e2d557559cdd76'

SOURCE = 'a0057709145349dd362b097fd3e11e55dd04d88e'
RUN.HERE = HERE
RUN.PROGRAM.update(inject=PROGRAM, expert=PROGRAM)
RUN.WORKSPACE['inject'] = WORKSPACE
RUN.OLD['RUNNER'] = STAGING['RUN'].OLD['RUNNER']


def lease(tag):
    record = RUN.read(tag + '-lease')
    home = f'{ROOT}/inject/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB']
    args += {
        'numeric-inject': [f'{ROOT}/check-inject.py', 'inject'],
        'validation': [f'{ROOT}/full-inject.py', PROGRAM],
        'natural': [f'{ROOT}/natural-inject.py'],
    }[tag]
    cmd = record['command']
    n = record['nvml_session']
    end = n['shutdown']
    require(cmd[:-1] == [*args, '--port'] and 0 < int(cmd[-1]) < 65536
            and record['status'] == 'COMPLETED' and record['child_returncode'] == 0
            and record['performance_acceptance'] is False and record['compute_backend'] == 'nvml'
            and record['external_lease'] is False and record['lock_path'] == 'gpu-exclusive.lock'
            and record['nvml_worker_lifetime'] == end['worker_lifetime'] == 'lease'
            and n['worker_pid'] == end['worker_pid'] > 0 and n['worker_reaped'] is True
            and n['worker_returncode'] == 0 and n['status'] == end['status'] == 'OK'
            and end['operation'] == 'shutdown' and end['api_calls'] == ['shutdown']
            and n['completed_queries'] == n['queries'] == record['retained_samples'] > 0
            and re.fullmatch('[a-f0-9]{64}', record['retained_samples_sha256']), 'GPU lease')


def compare(before, after, *, pilot=False):
    tiers = TIERS[:2] if pilot else TIERS
    decode = QUAD['pairs'](before, after, tiers)
    result = {}
    for n in tiers:
        a, b = ([r for r in rows if r['length'] == n] for rows in (before, after))
        require(b[0]['ttft'] <= .95 * a[0]['ttft'], 'uncached first token')
        require(b[0]['latency'] < a[0]['latency']
                and middle(b, 'latency') < middle(a, 'latency'), 'end-to-end time')
        # Protect decode in the short pilot. The 2% target applies to its
        # 4K tier and to every length in the complete performance run.
        require(decode[n] >= (0 if pilot and n == 1024 else .02), 'ordinary decode')
        result[n] = dict(first_reduction=1 - b[0]['ttft'] / a[0]['ttft'],
                         decode_gain=decode[n],
                         elapsed_reduction=1 - middle(b, 'latency') / middle(a, 'latency'))
    return result


def pilot():
    # The historical pilots() enumerates SOURCE and expects exactly three
    # variants, so create a disposable rule set for this fourth pilot.
    rules = runpy.run_path(str(STAGING_PATH))
    rules['SOURCE']['inject'] = SOURCE
    rules['RUN'].PROGRAM['inject'] = PROGRAM
    rules['RUN'].WORKSPACE['inject'] = WORKSPACE
    data = RUN.read('pilot-inject')
    require(data['lease']['external_lease'] is False
            and data['lease']['lock_path'] == 'gpu-exclusive.lock', 'pilot lock')
    rows = rules['pilot_http']('inject', data)
    return compare(PARENT.http('performance', 'quad')[:6], rows, pilot=True)


def numeric(obs, parent, qsa):
    require(qsa == dict(binary=QSA,
                        result='35B QSA passed 3 seeds, 25 lengths, single and paired slots'),
            'QSA difference check')
    common = ['expert_decode=pass layers=3 lanes=6144',
              'layers=40 slots=2 first=11751 second=13 decode_equal=1']
    require(obs['binary'] == CAPTURE and parent['binary'] == QUAD['CAPTURE']
            and obs['capture'] == ['ordered_projection=pass cases=17', *common]
            and parent['capture'] == ['ordered_projection=pass cases=14', *common]
            and len(obs['captures']) == 45 and obs['captures'] == parent['captures']
            and obs['comparison'] == parent['comparison']
            and all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'ordered arithmetic or independent CPU reference')


def contracts():
    parent = (PARENT.HERE / 'contracts.txt').read_text().splitlines()
    require(len(set(parent[:-1])) == 61 and parent[-1] == '61 tests, 61 passed, 0 failed, 0 skipped'
            and (HERE / 'contracts.txt').read_text().splitlines() == parent, 'host contracts')
    lease('numeric-inject')
    numeric(RUN.read('numeric-inject'), PARENT.read('numeric-quad'), RUN.read('qsa-inject'))
    prior = STAGING['RUN'].read('flash-reads')
    now = RUN.read('flash-reads')
    require(now['programs'] == dict(quad=QUAD['PROGRAM']['quad'], inject=PROGRAM)
            and now['kernels'] == prior['kernels']
            and [(k['head_group'], k['parallel'], len(k['swaps'])) for k in now['kernels']]
            == [(12, False, 16), (12, True, 15)], 'Flash instruction comparison')


def validation():
    lease('validation')
    manifest = RUN.OLD['read']('quality')
    for tag, items in [('small', manifest[:9]), ('long', manifest[9:])]:
        before, after = PARENT.http(tag, 'quad'), RUN.http(tag, 'inject')
        require(RUN.OLD['quality'](before, items) == RUN.OLD['quality'](after, items), 'retrieval')
    for tag in ('small', 'long', 'performance'):
        require(RUN.read(tag)['quota']['peak_bytes'] == PARENT.read(tag)['quota']['peak_bytes'],
                'CUDA peak charge')
    return compare(PARENT.http('performance', 'quad'), RUN.http('performance', 'inject'))


def natural(before, after):
    PARENT.reference_report(before)
    RUN.reference_report(after)
    STAGING['HC']['same_responses'](before['rows'], after['rows'])
    require(before['server']['quota']['peak_bytes'] == after['server']['quota']['peak_bytes'],
            'natural CUDA peak charge')
    for n in ('1024', '4096', '16384'):
        a, b = before['q4t'][n], after['q4t'][n]
        require(b['first_s'] < a['first_s'] and b['elapsed_s'] < a['elapsed_s']
                and b['decode_tps'] >= 1.02 * a['decode_tps'], 'ordinary natural target')
    # Replay the separately captured no-MTP configuration and its counters.
    # The embedded historical MTP3 timings are never used for this decision.
    STAGING['plain']()
    return STAGING['plain_summary'](STAGING['RUN'].read('plain'), after)


def capabilities(records, logs):
    """Match the exported startup lines to each run's server log digest."""
    require(set(records) == set(logs) == {
        'pilot-inject', 'small', 'long', 'performance', 'natural'
    } and len(set(logs.values())) == 5, 'startup records')
    for tag, digest in logs.items():
        require(re.fullmatch('[a-f0-9]{64}', digest)
                and records[tag]['server_log_sha256'] == digest
                and records[tag]['lines'] == [
                    '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                    '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
                ], 'effective non-speculative mode')


def verify():
    logs = {tag: RUN.read(tag)['server_log_sha256']
            for tag in ('pilot-inject', 'small', 'long', 'performance')}
    logs['natural'] = RUN.read('natural')['server']['server_log']
    capabilities(RUN.read('capabilities'), logs)
    print('Two-tier HTTP pilot', pilot())
    contracts()
    print('Five-tier improvements over ordered quad', validation())
    lease('natural')
    print('Matched plain vLLM by length and metric', natural(PARENT.read('natural'),
                                                             RUN.read('natural')))


if __name__ == '__main__':
    verify()
