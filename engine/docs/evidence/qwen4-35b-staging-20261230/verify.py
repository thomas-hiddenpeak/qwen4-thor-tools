"""Replay the non-speculative staging decision without a GPU or private text."""
import math
from pathlib import Path
import re
import runpy
from statistics import median


HERE = Path(__file__).resolve().parent
QUAD = runpy.run_path(str(HERE.parent / 'qwen4-35b-quad-20261230/verify.py'))
PARENT = QUAD['RUN']
HC = QUAD['HC']
RUN = HC['rules']()
RUN.HERE = HERE
require = RUN.require
ROOT = QUAD['ROOT']
SOURCE = {
    'fixedrow': 'b8cb4a030faf5dd5c2b9165d2cdb2a9c1be13bb8',
    'slots': 'd468ba1fa2861c21bba0a4b5eaa443fb34052908',
    'stage': '57dbcbc7e0aa53aac01d32add1fa5516f729bd8d',
}
RUN.WORKSPACE.update(fixedrow='33e46344858f733eceb9f9a174e30bd1df91e56a',
                     slots='326702820cb0aeba6f02c2cd6f7503d81a8d0496',
                     stage='911ea43ac07d5ede7a6ffb2316793ec494312255')
RUN.PROGRAM.update(fixedrow='e317f7eacd3291e79be6567347cd332b910093e0fdb987f3037a4b953b92b412',
                   slots='5d71d3bd6d415e300477f8618e87aea2a79a665159d2a99a928cd6adac7a37de',
                   stage='8d8b8ab0d683fc6fd91937504e9d58099795d8e119d5be546841ace2ace132b1')
RUN.PROGRAM['expert'] = RUN.PROGRAM['slots']
RUN.OLD['RUNNER'] = '88fbb49d525512033909a893d3541f613da3d1d6f02a832d315e83bdc13d4bba'
TIERS = list(RUN.OLD['LENGTHS'])
DEADLINE = ['--request-deadline-ms', '5400000']


def lease(tag, record, variant='slots'):
    home = f'{ROOT}/{variant}/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state']
    if tag.startswith('pilot-'):
        first = variant == 'fixedrow'
        folder = 'pilot-quad/http' if first else 'validation/performance'
        fixtures = RUN.FIXTURE if first else '$ENGINE/.q4t-work/q4-35b-perf-20261229/fixtures/performance'
        args += ['python3', '-B', 'tools/evalscope/run_acceptance.py', '--mode', 'performance',
                 '--perf-lengths', *(['1024'] if first else ['1024,4096', *DEADLINE]),
                 '--perf-repeats', '3', '--binary', RUN.BUILD, '--model-dir', '$MODEL',
                 '--qwen4-35b', '--output', f'.q4t-work/{tag}/http', '--fixtures', fixtures,
                 '--reference', f'{ROOT}/quad/.q4t-work/{folder}/results.json']
    else:
        args += ['python3', '-IB', *{
            'numeric-slots': [f'{ROOT}/check-staging.py', 'slots'],
            'validation': [f'{ROOT}/full-slots.py', RUN.PROGRAM['slots']],
            'plain': [f'{ROOT}/plain-controller.py'],
        }[tag]]
    cmd = record['command']
    n = record['nvml_session']
    end = n['shutdown']
    require(cmd[:-1] == [*args, '--port'] and 0 < int(cmd[-1]) < 65536
            and record['status'] == 'COMPLETED' and record['child_returncode'] == 0
            and record['performance_acceptance'] is False and record['compute_backend'] == 'nvml'
            and record['nvml_worker_lifetime'] == end['worker_lifetime'] == 'lease'
            and n['worker_pid'] == end['worker_pid'] > 0 and n['worker_reaped'] is True
            and n['worker_returncode'] == 0 and n['status'] == end['status'] == 'OK'
            and end['operation'] == 'shutdown' and end['api_calls'] == ['shutdown']
            and n['completed_queries'] == n['queries'] == record['retained_samples'] > 0
            and re.fullmatch('[a-f0-9]{64}', record['retained_samples_sha256']), 'GPU lease')


def pilot_http(variant, data):
    tag = 'pilot-' + variant
    lease(tag, data['lease'], variant)
    tiers = [1024] if variant == 'fixedrow' else [1024, 4096]
    server, status, plan = (data[k] for k in ('server', 'exit', 'plan'))
    cap, rows = data['capacity'], data['rows']
    port = data['lease']['command'][-1]
    args = [RUN.BUILD, 'serve', '--model-dir', '$MODEL', '--port', port, '--max-seq', '1',
            '--max-prefill', '8192', '--max-len', '208896', '--max-tokens', '256', '--no-mtp']
    if len(tiers) == 2:
        args += DEADLINE
    require(data['source'] == SOURCE[variant] and data['workspace'] == RUN.WORKSPACE[variant]
            and data['binary'] == RUN.PROGRAM[variant] and data['runner'] == RUN.OLD['RUNNER']
            and data['build_cache'] == RUN.OLD['CACHE'] and data['evalscope'] == '1.12.0'
            and server['argv'] == args and not server['removed_environment']
            and server['effective_q4t_environment'] == {}
            and cap['requested'] == cap['reported_requested'] == cap['effective'] == RUN.OLD['CAP']
            and cap['matches_requested'] is True and cap['budget_feasible'] == 'true',
            'pilot build or options')
    RUN.OLD['cleanup'](data)
    require(data['quota']['peak_bytes'] == (31509970464 if len(tiers) == 1 else 31697095712)
            and status['http_output_checks_passed'] is True and status['server'] == 0
            and status['cleanup_failure'] is None and status['failure'] is None
            and status['partial_performance_matrix'] is True and status['performance_acceptance'] is False
            and status['full_five_tier_completed'] is False and status['completed'] == len(tiers)
            and plan['lengths'] == tiers and plan['repeats'] == 3
            and plan['full_five_tier_requested'] is False
            and len({r['response_id'] for r in rows}) == len(rows), 'pilot scope or exit')
    for r in rows:
        timing = r['timing']
        require(r['success'] == r['released'] == 1 and r['outcome'] == 'success'
                and r['request_stream'] is True and r['response_id_valid'] is True
                and r['response_id'].startswith('chatcmpl-') and r['model'] == 'qwen4-35b-a3b'
                and timing['within_client_boundaries'] is True
                and 0 < r['ttft'] < r['latency'] < math.inf
                and math.isclose(timing['end_monotonic_seconds'] - timing['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0,
                'pilot request')
    return rows


def middle(rows, field):
    return median(r[field] for r in rows)


def decisions(control, fixed, before, slots, stage):
    QUAD['pairs'](control, fixed, [1024])
    gain = 1 - middle(fixed, 'ttft') / middle(control, 'ttft')
    require(0 < gain < .05, 'fixed-row pilot missed the cutoff')
    decode = QUAD['pairs'](before, slots, [1024, 4096])
    combined = QUAD['pairs'](before, stage, [1024, 4096])
    require(slots[3]['ttft'] <= .98 * before[3]['ttft'] or decode[4096] >= .02,
            'sparse attention target')
    require(all(d > 0 for d in decode.values()) and all(
        b['latency'] < a['latency'] for a, b in zip(before, slots, strict=True)),
        'sparse attention protection')
    require(stage[0]['ttft'] > .95 * before[0]['ttft'] and
            stage[3]['ttft'] <= .95 * before[3]['ttft'] and combined[4096] >= .02,
            'combined pilot missed first uncached 1K')
    return gain, decode, combined


def pilots():
    control = PARENT.http('pilot-quad', 'quad')
    before = PARENT.http('performance', 'quad')
    fixed, slots, stage = (pilot_http(v, RUN.read('pilot-' + v)) for v in SOURCE)
    return decisions(control, fixed, before[:6], slots, stage)


def numeric(obs, qsa, parent):
    require(qsa['binary'] == '8176fed2d149fe27db628a7bd40fc40c4419dd5a19dafa11bef189d7d4c71d9f'
            and qsa['result'] == '35B QSA passed 3 seeds, 25 lengths, single and paired slots',
            'QSA comparison')
    require(obs['binary'] == '5862fa21807e4d38f3363b2b937797f0139d0e1b1a3411599803868e4900a0bd'
            and parent['binary'] == QUAD['CAPTURE']
            and obs['capture'] == parent['capture'] == [
                'ordered_projection=pass cases=14', 'expert_decode=pass layers=3 lanes=6144',
                'layers=40 slots=2 first=11751 second=13 decode_equal=1']
            and len(obs['captures']) == 45 and obs['captures'] == parent['captures']
            and obs['comparison'] == parent['comparison']
            and all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'ordered capture or independent CPU reference')


def contracts():
    parent = (PARENT.HERE / 'contracts.txt').read_text().splitlines()
    require(len(set(parent[:-1])) == 61 and parent[-1] == '61 tests, 61 passed, 0 failed, 0 skipped'
            and (HERE / 'contracts.txt').read_text().splitlines() == parent, 'host contracts')
    lease('numeric-slots', RUN.read('numeric-slots-lease'))
    numeric(RUN.read('numeric-slots'), RUN.read('qsa'), PARENT.read('numeric-quad'))


def compare_tiers(before, after):
    decode = QUAD['pairs'](before, after, TIERS)
    regressions = []
    for tier in TIERS:
        a, b = ([r for r in seq if r['length'] == tier] for seq in (before, after))
        if b[0]['ttft'] > a[0]['ttft']:
            regressions.append(tier)
        require(decode[tier] >= .02 and b[0]['latency'] < a[0]['latency']
                and middle(b, 'latency') < middle(a, 'latency'), 'tier protection or target')
    return decode, regressions


def validation():
    lease('validation', RUN.read('validation-lease'))
    quality = RUN.OLD['read']('quality')
    for tag, items in [('small', quality[:9]), ('long', quality[9:])]:
        before, after = PARENT.http(tag, 'quad'), RUN.http(tag, 'slots')
        require(RUN.OLD['quality'](before, items) == RUN.OLD['quality'](after, items), 'retrieval')
    for tag in ('small', 'long', 'performance'):
        require(RUN.read(tag)['quota']['peak_bytes'] == PARENT.read(tag)['quota']['peak_bytes'],
                'CUDA peak charge')
    return compare_tiers(PARENT.http('performance', 'quad'), RUN.http('performance', 'slots'))


def check_counters(counters, done):
    require(counters['vllm:request_success_total'] == done
            and counters['vllm:prefix_cache_hits_total'] == 0
            and all(v == 0 for k, v in counters.items() if k.startswith('vllm:spec_decode_')),
            'speculative draft, prefix hit or concurrent request')


def plain_summary(reference, parent):
    require(reference['files'] == parent['files'] and len(reference['rows']) == 15,
            'plain input files')
    seen = set()
    for i, (actual, expected) in enumerate(zip(reference['rows'], parent['rows'], strict=True)):
        require(all(actual[k] == expected[k] for k in
                    ('length', 'index', 'kind', 'input_sha256', 'source_sha256')),
                'input identity')
        check_counters(actual['before'], i)
        check_counters(actual['after'], i + 1)
        row = actual['plain']
        require(0 < row['first_s'] < row['last_s'] <= row['elapsed_s'] < math.inf
                and math.isclose(255 / (row['last_s'] - row['first_s']), row['decode_tps'],
                                 rel_tol=1e-12)
                and row['prompt_tokens'] == actual['length'] and row['completion_tokens'] == 256
                and row['finish'] == 'length' and row['chunks'] >= 2
                and re.fullmatch('[a-f0-9]{64}', row['output_sha256'])
                and re.fullmatch(r'chatcmpl-[A-Za-z0-9_-]{1,128}', row['request_id'])
                and row['request_id'] not in seen, 'plain stream')
        seen.add(row['request_id'])
    targets = {}
    for n in (1024, 4096, 16384):
        rows = [r['plain'] for r in reference['rows'] if r['kind'] == 'measure' and r['length'] == n]
        require(len(rows) == 3, 'plain sample count')
        targets[n] = {}
        for metric in ('first_s', 'decode_tps', 'elapsed_s'):
            value = middle(rows, metric)
            require(value == reference['plain'][str(n)][metric], 'plain median')
            own = parent['q4t'][str(n)][metric]
            targets[n][metric] = own >= value if metric == 'decode_tps' else own <= value
    return targets


def plain():
    import hashlib
    parent = PARENT.read('natural')
    PARENT.reference_report(parent)
    guard = RUN.read('plain-lease')
    lease('plain', guard)
    info = RUN.read('plain-server')
    port = guard['command'][-1]
    require(info['closed'] is True and info['status'] in (-15, 0)
            and info['revision'] == 'b5e5f103d0413640b83981af5b9cb932fd0e6d53'
            and info['identity_unchanged'] is True
            and info['client'] == '9d61097e1370adf819536e0800a44a138dfa43293f9a1d1bd5430930e9f55ca1'
            and info['reference'] == 'ef7e3bafe626b3024417a609407e913d15195bacf8001d624a7095e48630ea7f'
            and info['controller'] == '21bb29e9eaa02c46354458fa6a92795986f90cfda58c7f74adf2cb94bc0a7136'
            and info['report'] == hashlib.sha256((HERE / 'plain.json').read_bytes()).hexdigest()
            and re.fullmatch('[a-f0-9]{64}', info['log']) and info['polls'] > 0
            and min(info['available_gib_min'], info['disk_gib_min']) >= 12
            and 0 < info['startup'] < info['elapsed'] <= 1200, 'plain controller')
    require(info['args'] == [
        'vllm', 'serve', '$MODEL', '--served-model-name', 'qwen4-35b-a3b', '--host', '127.0.0.1',
        '--port', port, '--max-model-len', '17664', '--max-num-seqs', '1',
        '--max-num-batched-tokens', '4096', '--dtype', 'bfloat16',
        '--gpu-memory-utilization', '0.70', '--kv-cache-memory-bytes', '6442450944',
        '--attention-backend', 'FLASHINFER', '--gdn-prefill-backend', 'cutedsl',
        '--compilation-config', '{"mode":3}', '--tokenizer-mode', 'qwen4', '--trust-remote-code',
        '--reasoning-parser', 'qwen4', '--language-model-only',
        '--engram-config', '{"cpu_offload":false,"disk_offload":false}'], 'plain launch')
    require(all(info['checks'][k] is True for k in (
        'v0.35.0rc1.dev502+g786ee5167', 'speculative_config=None', 'dtype=torch.bfloat16',
        'max_seq_len=17664', 'enforce_eager=False', 'Using CuteDSL GDN prefill kernel',
        'EngramConfig(cpu_offload=False, disk_offload=False',
        'MarlinExperts [w=nvfp4, a=none]', 'QWEN4_EXP_QSA_TRITON')), 'effective vLLM settings')
    return plain_summary(RUN.read('plain'), parent)


def verify():
    print('Separate pilot decisions', pilots())
    contracts()
    changes, missed = validation()
    print('Median decode changes by tier', changes)
    require(missed == [1024], 'unexpected first-request TTFT decision')
    print('NO_GO. First uncached TTFT increased at', missed)
    print('Qualified parent against non-speculative vLLM', plain())


if __name__ == '__main__':
    verify()
