"""Check ordered prefill against its immediate parent and the frozen reference."""
from pathlib import Path
import re
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
HC = runpy.run_path(str(HERE.parent / 'qwen4-35b-hc-20261230/verify.py'))
PARENT = HC['RUN']
RUN = HC['rules']()
RUN.HERE = HERE
ROOT = '$ENGINE/.q4t-work/short-35-20261230'
PROGRAM = {
    'look': '7b3b751e3db07bd8abc1d5ea67af71ffe7be0a2042399cb2e344886edbe869e1',
    'quad': '97f310e39c3336fad16c748b5aa6440f12977ed99e3fe458b91ac25a001dc3e6',
}
CAPTURE = '1509203c25eec23c5ccf4f5c5431037b7f363c4fb225e5f5a27fedeeb5c92d33'
RUN.PROGRAM.update(PROGRAM, expert=PROGRAM['quad'])
RUN.WORKSPACE.update(look='dd500840597d8589f7d9fa844ab9190ed29a599f',
                     quad='c0f90f4db87b1656f650f167645ee15d154ff192')
# Only this independent instance uses the paired #71 driver. The parent
# replay still requires the runner and executables used for the prior stage.
RUN.OLD['RUNNER'] = '83eafdd493e4a88f6ccec2f42a788d15726586aca240a6f3d8f81d8cb319d17c'
require = RUN.require


def lease(tag, record):
    variant = 'look' if tag == 'pilot-look' else 'quad'
    home = f'{ROOT}/{variant}/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state']
    if tag.startswith('pilot-'):
        args.extend(['python3', '-B', 'tools/evalscope/run_acceptance.py', '--mode',
                     'performance', '--perf-lengths', '1024', '--perf-repeats', '3',
                     '--binary', RUN.BUILD, '--model-dir', '$MODEL', '--qwen4-35b',
                     '--output', f'.q4t-work/{tag}/http', '--fixtures', RUN.FIXTURE,
                     '--reference', f'{RUN.ROOT}/wide/.q4t-work/pilot-wide/http/results.json'])
    else:
        script = {'numeric-quad': f'{RUN.ROOT}/verify-numeric.py',
                  'validation': f'{ROOT}/full-quad.py',
                  'natural': f'{ROOT}/natural-quad.py'}[tag]
        args.extend(['python3', '-IB', script])
        if tag == 'validation':
            args.append(PROGRAM['quad'])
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


def host_contracts(parent, initial, selected):
    known = [line for line in parent if line.startswith('[PASS] ')]
    missing = {'[PASS] chat_qwen4_moe_protocol_decode', '[PASS] chat_qwen4_moe_pinned_tiktoken'}
    require(len(set(known)) == len(known) == 61 and missing <= set(known)
            and selected == known + ['61 tests, 61 passed, 0 failed, 0 skipped'],
            'strict host selection')
    expected = [line.replace('[PASS]', '[SKIP]') + ': requires Q4T_QWEN4_MOE_MODEL'
                if line in missing else line for line in parent[:-1]]
    require(initial == expected + ['64 tests, 59 passed, 0 failed, 5 skipped'],
            'original enumeration')


def numeric(obs, parent):
    require(obs['binary'] == CAPTURE and parent['binary'] == HC['CAPTURE']['wide']
            and obs['capture'] == parent['capture'] == [
                'ordered_projection=pass cases=14', 'expert_decode=pass layers=3 lanes=6144',
                'layers=40 slots=2 first=11751 second=13 decode_equal=1']
            and len(obs['captures']) == 45 and obs['captures'] == parent['captures']
            and obs['comparison'] == parent['comparison']
            and all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'ordered capture or independent CPU reference')


def pairs(before, after, tiers):
    for series in (before, after):
        HC['single_stream'](series)
        RUN.OLD['performance'](series, tiers, 3)
        RUN.OLD['cache_paths'](series, quality=False)
    return RUN.OLD['comparison'](before, after, tiers)


def pilot(variant, before, after):
    pairs(before, after, [1024])
    first, second = (median(r['ttft'] for r in seq) for seq in (before, after))
    require((second <= .95 * first) == (variant == 'quad'), 'pilot decision')
    if variant == 'quad':
        require(all(b['latency'] < a['latency'] and b['ttft'] < a['ttft']
                    for a, b in zip(before, after)), 'pilot timing')


def pilots():
    host_contracts((PARENT.HERE / 'contracts.txt').read_text().splitlines(),
                   (HERE / 'contracts-enumerated.txt').read_text().splitlines(),
                   (HERE / 'contracts.txt').read_text().splitlines())
    before = PARENT.http('pilot-wide', 'wide')
    for variant in PROGRAM:
        tag = 'pilot-' + variant
        lease(tag, RUN.read(tag + '-lease'))
        pilot(variant, before, RUN.http(tag, variant))
        require(RUN.read(tag)['quota']['peak_bytes'] == 31509970464, 'pilot peak')
    lease('numeric-quad', RUN.read('numeric-quad-lease'))
    numeric(RUN.read('numeric-quad'), PARENT.read('numeric-wide'))


def compare_tiers(before, after):
    tiers = RUN.OLD['LENGTHS']
    decode = pairs(before, after, tiers)
    changes = {}
    for tier in tiers:
        a, b = (next(r for r in seq if r['length'] == tier) for seq in (before, after))
        require(b['ttft'] <= .95 * a['ttft'] and b['latency'] < a['latency'],
                'first uncached request')
        changes[tier] = (1 - b['ttft'] / a['ttft'], decode[tier])
    return changes


def validation():
    lease('validation', RUN.read('validation-lease'))
    quality = RUN.OLD['read']('quality')
    for tag, manifest in (('small', quality[:9]), ('long', quality[9:])):
        before, after = PARENT.http(tag, 'wide'), RUN.http(tag, 'quad')
        require(RUN.OLD['quality'](before, manifest) == RUN.OLD['quality'](after, manifest),
                'retrieval responses')
    for tag in ('small', 'long', 'performance'):
        require(RUN.read(tag)['quota']['peak_bytes'] == PARENT.read(tag)['quota']['peak_bytes'],
                'CUDA peak charge')
    return compare_tiers(PARENT.http('performance', 'wide'), RUN.http('performance', 'quad'))


def natural(before, after):
    PARENT.reference_report(before)
    target = RUN.reference_report(after)
    HC['same_responses'](before['rows'], after['rows'])
    require(before['server']['quota']['peak_bytes'] == after['server']['quota']['peak_bytes'],
            'natural CUDA peak charge')
    for n in ('1024', '4096', '16384'):
        a, b = before['q4t'][n], after['q4t'][n]
        require(b['first_s'] < a['first_s'] and b['elapsed_s'] < a['elapsed_s'],
                'natural prefill or end-to-end time')
    return target


def verify():
    pilots()
    print('First-request TTFT reduction and median decode change', validation())
    lease('natural', RUN.read('natural-lease'))
    print('Matched all vLLM timing targets', natural(PARENT.read('natural'), RUN.read('natural')))


if __name__ == '__main__':
    verify()
