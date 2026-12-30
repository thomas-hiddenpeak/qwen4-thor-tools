"""Replay the two ordered HC and decode candidates. No GPU or raw prompts."""
import importlib.util
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
PROGRAM = {
    'pair': 'c589cc365522d41c84aab2d1de40ea49a9b14942e41edf07d7d3c05383c99c99',
    'wide': '83795062c83d2639c9440c3cce848f4e5fee9f2a13aabf4415c460e784dbbc7a',
}
CAPTURE = {
    'pair': '08d22c9b1df61ccf05c3c0b67afddd742b10ca8168ef9dd846a996f86b1ec27b',
    'wide': '8dc2348f60733344fa1df0508c81155c81c4ba23a8e15c20af8743640b30b17c',
}
WORKSPACE = {
    'pair': '97d79fb052de02cda463445fc8d03b2ed7a09b5a',
    'wide': '616f2d726bf4461aed9227f482e87c85e82e5de1',
}


def rules():
    """Keep the historical verifier and its observations immutable."""
    source = HERE.parent / 'qwen4-35b-speed-20261230/verify.py'
    spec = importlib.util.spec_from_file_location('speed', source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASE = rules()
RUN = rules()
RUN.HERE = HERE
RUN.PROGRAM.update(PROGRAM)
RUN.WORKSPACE.update(WORKSPACE)
# The previous natural workload check refers to the final binary as 'expert'.
# Only the new instance uses this binding. BASE still checks the previous run.
RUN.PROGRAM['expert'] = PROGRAM['wide']
require = RUN.require


def phase_lease(tag, record):
    home = f'{RUN.ROOT}/wide/.q4t-work/{tag}/isolated-home'
    script = {'validation': 'full-hc.py', 'natural': 'natural-hc.py'}[tag]
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB', f'{RUN.ROOT}/{script}']
    if tag == 'validation':
        args.append(PROGRAM['wide'])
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


def host_contracts(before, current):
    expected = [x for x in before if x.startswith('[PASS] ')]
    passed = [x for x in current if x.startswith('[PASS] ')]
    skips = [x.split(':')[0] for x in current if x.startswith('[SKIP] ')]
    require(len(expected) == len(set(expected)) == 61 and passed == expected
            and skips == ['[SKIP] model_config_parse_real', '[SKIP] flash_checkpoint_standard',
                          '[SKIP] flash_checkpoint_legacy']
            and len(current) == 65 and current[-1] == '64 tests, 61 passed, 0 failed, 3 skipped',
            'original host contracts and disclosed skips')


def numeric(variant, obs, baseline):
    cases = {'expert': 11, 'pair': 13, 'wide': 14}[variant]
    binary = BASE.CAPTURE['expert'] if variant == 'expert' else CAPTURE[variant]
    require(obs['binary'] == binary and obs['capture'] == [
        f'ordered_projection=pass cases={cases}', 'expert_decode=pass layers=3 lanes=6144',
        'layers=40 slots=2 first=11751 second=13 decode_equal=1']
        and len(obs['captures']) == 45 and obs['captures'] == baseline['captures']
        and obs['comparison'] == baseline['comparison']
        and all(0 <= obs['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
        'ordered numerical contract')


def single_stream(rows):
    end = 0
    for row in rows:
        timing = row['timing']
        start = timing['start_monotonic_seconds']
        require(end <= start < timing['end_monotonic_seconds'], 'single-stream order')
        end = timing['end_monotonic_seconds']


def pilot_gain(variant, before, after):
    require(len(before) == len(after) == 3, 'pilot request count')
    single_stream(before)
    single_stream(after)
    gain = RUN.OLD['comparison'](before, after, [1024])[1024]
    first, second = (median(r['ttft'] for r in series) for series in (before, after))
    require(gain >= .05 and (variant != 'pair' or second <= first * .97)
            and all(b['latency'] < a['latency'] for a, b in zip(before, after)),
            'pilot thresholds')


def pilots():
    host_contracts((BASE.HERE / 'contracts.txt').read_text().splitlines(),
                   (HERE / 'contracts.txt').read_text().splitlines())
    rows = BASE.http('pilot-expert', 'expert')
    baseline = BASE.read('numeric-expert')
    BASE.lease('numeric-expert', 'expert', BASE.read('numeric-expert-lease'))
    numeric('expert', baseline, BASE.OLD['read']('numeric'))
    for variant in PROGRAM:
        pilot, profile, capture = (f'{k}-{variant}' for k in ('pilot', 'profile', 'numeric'))
        for tag in (pilot, profile, capture):
            RUN.lease(tag, variant, RUN.read(tag + '-lease'))
        next_rows = RUN.http(pilot, variant)
        pilot_gain(variant, rows, next_rows)
        for tag in (pilot, profile):
            require(RUN.read(tag)['quota']['peak_bytes'] == 31509970464,
                    'pilot or diagnostic memory')
        RUN.timings(profile)
        RUN.OLD['comparison'](rows, RUN.http(profile, variant), [1024])
        numeric(variant, RUN.read(capture), baseline)
        rows = next_rows


def compare_tiers(before, after):
    tiers = RUN.OLD['LENGTHS']
    for rows in (before, after):
        single_stream(rows)
        RUN.OLD['performance'](rows, tiers, 3)
        RUN.OLD['cache_paths'](rows, quality=False)
    gains = RUN.OLD['comparison'](before, after, tiers)
    for length, gain in gains.items():
        first, second = (next(r for r in seq if r['length'] == length)
                         for seq in (before, after))
        require(gain >= .08 and second['ttft'] < first['ttft'], 'tier thresholds')
    require(all(b['latency'] < a['latency'] for a, b in zip(before, after)),
            'request latency')
    return gains


def validation():
    phase_lease('validation', RUN.read('validation-lease'))
    quality = RUN.OLD['read']('quality')
    for tag, manifest in (('small', quality[:9]), ('long', quality[9:])):
        before = BASE.http(tag, 'expert')
        after = RUN.http(tag, 'wide')
        require(RUN.OLD['quality'](before, manifest) == RUN.OLD['quality'](after, manifest),
                'retrieval responses')
    for tag in ('small', 'long', 'performance'):
        before, after = BASE.read(tag), RUN.read(tag)
        require(before['quota']['peak_bytes'] == after['quota']['peak_bytes'],
                'CUDA peak charge')
    return compare_tiers(BASE.http('performance', 'expert'), RUN.http('performance', 'wide'))


def same_responses(before, after):
    def identity(r):
        return (r['entry'], r['input_sha256'], r['q4t']['output_sha256'])
    require(len(before) == len(after) == 15
            and all(identity(a) == identity(b) for a, b in zip(before, after)),
            'natural response identity')


def verify():
    pilots()
    print('Ordered five-tier decode gains', validation())
    phase_lease('natural', RUN.read('natural-lease'))
    before = BASE.read('natural')
    after = RUN.read('natural')
    BASE.reference_report(before)
    target = RUN.reference_report(after)
    same_responses(before['rows'], after['rows'])
    require(before['server']['quota']['peak_bytes'] == after['server']['quota']['peak_bytes'],
            'natural CUDA peak charge')
    print('Matched all vLLM timing targets', target)


if __name__ == '__main__':
    verify()
