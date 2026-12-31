"""Replay the ordinary 35B partial-sum peak pilot and cancellation checks."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct
import subprocess

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-prefix-burst-20261231'
PRIOR = runpy.run_path(str(HERE.parent / 'qwen4-35b-projection-band-20261231/verify.py'))
ROUND, BASE, RUN, TILES = (PRIOR[k] for k in ('ROUND', 'BASE', 'RUN', 'TILES'))
require = RUN.require
PILOT = 'pilot-peakguard'
NUMERIC = 'numeric-peakguard'
PARENT = 'eed1ec54a0ea924fe4b0c755242759960964de67'
SOURCE = '27601faf514269be88034cb3582209e3ec0fb7b7'
WORKSPACE = '7df26f4317b0cd2d9b328ba8a300530cbb558ac0'
PROGRAM = 'a01d04403125ccb0087b4522bee513a890159a30031984b0767f06fcefceaac6'
CAPTURE = '8f23e77d510d15e140db1344f0c45c50d87eac0938abc6a0ffaa21604f6ec487'
PROBE = '212b8a3fde26dd9acb73082decc4f7f0f358b492851fd61bb7ffd6af5e0347ce'
FLAG = 'Q4T_STUDY_PREFIX_PEAK'
MARKER = '[study] prefix_peak=1 k=2048 sample=16 tile=64'
FILES = {
    'include/q4t/model/linear.h': '449e251a5fbcd438ac4cbfb98ef240544615afb11fe2a9be2313f86856b1cae9',
    'src/model/ordered_projection.cu': 'd0ad1c87035157c019c59455f775c5412d9c4b1eeb305d01e1d9e0a3a05eebe7',
    'src/model/projection_peak.cuh': 'e2efb7454126757d77c7390d8dac8875e27894a5a2ddfb373ce8c7d913770d75',
}
PINS = {
    'numeric-peakguard-lease.json': '8f19cbf20a0f00a529dd2c7740bb8d8b2bd0dc3a7f0204fa56ca879633a46c5a',
    'numeric-peakguard-queries.jsonl': '0f5d1441f40b52c617edbdb4685f5823dc325d05daa1086418c5b0e617708321',
    'numeric-peakguard-window.json': '5c03e0d5efafb0f3800508fc029ab50ab5377c3dec9657efb0ec7403f65ac82d',
    'numeric-peakguard.json': '1dd242fedeed827f8539afbb56edf52d919b633a9ff2949da74ac0323946eedd',
    'pilot-peakguard-lease.json': 'd6f7d07671ec44e8b9cd8c038e5546bf4168c716dd3aca3f68758c25e3e2aeed',
    'pilot-peakguard-modes.json': '4025b591906c645738b08cfdf9b22c8cd5ca340633c1d28aca9992957de1564e',
    'pilot-peakguard-queries.jsonl': 'c75cbc30b5bbfb767482015d4865a379a60e451cac673216f9ea32bc2e0f9dd4',
    'pilot-peakguard-window.json': '75b1dde925d8cb47f7b794d30ea5970e8c3cada223a95dd6bc26883dcd6d6887',
    'pilot-peakguard.json': 'b436d0725582c3e630a96c4d8e1ab3ad4bdfe72db8f9db3a95ef1d71991582b8',
    'probe.cu.in': 'e72aa9689a0d5de6fab57429d324c8a5b961199f1663a4204eb0c9e9d963d4bd',
    'pilot-burst-modes.json': 'a58d2ba705f21d11612353479b04ab6878f6c9488411a29e23920c5fd6df46a9',
    'pilot-burst.json': 'b92a737ab8c1db93b61572722fc6eeee5f6ecb54d07de46f2aa1ff278ceb4d4b',
}


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    require(git('rev-parse', SOURCE + '^').decode().strip() == PARENT, 'research parent')
    delta = set(git('diff', '--name-only', PARENT, SOURCE).decode().splitlines())
    require(delta == FILES.keys() | {'docs/STATUS.md', 'docs/log/2026-12-31.md'}, 'scope')
    for path, digest in FILES.items():
        require(sha256(git('show', SOURCE + ':' + path)).hexdigest() == digest, path)


def check_programs(root):
    for name, expected_hash in [('q4t', PROGRAM), ('probe', PROBE), ('q4t_text_capture', CAPTURE)]:
        require(sha256((root / 'peakguard-program' / name).read_bytes()).hexdigest()
                == expected_hash, name)


def read(tag):
    return json.loads((HERE / f'{tag}.json').read_bytes())


def expected(tag, port):
    old = 'pilot-screen' if tag == PILOT else 'numeric-screen'
    return [arg.replace(old, tag).replace('/round/', '/peakguard/')
            .replace('round-numeric.py', 'peakguard-numeric.py').replace(ROUND['FLAG'], FLAG)
            .replace('/balance/.q4t-work/pilot-balance/', '/burst/.q4t-work/pilot-burst/')
            for arg in ROUND['command'](old, port)]


def lease(tag, previous, pid, rows):
    record = read(tag + '-lease')
    start, stop = read(tag + '-window')
    raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    lo, hi = start['monotonic'], stop['monotonic']
    finished = record['finished']
    port = record['command'][-1]
    seconds, count = (520, 115) if tag == PILOT else (600, 50)
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == finished['pid'] > 0
            and previous < lo < hi <= finished['monotonic'] <= lo + seconds
            and type(record['child_returncode']) is int and record['child_returncode'] == 0
            and stop['status'] == record['status'] == 'COMPLETED'
            and record['retained_samples_sha256'] == sha256(raw).hexdigest()
            and record['poll_interval_seconds'] == 1
            and port.isdecimal() and 0 < int(port) < 65536
            and record['command'] == expected(tag, port), 'stage, order or outcome')
    ROUND['monitor'](record, samples, lo, hi, count)
    gdn = TILES['GDN']
    gdn['ordered_pids'](samples, lo, hi, [pid])
    gdn['monitor_session'](record, samples)
    if tag == PILOT:
        gdn['check_coverage'](samples, [(pid, rows)])
        BASE['JOINT']['check_window']([start, stop], record, seconds, rows)
    return finished['monotonic'], port


def mode(data, log):
    require(log['source'] == SOURCE and log['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and data['server_log_sha256'] == log['server_log_sha256']
            == 'eea2c883020c6f32df883d9c75c472d01b1315f1864a5919383193233299b67c'
            and data['results_sha256'] == 'a09803304013a853ae42ff42fcd4dbf1c590c854467a67ba4a9d8c890545ba37'
            and log['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and log['study'] == [MARKER] and '--no-mtp' in data['server']['argv']
            and data['server']['effective_q4t_environment'] == {FLAG: '1'}
            and sorted(log['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'source, ordinary mode or instrumentation')


def http(data, base, port):
    args = list(base['server']['argv'])
    args[5] = port
    require(base['binary'] == 'b9eb38ab3fb98c62b04801d199b4ff1e1d41dce06ed827bfc18f0da3e9ef6e64'
            and base['workspace'] == 'cd3e9b079b010fd3e7ce7c52dabf3297953ac568'
            and base['results_sha256'] == 'df503f612eb17eb650814879d5784c4a0d584f4dd236d4e7062bd39b55ad0963'
            and data['server'] == dict(base['server'], argv=args, effective_q4t_environment={FLAG: '1'})
            and data['exit']['http_output_checks_passed'] is True
            and data['exit']['performance_acceptance'] is False, 'HTTP contract')
    TILES['check_plan'](data, base, False)
    for run in (base, data):
        rows = run['rows']
        RUN.OLD['cleanup'](run)
        RUN.OLD['performance'](rows, [1024, 4096], 3)
        RUN.OLD['cache_paths'](rows, quality=False)
        BASE['STAGING']['HC']['single_stream'](rows)
        TILES['check_streams'](rows)
    require(BASE['ARENA']['peak'](base, data) == 0
            and data['reservation'][-1]['plan_sha256'] == base['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289
            and len({r['response_id'] for r in data['rows'] + base['rows']}) == 12, 'peak or repeated ID')
    for r, ref in zip(data['rows'], base['rows'], strict=True):
        require(all(r[k] == ref[k] for k in ('length', 'prompt_sha256', 'output_sha256')),
                'retained input and output')
    return decision(base['rows'], data['rows'])


def decision(before, after):
    misses = ROUND['decisions'](before, after)
    for tier in (1024, 4096):
        a, b = (ROUND['metrics'](rows, tier) for rows in (before, after))
        if b['decode'] < a['decode']:
            misses.append((tier, 'decode'))
    require(misses == [(1024, 'TTFT'), (1024, 'first'), (1024, 'total'),
                       (4096, 'TTFT'), (4096, 'first')], 'pilot decision')
    return misses


def numeric(data, base):
    require(data['workspace'] == WORKSPACE and data['probe_marker'] == data['study'] == [MARKER]
            and data['driver'] == '93d7d0468e8177a8c109da0025e97666851d71599f3e8028bc332cb360975cd0'
            and data['reference'] == '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f'
            and len(set(data['pid'].values())) == 3 and set(data['pid']) == {'reference', 'probe', 'capture'}
            and all(type(x) is int and x > 0 for x in data['pid'].values()), 'numerical process identity')
    comp = data['comparison']
    require(data['binary'] == CAPTURE
            and data['probe'] == PROBE
            and data['study'] == [MARKER] and base['binary'] == BASE['CAPTURE']
            and data['capture'] == ['ordered_projection=pass cases=24', base['capture'][2], base['capture'][-1]]
            and len(data['captures']) == 45 and data['captures'] == base['captures']
            and comp == base['comparison']
            and comp['first'] == comp['native_first'] == 11751
            and comp['second'] == comp['native_second'] == 13
            and all(0 <= comp[k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'short capture or CPU gate')
    cases = data['cases']
    check_cases(cases)
    require(data['assessment'] == dict(changed=[], reference_returncode=0, probe_misses=0),
            'numerical verdict')


CASES = [
    ('short', 5, 8192, 40, 5754, 2254, 0),
    ('tail', 257, 4096, 959, 148929, 59382, 0),
    ('tile', 512, 8192, 3795, 591215, 237011, 0),
    ('half_ulp', 128, 4096, 114688, 262144, 245760, 0),
    ('narrow', 65, 1024, 64, 9437, 3798, 0),
    ('signed', 64, 1024, 65536, 65536, 65536, 0),
    ('grouped', 64, 1024, 65536, 65536, 0, 65536),
    ('shifted', 128, 1024, 131072, 131072, 0, 131072),
    ('repeated', 32, 1024, 32768, 32768, 2048, 30720),
]
FIELDS = ('label', 'm', 'n', 'raw', 'redo', 'final_redo', 'final_misses')


def check_cases(cases):
    expected = [dict(zip(FIELDS, values, strict=True), missed=0) for values in CASES]
    require(cases == expected and all(type(v) is int for row in cases
                                      for k, v in row.items() if k != 'label'), 'probe outcomes')
    random = [r for r in cases if r['label'] in ('short', 'tail', 'tile', 'narrow')]
    count = sum(r['m'] * r['n'] for r in random)
    print('random coordinates', count, 'final-only and sampled redo counts',
          sum(r['final_redo'] for r in random), sum(r['redo'] for r in random))


def cancellation(products, sign, sample):
    # Every BF16 product in these fixtures is exact. Emulate ordered
    # binary32 addition, not the GPU MMA reduction or its error bound.
    total = peak = 0
    for i, x in enumerate(products, 1):
        total = struct.unpack('f', struct.pack('f', total + sign * x))[0]
        if i % sample == 0:
            peak = max(peak, abs(total))
    return total, peak


def check_ties(sample):
    require(sample == 16, 'MMA observation interval')
    for sign in (1, -1):
        for offset in range(64):
            values = ([0] * offset + [1] * 256 + [2**-16] * (1552 - offset)
                      + [-1] * 239 + [-.9375])
            ordered, peak = cancellation(values, sign, sample)
            require(len(values) == 2048 and ordered == sign * 16.0625
                    and peak == 256 and round(ordered * 8) == sign * 128, 'shifted tie')
        for repeats in range(16, 32):
            cycle = [1] * 16 + [2**-20] * 32 + [-1] * 16
            values = cycle * repeats + [0] * (64 * (31 - repeats)) + [.5, 2**-9] + [0] * 62
            ordered, peak = cancellation(values, sign, sample)
            require(len(values) == 2048 and ordered == sign * (.5 + 2**-9)
                    and round(ordered * 256) == sign * 128 and peak == 16
                    and cancellation(values, sign, 64) == (ordered, abs(ordered)), 'repeated tie')


def check_scope(names):
    evidence = {name for name in PINS if not name.startswith('pilot-burst')}
    metadata = {'README.md', 'SHA256SUMS', 'change-validation.json', 'verify.py', '__pycache__'}
    require(set(names) - metadata == evidence, 'missing or extra evidence')


def verify():
    check_scope(path.name for path in HERE.iterdir())
    for name, digest in PINS.items():
        path = (CONTROL if name.startswith('pilot-burst') else HERE) / name
        require(sha256(path.read_bytes()).hexdigest() == digest, name)
    data, log = read(PILOT), read(PILOT + '-modes')
    mode(data, log)
    end, port = lease(PILOT, 0, log['pid'], data['rows'])
    parent = json.loads((CONTROL / 'pilot-burst.json').read_bytes())
    baseline = json.loads((CONTROL / 'pilot-burst-modes.json').read_bytes())
    require(baseline['source'] == '66a04789c0442a8994dd20195a5697b114c0dcff'
            and baseline['workspace'] == parent['workspace']
            and baseline['server_log_sha256'] == parent['server_log_sha256']
            and baseline['lines'] == log['lines'] and not parent['server']['effective_q4t_environment']
            and '--no-mtp' in parent['server']['argv'], 'ordinary control')
    misses = http(data, parent, port)
    result = read(NUMERIC)
    lease(NUMERIC, end, result['pid']['capture'], [])
    numeric(result, RUN.read(BASE['NUMERIC']))
    check_ties(16)
    print('NO_GO', misses, 'sampled numeric misses', result['assessment']['probe_misses'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
