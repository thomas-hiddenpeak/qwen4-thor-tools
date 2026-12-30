"""Replay the rejected ordinary 35B wide-projection study on Thor."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

HERE = Path(__file__).resolve().parent
TILES = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-tiles-20261231/verify.py'))
ROUND = runpy.run_path(str(HERE.parent / 'qwen4-35b-rounding-20261231/verify.py'))
BASE = ROUND['BASE']
RUN = BASE['RUN']
require = RUN.require
PILOT = 'pilot-projband'
NUMERIC = 'numeric-projband'
SOURCE = 'f3045d4a7fe62653ed9330d574433d01082993d5'
WORKSPACE = '32de163342eef27ab0ebc111e69e90b29abedd57'
PROGRAM = '8a15330d43de6cfbad1e300d9e257c7be82e4eb977eb2b7595f8580a72a882f0'
FLAG = 'Q4T_STUDY_PROJECTION_BAND'
MARKER = '[study] projection_band=1 k=2048 chunk=512 tile=64'


def read(tag):
    return json.loads((HERE / f'{tag}.json').read_bytes())


def expected_layout():
    groups = {
        ('GDN', 'linear_attn'): dict(in_proj_qkv=[8192, 2048], in_proj_z=[4096, 2048],
                                    in_proj_a=[32, 2048], in_proj_b=[32, 2048], out_proj=[2048, 4096]),
        ('QSA', 'self_attn'): {'q_proj': [8192, 2048], 'k_proj': [512, 2048],
                               'v_proj': [512, 2048], 'indexer.index_qk_proj': [640, 2048],
                               'o_proj': [2048, 4096]},
        ('MoE', 'mlp'): {'gate': [256, 2048], 'shared_expert.down_proj': [2048, 512],
                         'shared_expert.gate_proj': [512, 2048], 'shared_expert.up_proj': [512, 2048]},
    }
    for path in ('attn', 'mlp'):
        groups['HC', path + '_hyper_connection'] = dict(
            input_mix_weight_down=[256, 8192], input_mix_weight_up=[8192, 256],
            block_inject_weight=[4, 8192])
    full = list(range(3, 40, 4))
    layers = {'QSA': full, 'GDN': [i for i in range(40) if i not in full]}
    layout = {f'{prefix}.{name}': dict(group=group, shape=shape,
                                        layers=layers.get(group, list(range(40))))
              for (group, prefix), weights in groups.items() for name, shape in weights.items()}
    return layout


def workload(summary):
    require(summary['revision'] == 'b5e5f103d' and summary['dtype'] == 'BF16'
            and summary['config'] == 'a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7'
            and summary['index'] == 'd9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c',
            'model identity')
    layout = expected_layout()
    require(summary['layout'] == layout, 'model dimensions or layers')
    counts = Counter()
    selected = 0
    for name, entry in layout.items():
        n, k = entry['shape']
        fmas = n * k * len(entry['layers'])
        counts[entry['group']] += fmas
        # The two 512-row shared matrices are contiguous in one 1024-row call.
        if k == 2048 and (n in (8192, 4096) or name.startswith('mlp.shared_expert.')):
            selected += fmas
    require(counts == dict(GDN=1010565120, HC=338165760, QSA=285736960, MoE=146800640)
            and selected == 1006632960, 'projection work')
    return counts.total(), selected


def expected(tag, port):
    old = 'pilot-screen' if tag == PILOT else 'numeric-screen'
    return [arg.replace(old, tag).replace('/round/', '/projband/')
            .replace('round-numeric.py', 'projband-numeric.py').replace(ROUND['FLAG'], FLAG)
            for arg in ROUND['command'](old, port)]


def lease(tag, previous, pid, rows):
    record = read(tag + '-lease')
    start, stop = read(tag + '-window')
    raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    lo, hi = start['monotonic'], stop['monotonic']
    finished = record['finished']
    port = record['command'][-1]
    code, seconds, count = (0, 520, 117) if tag == PILOT else (2, 600, 49)
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == finished['pid'] > 0
            and previous < lo < hi <= finished['monotonic'] <= lo + seconds
            and type(record['child_returncode']) is int and record['child_returncode'] == code
            and stop['status'] == record['status'] == ('COMMAND_FAILED' if code else 'COMPLETED')
            and record['retained_samples_sha256'] == sha256(raw).hexdigest()
            and record['poll_interval_seconds'] == 1
            and port.isdecimal() and 0 < int(port) < 65536
            and record['command'] == expected(tag, port), 'stage, order or outcome')
    ROUND['monitor'](record, samples, lo, hi, count)
    gdn = TILES['GDN']
    gdn['ordered_pids'](samples, lo, hi, [pid])
    if tag == PILOT:
        gdn['monitor_session'](record, samples)
        gdn['check_coverage'](samples, [(pid, rows)])
        BASE['JOINT']['check_window']([start, stop], record, seconds, rows)
    return finished['monotonic'], port


def mode(data, log):
    require(log['source'] == SOURCE and log['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and data['server_log_sha256'] == log['server_log_sha256']
            == '6234ea7cda34cf89df063281fddd2812501776fe2c4497ab587fdb7e56836ae3'
            and data['results_sha256'] == 'fa291719a1a0a330120de5a8c64e306e6a315e2dce89ada1d5edb3f2d99e07f1'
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
    require(base['binary'] == BASE['PROGRAM'] and base['workspace'] == BASE['WORKSPACE']
            and base['results_sha256'] == 'ed0657a5a830121ef1c289e441a8cbb1f7d1d5be940747fb84032be99557f5ba'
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
            and len({r['response_id'] for r in data['rows']}) == 6, 'peak or repeated ID')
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
    require(misses == [(4096, 'total'), (1024, 'decode'), (4096, 'decode')], 'pilot decision')
    return misses


def counterexample(case):
    # Unit weights. Each tiny add at 256 is a binary32 tie. The exact
    # ordered sum is a BF16 tie. Check both signs, not a random sample.
    def fp32(x):
        return struct.unpack('f', struct.pack('f', x))[0]

    for sign in (1, -1):
        partial = 0
        for x in [1] * 256 + [2**-16] * 1552 + [-1] * 239 + [-.9375]:
            partial = fp32(partial + sign * x)
        value = fp32(sign * case['estimate'])
        radius = abs(value) * 2**-14
        require(partial == sign * 16.0625 and case['index'] == 0 and case['estimate'] == 16.0861816
                and round(partial * 8) / 8 == sign * case['expected'] == sign * 16
                and round(value * 8) / 8 == sign * case['observed'] == sign * 16.125
                and abs(partial) < abs(value) - radius < abs(value) + radius < 16.1875,
                'grouped cancellation counterexample')


def numeric(data, base):
    require(data['workspace'] == WORKSPACE and data['probe_marker'] == data['study'] == [MARKER]
            and data['driver'] == '9a493e17e0d3f4ea9e37e55bb3224d4298c8aae474a1ffecf77706dadfdec73f'
            and data['reference'] == '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f'
            and len(set(data['pid'].values())) == 3 and set(data['pid']) == {'reference', 'probe', 'capture'}
            and all(type(x) is int and x > 0 for x in data['pid'].values()), 'numerical process identity')
    comp = data['comparison']
    require(data['binary'] == '7b9d2e78251a906e2bea9c0b572e239cd055b0d8b8af2c57866c6d2eb67454cf'
            and data['probe'] == '52ec643cc218f923292cfbd814c30b239a513ea2e275cecf6de572049615ff40'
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
    require(data['assessment'] == dict(changed=[], reference_returncode=0, probe_misses=65536),
            'numerical failure')


def check_cases(cases):
    columns = ('label', 'm', 'n', 'raw', 'redo', 'missed', 'broad')
    require([tuple(r[k] for k in columns) for r in cases] == [
        ('short', 5, 8192, 40, 2254, 0, 40496),
        ('tail', 257, 4096, 959, 59382, 0, 1040902),
        ('tile', 512, 8192, 3795, 237011, 0, 4147323),
        ('half_ulp', 128, 4096, 114688, 245760, 0, 524288),
        ('narrow', 65, 1024, 64, 3798, 0, 65841),
        ('signed', 64, 1024, 65536, 65536, 0, 65536),
        ('grouped', 64, 1024, 65536, 0, 65536, 65536),
    ], 'operator cases or correction counts')
    counterexample(cases[-1])


def verify():
    work = workload(read('workload'))
    data, log = read(PILOT), read(PILOT + '-modes')
    require(sha256((HERE / (PILOT + '.json')).read_bytes()).hexdigest()
            == '97a5b1132f7cdc8fc18db2b6d4ae899eb8ac84c98d2fbc1640874dbce8529287',
            'original pilot timings')
    mode(data, log)
    end, port = lease(PILOT, 0, log['pid'], data['rows'])
    base = RUN.read(BASE['PILOT'])
    BASE['mode'](base, RUN.read('capabilities')[BASE['PILOT']])
    misses = http(data, base, port)
    result = read(NUMERIC)
    lease(NUMERIC, end, result['pid']['capture'], [])
    require(sha256((HERE / 'probe.cu.in').read_bytes()).hexdigest()
            == 'ecacf647f6b20db419592d0344847f202c5945d4e69c9128ebe08e65da847213', 'probe source')
    numeric(result, RUN.read(BASE['NUMERIC']))
    print('NO_GO', misses, 'grouped misses', result['assessment']['probe_misses'],
          'FMA total and selected', work)


if __name__ == '__main__':
    verify()
