"""Replay the ordinary single-row cooperative refill on Thor."""

from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
TILES = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-tiles-20261231/verify.py'))
TIMING = runpy.run_path(str(HERE.parent / 'qwen4-35b-hc-row-20261231/verify.py'))
GDN = TILES['GDN']
PARENT = TILES['BASE']
RUN = PARENT['RUN']
require = RUN.require
TAG = 'pilot-rowlead'
MIX = 'pilot-rowmix'
IDENTITY = {
    'rowlead': ('1094d2ea6c3e97d705f3d1682e08a53f0d16337e',
                '79a2a28673540b1202119dcf34300dd323503755',
                'b0b6615f23107aa5f1bab4d81d2436bb306642a7f02b98a5c91f880efb7acd6d'),
    'rowmix': ('bbd73e8998938730b353c0355df6bc4d511028b7',
               'e6be15b364eb72e1227f6de6b9639cc94a857731',
               '9aa1e9bd38c9e6d1e2f39d395f6ab38f624a78b8f9e6e7a1d9c6e7d97cf9b51d'),
}
SCHEDULES = {
    'rowlead': 'ae2a37360d4b733268f9f8b8bd65d27bebbe8e0b20f8747a4e81cc3f02899e2e',
    'rowmix': '885baa5e93554b348db098d17208d0f78ae110ae28eb7f85ce4839d240199301',
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def lease(tag, receipt, rows, seconds, pid):
    window = read(tag + '-window')
    raw = (HERE / (tag + '-queries.jsonl')).read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    GDN['monitor_session'](receipt, samples)
    require(receipt['retained_samples_sha256'] == sha256(raw).hexdigest()
            and receipt['retained_samples'] == len(samples)
            and receipt['lock_path'] == 'gpu-exclusive.lock'
            and receipt['external_lease'] is False and receipt['performance_acceptance'] is False
            and receipt['poll_interval_seconds'] == 1.0 and receipt['compute_backend'] == 'nvml'
            and receipt['status'] == 'COMPLETED'
            and type(receipt['child_returncode']) is int and receipt['child_returncode'] == 0,
            'lease identity or status')
    PARENT['JOINT']['check_window'](window, receipt, seconds, rows)
    GDN['ordered_pids'](samples, window[0]['monotonic'], window[1]['monotonic'], [pid])
    if rows:
        GDN['check_coverage'](samples, [(pid, rows)])
    port = receipt['command'][-1]
    require(port.isdecimal() and 0 < int(port) < 65536, 'command port')
    return port


def check_mode(data, info, variant):
    require((info['source'], info['workspace'], data['binary']) == IDENTITY[variant]
            and data['workspace'] == IDENTITY[variant][1]
            and data['server_log_sha256'] == info['server_log_sha256']
            and info['lines'] == TIMING['read'](TIMING['TAG'] + '-modes')['lines']
            and sorted(info['projections']) == sorted(PARENT['ARENA']['PROJECTIONS'])
            and '--no-mtp' in data['server']['argv']
            and not data['server']['effective_q4t_environment']
            and not data['server']['removed_environment'], 'pilot identity and no-MTP mode')


def control():
    parent = RUN.read(PARENT['PILOT'])
    PARENT['mode'](parent, RUN.read('capabilities')[PARENT['PILOT']])
    return parent


def check_code(meta, variant):
    require(meta['binary'] == IDENTITY[variant][2]
            and set(meta['kernels']) == {'Gdn', 'Moe', 'Qsa', 'Wide'},
            'kernel coverage')
    for name, k in meta['kernels'].items():
        slots = k['refill']
        require(k['reg'] == {'Gdn': 144, 'Moe': 140, 'Qsa': 142, 'Wide': 144}[name]
                and k['local'] == k['stack'] == 0 and k['shared'] == 10240 and k['ffma'] == 64
                and len(set(slots)) == len(slots) == 8 and sorted(slots) == slots
                and 0 < slots[0] < slots[-1] < k['commit'] < k['first_fma'],
                'spill or refill schedule')


def pilot(tag, reference, seconds, tiers):
    template = control()
    data, info, record = read(tag), read(tag + '-modes'), read(tag + '-lease')
    check_mode(data, info, tag.split('-', 1)[1])
    require((data['results_sha256'], data['server_log_sha256']) == RAW[tag], 'raw HTTP identity')
    rows = data['rows']
    port = lease(tag, record, rows, seconds, info['server_pid'])
    args = list(template['server']['argv'])
    args[5] = port
    require(data['server'] == dict(template['server'], argv=args)
            and record['command'] == [*TILES['pilot_command'](tag), port]
            and len({r['response_id'] for r in rows}) == 3 * len(tiers), 'matching pilot')
    TILES['check_plan'](data, template, tag.startswith('cold-'))
    TILES['check_streams'](rows)
    RUN.OLD['cleanup'](data)
    require(PARENT['ARENA']['peak'](reference, data) <= 0
            and data['reservation'][-1]['plan_sha256'] == reference['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA peak or release')
    result = TILES['RULES']['decode_decision'](reference['rows'], rows, tiers)
    require(json.loads(json.dumps(result, allow_nan=False)) == read(tag + '-result'), 'decision')
    return result['misses']


def schedules():
    kernels = []
    for variant, expected in SCHEDULES.items():
        path = HERE / (variant + '-instructions.json')
        raw = path.read_bytes()
        meta = json.loads(raw)
        require(sha256(raw).hexdigest() == expected, 'assembly record identity')
        check_code(meta, variant)
        kernels.append(meta['kernels'])
    require(kernels[0] == kernels[1], 'ordered projection code changed between pilots')


def outcome(tag, misses):
    require(misses == EXPECTED[tag], 'unexpected stage outcome')
    print(tag, 'NO_GO' if misses else 'PASS', misses)


def check_order(tags):
    times = [read(tag + '-window') for tag in tags]
    require(all(a[1]['monotonic'] < b[0]['monotonic'] for a, b in zip(times, times[1:])),
            'out-of-order or overlapping pilots')


RAW = {
    TAG: ('9db9140dcc1b7b207f03b971f159f6e45917a60dc39f4f607b2212a26587fd91',
          'cc84f05fc5ce685574ac1443dafe232b5cfbaea72982d4fe2cfc0f50d4d8d65c'),
    MIX: ('0248ca6f6f665c08dc70457d97be2f2a540ec031f8eb82e56dcc80b9f077fe25',
          'c1626541ae23a65b89e896a306cb639c748f0bf6fc51cd3308176ebe312605e0'),
    'cold-rowmix': ('6d5c6c8584fb2345768f0ce1c1a34924a20cb382749150f74faf0bd497b38f3d',
                    'e9ea487a669a669326d3b9f3724e7bed13127c3ee28faeb4c85697979e3ea69f'),
}
EXPECTED = {TAG: [(1024, 'decode'), (4096, 'decode')], MIX: [], 'cold-rowmix': [(45056, 'decode')]}


def scope(folder):
    TILES['check_scope'](folder, list(RAW), [v + '-instructions.json' for v in SCHEDULES])


def verify():
    scope(HERE)
    schedules()
    check_order(list(RAW))
    parent = control()
    require(parent['results_sha256'] ==
            'ed0657a5a830121ef1c289e441a8cbb1f7d1d5be940747fb84032be99557f5ba',
            'accepted short control')
    for tag in (TAG, MIX):
        outcome(tag, pilot(tag, parent, 520, [1024, 4096]))
    control_tag = TILES['CONTROL']
    require(not TILES['pilot'](control_tag), 'independent 44K control')
    cold = TILES['read'](control_tag)
    require(cold['results_sha256'] ==
            '885e23bc1dd82eea0e722486639bd89b1dd42cd81caa5969971063d02edc3c50',
            'standalone control identity')
    outcome('cold-rowmix', pilot('cold-rowmix', cold, 320, [45056]))
    for tag in RAW:
        changes = read(tag + '-result')['changes'].values()
        require(all(max(c['total_ms']) < 0
                    and c['decode_gain'] > 0 for c in changes), 'reported directions')
    print('NO_GO: combined 44K decode below 2%. No further testing or adoption.')


if __name__ == '__main__':
    verify()
