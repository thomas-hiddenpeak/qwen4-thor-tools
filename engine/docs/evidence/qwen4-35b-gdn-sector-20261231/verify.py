"""Recompute the ordered 35B row-load gate and separate instrumented study."""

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
PROFILE = 'profile-gdn-cost'
TAG = 'pilot-gdnbytes'
SOURCE = 'e74a06cc6d983c74e8c1c2437fbe1a85b63178c3'
WORKSPACE = 'f00766f4b11c4e6e9936d8aec980cd36ca26475a'
PROGRAM = '2a1dbee287009149774ba7691e518d7de021caf352f1d060f6cbce7d91c20470'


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


def projection_cost(row):
    parts = row['prefill_ms']['sub-timing']
    require([x['T'] for x in parts] == row['chunks'], 'prefill lengths')
    cost = 0
    for key, label in [('lin_inproj', 'gdn_input'), ('lin_outproj', 'gdn_output')]:
        value = sum(x[key] for x in parts)
        require(0 < value and abs(value - row['component_ms'][label]) < .001,
                'prefill component')
        cost += value
    step = row['decode_mean_ms']['sub-timing']
    require(step['T'] == 1 and min(step['lin_inproj'], step['lin_outproj']) > 0,
            'ordinary decode projection')
    return cost, step['lin_inproj'] + step['lin_outproj']


def matched(before, after):
    require(all(before[k] == after[k] for k in
                ('length', 'chunks', 'index', 'source_sha256', 'input_sha256', 'entry'))
            and after['index'] == 2 and after['q4t']['input_sha256'] == after['input_sha256']
            and after['q4t']['output_sha256'] == before['q4t']['output_sha256']
            and after['q4t']['completion_tokens'] == 256 and after['q4t']['finish'] == 'length'
            and after['q4t']['prompt_tokens'] == after['length'], 'matched diagnostic')
    a, b = projection_cost(before), projection_cost(after)
    require(b[0] > a[0] and b[1] < a[1], 'prefill and decode directions')
    return round(b[0] - a[0], 3), round(b[1] - a[1], 5)


def profile():
    TIMING['profile']()
    old = TIMING['read']('profile-ordinary')
    require(sha256((HERE / (PROFILE + '.json')).read_bytes()).hexdigest() ==
            'b157ef880c72c8fdb95b4cb5303907e87a62d7c9687b5cea78c2ec7217fd2d3f',
            'instrumented record')
    data = read(PROFILE)
    server = data['server']
    info = read(PROFILE + '-modes')
    prior = old['server']
    require((data['source'], data['workspace'], server['binary']) == GDN['IDENTITY'][GDN['THIRD']]
            and data['driver'] == '617a16d5ed06fde5f653643b7fef1c4ca2cd83f16666b34f48eade3f5f9f90fe'
            and info['server_log_sha256'] == server['server_log']
            and info['lines'] == TIMING['read'](TIMING['TAG'] + '-modes')['lines']
            and server['options'] == prior['options'] and '--no-mtp' in server['options']
            and server['tool'] == prior['tool'] and server['exit'] == 0
            and server['quota']['peak_bytes'] == prior['quota']['peak_bytes']
            and not server['quota']['poisoned'] and server['reservation'][-1]['freed'] == 1289
            and all(server['quota'][k] == 0 for k in ('charged_bytes', 'live_bytes', 'pending_bytes',
                                                       'unknown_bytes', 'contract_failures'))
            and [(x['event'], x['prefix']) for x in server['cache']] ==
            [('restore', '0'), ('save', '16383')], 'diagnostic source, options or release')
    port = lease(PROFILE, data['lease'], [], 300, info['observed_pid'])
    args = [arg.replace('round-merged', 'gdnflow').replace('profile-ordinary', PROFILE)
            for arg in old['lease']['command'][:-1]]
    require(data['lease']['command'] == [*args, port], 'instrumentation switches')
    for a, b, req in zip(old['rows'], data['rows'], server['requests'], strict=True):
        require(req['id'] == b['q4t']['request_id'] and req['outcome'] == 'success'
                and req['released'] == '1', 'diagnostic release')
        print(b['length'], 'instrumented prefill and per-token projection deltas (ms)', matched(a, b))


def check_mode(data, info):
    require((info['source'], info['workspace'], data['binary']) == (SOURCE, WORKSPACE, PROGRAM)
            and data['workspace'] == WORKSPACE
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


def pilot():
    parent = control()
    data, info, record = read(TAG), read(TAG + '-modes'), read(TAG + '-lease')
    check_mode(data, info)
    rows = data['rows']
    port = lease(TAG, record, rows, 520, info['server_pid'])
    args = list(parent['server']['argv'])
    args[5] = port
    require(data['server'] == dict(parent['server'], argv=args)
            and record['command'] == [*TILES['pilot_command'](TAG), port]
            and len({r['response_id'] for r in rows}) == 6, 'matching pilot')
    TILES['check_plan'](data, parent, False)
    TILES['check_streams'](rows)
    RUN.OLD['cleanup'](data)
    require(PARENT['ARENA']['peak'](parent, data) <= 0
            and data['reservation'][-1]['freed'] == 1289, 'CUDA peak or release')
    result = TILES['RULES']['decode_decision'](parent['rows'], rows, [1024, 4096])
    require(json.loads(json.dumps(result, allow_nan=False)) == read(TAG + '-result'), 'decision')
    return result['misses']


def check_code(meta):
    require(meta == dict(binary=PROGRAM, scalar_ffma=64, ldg256=4, instructions=344,
                         digest='e25afe4afc4b95cee0eb06bf966bb45b99423772e97548a2d832ca920d3e671e'),
            'aligned load instruction record')


def scope(folder):
    extra = ['instructions.json']
    extra.extend(PROFILE + suffix for suffix in
                 ('.json', '-modes.json', '-window.json', '-queries.jsonl'))
    TILES['check_scope'](folder, [TAG], extra)


def stop(misses):
    require(misses == [(n, why) for n in (1024, 4096)
                       for why in ('decode', 'first total', 'median total')], 'pilot outcome')


def verify():
    scope(HERE)
    profile()
    require(read(PROFILE + '-window')[-1]['monotonic'] < read(TAG + '-window')[0]['monotonic'],
            'diagnosis precedes pilot')
    check_code(read('instructions'))
    data = read(TAG)
    require(data['results_sha256'] == 'ea090a1fc3157e57d93b58082db900452e331cd67bef2263d849054f603c3a83'
            and data['server_log_sha256'] ==
            'df3ef98f51607add4e86b6caff7ec1d8e2e3a9b96f6d242f08418c63c70f37e2',
            'raw HTTP identity')
    stop(pilot())
    print('NO_GO: both tiers missed all three gates. No promotion.')


if __name__ == '__main__':
    verify()
