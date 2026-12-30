"""Check the ordinary single-token 35B HC study against its measured parent."""

from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = runpy.run_path(str(HERE.parent / 'qwen4-35b-balance-20261231/verify.py'))
CHECK = PARENT['ARENA']['PREVIOUS']
ROUND = runpy.run_path(str(HERE.parent / 'qwen4-35b-rounding-20261231/verify.py'))
RUN = PARENT['RUN']
require = RUN.require
TAG = 'pilot-ordhc'
SOURCE = 'b4818ee4f4b7079e6505b8f73e14998ba707285f'
WORKSPACE = '40277c3ed7153d68b9c3b447b8b4a26657a5c1c1'
PROGRAM = '2864a3ba04c39cffff90ff976eb43d2507ac61929d0b5e91b6c9c6d0ade9a1c7'


def read(name):
    return json.loads((HERE / f'{name}.json').read_bytes())


def check_mode(data, info):
    require(info['source'] == SOURCE and info['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and info['server_log_sha256'] == data['server_log_sha256']
            and info['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and sorted(info['projections']) == sorted(PARENT['ARENA']['PROJECTIONS'])
            and '--no-mtp' in data['server']['argv']
            and data['server']['effective_q4t_environment'] == {}, 'ordinary HC pilot identity')


def check_lease(tag, rows, seconds):
    lease = read(tag + '-lease')
    window = read(tag + '-window')
    raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    require(sha256(raw).hexdigest() == lease['retained_samples_sha256'], 'query digest')
    ROUND['NVML']['verify_lease_samples'](lease, samples)
    ROUND['monitor'](lease, samples, window[0]['monotonic'], window[1]['monotonic'], len(samples))
    require(any(x['pids'] for x in samples), 'no observed model process')
    PARENT['JOINT']['check_window'](window, lease, seconds, rows)
    port = lease['command'][-1]
    require(port.isdecimal() and 0 < int(port) < 65536, 'command port')
    return lease['command'][:-1], port


def pilot():
    parent = RUN.read(PARENT['PILOT'])
    before = PARENT['pilot'](RUN.read('capabilities')[PARENT['PILOT']])
    data = read(TAG)
    rows = data['rows']
    check_mode(data, read(TAG + '-modes'))
    cmd, port = check_lease(TAG, rows, 520)
    expected = CHECK['command'](TAG)
    expected[-2] = CHECK['ROOT'] + '/balance/.q4t-work/pilot-balance/http/results.json'
    argv = list(parent['server']['argv'])
    argv[5] = port
    require(cmd == expected and data['server'] == dict(parent['server'], argv=argv)
            and all(data[k] == parent[k] for k in
                    ('plan', 'build_cache', 'evalscope', 'runner', 'exit', 'capacity')),
            'pilot contract')
    RUN.OLD['cleanup'](data)
    require(PARENT['ARENA']['peak'](parent, data) <= 0
            and len({r['response_id'] for r in rows}) == 6, 'peak or repeated ID')
    for row in rows:
        t = row['timing']
        require(row['success'] == row['released'] == 1 and row['outcome'] == 'success'
                and row['request_stream'] is True and row['response_id_valid'] is True
                and row['response_id'].startswith('chatcmpl-') and row['model'] == 'qwen4-35b-a3b'
                and t['within_client_boundaries'] is True and 0 < row['ttft'] < row['latency'] < math.inf
                and math.isclose(t['end_monotonic_seconds'] - t['start_monotonic_seconds'],
                                 row['latency'], abs_tol=1e-6)
                and 0 <= row['scheduler_ms'] <= row['elapsed_ms'] and row['mem_available_gb'] > 0,
                'HTTP stream or timing')
    result = CHECK['decode_decision'](before, rows, [1024, 4096])
    require(json.loads(json.dumps(result, allow_nan=False)) == read(TAG + '-result'),
            'pilot decision')
    return result['misses']


def profile():
    tag = 'profile-ordinary'
    raw = (HERE / (tag + '.json')).read_bytes()
    require(sha256(raw).hexdigest() ==
            'bd1117681fda5ea38125d926b1e82b075b4f0ca9b3365aeb3ea87bab90513a45',
            'registered profile digest')
    record = json.loads(raw)
    lease, srv = record['lease'], record['server']
    window = read(tag + '-window')
    samples = (HERE / (tag + '-queries.jsonl')).read_bytes()
    rows = [json.loads(line) for line in samples.splitlines()]
    require(sha256(samples).hexdigest() == lease['retained_samples_sha256'], 'profile samples')
    ROUND['NVML']['verify_lease_samples'](lease, rows)
    ROUND['monitor'](lease, rows, window[0]['monotonic'], window[1]['monotonic'], 53)
    PARENT['JOINT']['check_window'](window, lease, 300, [])
    original = RUN.read('natural')
    plain = json.loads((HERE.parent / 'qwen4-35b-staging-20261230/plain.json').read_bytes())
    require(record['source'] == '7c1ac4b5d442481145ccdb956cf9cb7895a8defe'
            and record['workspace'] == 'd39f14eb86f6109e1f5a5a52b1bc26e1ad0623c1'
            and srv['binary'] == original['server']['binary'] == PARENT['PROGRAM']
            and srv['options'] == original['server']['options'] and '--no-mtp' in srv['options']
            and (HERE / (tag + '-mode.txt')).read_text().splitlines() == read(TAG + '-modes')['lines']
            and srv['exit'] == 0 and srv['reservation'][-1]['freed'] == 1289
            and all(srv['quota'][k] == 0 for k in ('charged_bytes', 'live_bytes', 'pending_bytes',
                                                   'unknown_bytes', 'contract_failures'))
            and [(x['event'], x['prefix']) for x in srv['cache']] ==
            [('restore', '0'), ('save', '16383')], 'profile mode, cache or release')
    for n, r, req in zip([1024, 16384], record['rows'], srv['requests'], strict=True):
        prior, ref = (next(x for x in group['rows'] if x['length'] == n and x['index'] == 2)
                      for group in (original, plain))
        answer = r['q4t']
        require(r['index'] == 2 and r['length'] == answer['prompt_tokens'] == n
                and answer['input_sha256'] == r['input_sha256'] == prior['input_sha256']
                == ref['input_sha256'] and answer['completion_tokens'] == 256
                and answer['finish'] == 'length' and req['id'] == answer['request_id']
                and req['released'] == '1' and req['outcome'] == 'success'
                and answer['output_sha256'] == prior['q4t']['output_sha256'], 'matched profile')
        t = r['prefill_ms']
        layer = sum(x['total'] for x in t['layer-timing'])
        total = sum(x[k] for x in t['sub-timing']
                    for k in ('lin_inproj', 'lin_outproj', 'full_qkv', 'full_oproj'))
        total += sum(x[k] for x in t['hc-mix-subtiming'] for k in ('down_gemm', 'up_gemm'))
        dec = r['decode_mean_ms']
        sub = dec['sub-timing']
        print(n, 'profile only', 'prefill projection share', total / layer,
              'step ms', dict(gdn=sub['lin_inproj'] + sub['lin_outproj'],
                              hc=dec['hc-mix-subtiming']['total'], moe=sub['moe'],
                              head=dec['layer-timing']['head']))


def verify():
    misses = pilot()
    require(misses == [(1024, 'decode'), (4096, 'decode'), (4096, 'first total')],
            'unexpected promotion or stop reason')
    profile()
    print('NO_GO', misses)


if __name__ == '__main__':
    verify()
