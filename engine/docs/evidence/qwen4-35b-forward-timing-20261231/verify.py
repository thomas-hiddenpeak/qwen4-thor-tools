"""Replay the diagnostic-only forward ownership checks without a GPU."""

from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONTROL = HERE.parent / 'qwen4-35b-prefix-burst-20261231/pilot-burst.json'
DIAGNOSTICS = ('layer-timing', 'sub-timing', 'qsa-subtiming',
               'moe-subtiming', 'hc-mix-subtiming')
ENV = {k: '1' for k in ('Q4T_EXEC_DIAGNOSTIC', 'Q4T_LAYER_TIMING',
                         'Q4T_LAYER_SUBTIMING', 'Q4T_QSA_SUBTIMING')}
SOURCE = '420deb54fe2292765c3c39420aa17beb64f1e913'
WORKSPACE = 'b7c1ec00b93197f196ae13da6f5025be2d8e4a3f'
BINARY = '77e0c08d85b3776fb94df0a822ec038814b8548ee69698c17d80c5b95ce79aab'
PINS = {
    'diagnostics.txt': 'd844b77f8b4605a1c97095b60999e9811c48a0aef2fab3e4dc954ab0d8a7c27f',
    'host.json': 'b5ebec7b53180e19e023c7babbcfd923d4d4151ad4aaf4659d91d70492df6cac',
    'http.json': '13c48e859b861c298f6e1df5f014afacbb39df4464f9695b169b0c5ec6899de8',
    'identity.json': 'd590f0325f6bc30638661301944448bdaa5c69fd29ab9b67815744352233269b',
    'lease.json': '4b032b54abbc9068f6b42f0be0c7d0d259077021c70e7e22f682f15c74b30e99',
    'queries.jsonl': '4ecea6e93e5bf7715c3d89604734d3766a2dce8c84c6b741a1d4892ea3b4f66f',
    'window.json': '04ddc369a02668744fd9440122dd944d980530e1ea05f57afba03e3476aaba45',
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def report_names(lines):
    for line in lines:
        tag = re.match(r'^\[([a-z-]+)\] T=([0-9]+) ', line)
        require(tag and tag[1] in DIAGNOSTICS and 'error=' not in line
                and 'valid=0' not in line and 'total=' in line, 'invalid diagnostic')
        if tag[1] == 'qsa-subtiming':
            require(' valid=1 layers=10 ' in line, 'incomplete QSA')
        yield tag[1], int(tag[2])


def check_reports(lines, tokens, steps):
    expected = [(kind, tokens) for kind in
                ('sub-timing', 'qsa-subtiming', 'hc-mix-subtiming', 'layer-timing')]
    expected += [(kind, 1) for kind in
                 ('sub-timing', 'moe-subtiming', 'hc-mix-subtiming', 'layer-timing')] * steps
    require(list(report_names(lines)) == expected, 'partial or stale forward')


def host_result(host):
    require(host['arch'] == 'aarch64' and 'Thor' in host['model'] and
            host['links'] and not any('cuda' in n for n in host['links']),
            'host test requires counted events only')
    require(host['result'] == ['PASS disabled, 34 creation failures, partial forward, QSA, '
                               'exception, independent workers and clean follow-up'],
            'host ownership')
    lines = host['diagnostics']
    require(lines[0] == '[qsa-subtiming] valid=0 error=forward_aborted'
            and list(report_names(lines[1:])) == [('sub-timing', 1), ('moe-subtiming', 1),
                                                  ('hc-mix-subtiming', 1)] * 2,
            'abort and follow-up')


def check_reservation(events, control):
    require(events and events == control and events[-1]['finalized']
            and events[-1]['freed'] == events[-1]['count'] and
            events[-1]['handed_live'] == 0, 'startup reservation cleanup')


def ordinary(run, base):
    check_reservation(run['reservation'], base['reservation'])
    require(run['exit'] == dict(base['exit'], completed=1) and len(run['rows']) == 1,
            'only one completed request')
    row, control = run['rows'][0], base['rows'][0]
    require(all(row[k] == control[k] for k in (
        'model', 'length', 'actual_input', 'actual_output', 'prompt_sha256', 'output_sha256',
        'request_stream', 'requested_max_tokens', 'finish', 'cache', 'success', 'outcome',
        'released', 'response_id_valid')) and row['response_id'] not in
        {other['response_id'] for other in base['rows']}, 'ordinary output drift')
    target = list(base['server']['argv'])
    target[5] = run['server']['argv'][5]
    require(run['server'] == dict(base['server'], argv=target, effective_q4t_environment=ENV)
            and '--no-mtp' in target and row['cache'] == [], 'ordinary-only diagnostics')
    require(all(run[k] == base[k] for k in ('build_cache', 'capacity', 'runner', 'evalscope')),
            'control capacity and runner')
    quota = run['quota']
    require(quota['event'] == 'server_destroyed' and quota['enabled'] and
            not quota['poisoned'] and not any(quota[k] for k in (
                'charged_bytes', 'live_bytes', 'pending_bytes', 'unknown_bytes', 'entries',
                'byte_rejections', 'entry_rejections', 'stream_rejections',
                'contract_failures', 'backend_failures')), 'CUDA cleanup')
    return row


def check_window(lease, events, timing):
    first, last = events
    require(lease['status'] == last['status'] == 'COMPLETED' and
            first['event'] == 'lease_acquired' and last['event'] == 'lease_released' and
            first['pid'] == last['pid'] == lease['finished']['pid'] and
            lease['child_returncode'] == 0 and lease['compute_backend'] == 'nvml' and
            first['monotonic'] < timing['start_monotonic_seconds'] <
            timing['end_monotonic_seconds'] < last['monotonic'] <= lease['finished']['monotonic']
            and last['monotonic'] - first['monotonic'] <= 180
            and timing['within_client_boundaries'], 'exclusive window')


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def check_pids(samples, server, timing, window):
    times = [q['monotonic'] for q in samples]
    require(times and window[0]['monotonic'] <= times[0] and
            times[-1] <= window[1]['monotonic'] and
            all(a < b for a, b in zip(times, times[1:])), 'sample window')
    active = [q for q in samples if timing['start_monotonic_seconds'] <= q['monotonic']
              <= timing['end_monotonic_seconds']]
    require(active and all(q['pids'] == [server] for q in active), 'HTTP process')
    require(type(server) is int and server > 0 and samples and not samples[0]['pids']
            and not samples[-1]['pids'] and any(q['pids'] == [server] for q in samples)
            and all(q['pids'] in ([], [server]) for q in samples), 'server process')


def verify():
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    require(sha256(CONTROL.read_bytes()).hexdigest() ==
            'b92a737ab8c1db93b61572722fc6eeee5f6ecb54d07de46f2aa1ff278ceb4d4b',
            'pilot control')
    host_result(read('host'))
    identity, data = read('identity'), read('http')
    require(data['workspace'] == WORKSPACE and data['binary'] == BINARY and
            identity['source'] == SOURCE and identity['parent'] ==
            '069ea89b47b696994990212a14f8295ddb05418b', 'measured sources')
    require(identity['log'] == data['server_log_sha256'] and identity['capabilities'] == [
        '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
        '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'],
        'requested and effective modes')
    row = ordinary(data, json.loads(CONTROL.read_bytes()))
    check_reports((HERE / 'diagnostics.txt').read_text().splitlines(),
                  row['actual_input'], row['actual_output'] - 1)
    lease, samples = read('lease'), (HERE / 'queries.jsonl').read_bytes()
    check_window(lease, read('window'), row['timing'])
    queries = [json.loads(s) for s in samples.splitlines()]
    require(sha256(samples).hexdigest() == lease['retained_samples_sha256']
            and len(queries) == lease['retained_samples'], 'NVML count')
    check_pids(queries, identity['server_pid'], row['timing'], read('window'))
    monitor = runpy.run_path(str(ROOT / 'tools/evalscope/nvml_process_query.py'))
    monitor['verify_lease_samples'](lease, queries)
    print('Forward timing cleanup, isolated host failures and ordinary Thor HTTP verified')


if __name__ == '__main__':
    verify()
