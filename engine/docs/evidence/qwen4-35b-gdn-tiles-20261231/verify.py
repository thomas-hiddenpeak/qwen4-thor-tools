"""Replay the GDN prefill study with an explicit 44K HTTP control."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
GDN = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-layout-20261231/verify.py'))
BASE = GDN['PARENT']
OLD = BASE['RUN']
RULES = GDN['CHECK']
ROOT = RULES['ROOT']
require = OLD.require
CONTROL = 'cold-gdnhost'
INSTRUCTIONS = {
    'gdntile': (1056, 'd4cbec2e6fb3c745bdf28d057919e538b912723483a393c0aa513ab4c55df2c5'),
    'gdnvec': (1064, 'e384004db0e7e82c0078e50d66f20c45a9e84a8a6aed9dd6b29f691d4171bfe9'),
    'gdnstrip': (1056, '90794d77db45d6d786999801081a91e060688f038e9daf2f8a3117c5c350fb0d'),
}
RAW = {
    'gdnhost': (
        '885e23bc1dd82eea0e722486639bd89b1dd42cd81caa5969971063d02edc3c50',
        '93bc4190b78be9ff5c5ec046f37f7165b9122e7681ca3acc32ebe62d51ef2fca',
    ),
    'gdntile': (
        '94a1c2155d850bcb143626104afd82bfa5ff1b0bd2605168f769ef7900dd85f1',
        '311a235614b68647372c51586618f84f973147ebfdda6207b0800809a1956a73',
    ),
    'gdnvec': (
        'b8770109e8f25579a7e1190295feb1678485294f47b58c98b03b742e3a1e85e7',
        '8c13af07e5bdfec081812f497c82cb63fecb6ffa42e0100b42e6c1da0e810e89',
    ),
    'gdnstrip': (
        '4769c41bb5830e4a330ddf37d97df930ffba5f1233338c51b7b12173c4d4fa8a',
        '36d9aa887fe4b516f93d0a2be2db84db0881df0ba2a4bb45283d9136c5ff249b',
    ),
}
PROGRAM = {
    'gdnstrip': ('351bb3cd6cdf8280638b425a8cdb999374f363b1',
                '346a4327156864b79ee0d435427d276beb15212e',
                'e1ba1424125040c44b192dd4c99eea129f06795514ff2871510f421fedc2076c'),
    'gdnvec': ('9026e9dc0cb99fb2e15af5debe2024121fafa4f9',
                'b3810280d1b32640e696820032236d7a0a8eb999',
                'c27b6f5bb5e0d63398e7f01ec69cd7010276920289c9f68cecc77a83ed3b4709'),
    'gdntile': ('f461f54e083a9d214147bfec1d8362d019fb2003',
                '0a432cf0e83e55116a05d8c9e1292a0ed7fc6f20',
                '90c30542b585659d8c36af9c934c81f65cb48d470e607280be7f567531ffba11'),
    'gdnhost': ('2844598b14037f140fdc9f5cf99cfe8a7884cdab',
                'e0332fd811f1781a6fec1b04ff545a2b374e35b9',
                '48b3271a1906667aa12a8c5569ef7deaa2573d8b253fd1d9eec823917f886231'),
}


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_identity(variant, data, log):
    expected = PROGRAM[variant]
    require((log['source'], log['workspace'], data['binary']) == expected
            and data['workspace'] == expected[1] and type(log['server_pid']) is int
            and log['server_pid'] > 0 and log['server_log_sha256'] == data['server_log_sha256']
            and all(isinstance(data[k], str) and re.fullmatch('[a-f0-9]{64}', data[k])
                    for k in ('results_sha256', 'server_log_sha256'))
            and log['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and sorted(log['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and '--no-mtp' in data['server']['argv']
            and not data['server']['removed_environment']
            and data['server']['effective_q4t_environment'] == {}, 'measured identity or mode')


def pilot_command(tag):
    script = RULES['command'](tag)
    if tag.startswith('cold-'):
        script[script.index('--perf-lengths') + 1] = '45056'
        script = [x.replace(f'/{tag}/.q4t-work/', '/' + tag[5:] + '/.q4t-work/') for x in script]
    if tag == CONTROL:
        script[script.index('--binary') + 1] = ROOT + '/balance-program/q4t'
        source = 'balance/.q4t-work/validation/performance'
    elif tag.startswith('cold-'):
        source = 'gdnhost/.q4t-work/cold-gdnhost/http'
    else:
        source = 'balance/.q4t-work/pilot-balance/http'
    script[-2] = f'{ROOT}/{source}/results.json'
    return script


def lease(tag, seconds, rows, servers):
    receipt = read(tag + '-lease')
    window = read(tag + '-window')
    raw = (HERE / (tag + '-queries.jsonl')).read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    GDN['monitor_session'](receipt, samples)
    require(receipt['retained_samples_sha256'] == sha256(raw).hexdigest()
            and receipt['retained_samples'] == len(samples)
            and receipt['lock_path'] == 'gpu-exclusive.lock'
            and receipt['external_lease'] is False and receipt['performance_acceptance'] is False
            and receipt['poll_interval_seconds'] == 1.0
            and receipt['status'] == 'COMPLETED' and receipt['compute_backend'] == 'nvml'
            and type(receipt['child_returncode']) is int
            and receipt['child_returncode'] == 0, 'lease integrity')
    BASE['JOINT']['check_window'](window, receipt, seconds, rows)
    pids = [pid for pid, _ in servers] if servers else None
    GDN['ordered_pids'](samples, window[0]['monotonic'], window[1]['monotonic'], pids)
    GDN['check_coverage'](samples, servers)
    command = receipt['command']
    port = command[-1]
    require(port.isdecimal() and 0 < int(port) < 65536, 'port')
    return command[:-1], port



def check_plan(data, template, cold):
    plan = template['plan']
    status = template['exit']
    if cold:
        plan = dict(plan, lengths=[45056],
                    requests=[dict(input_tokens=45056, max_tokens=256, total_tokens=45312,
                                   repeats=3)])
        status = dict(status, completed=1)
    require(data['plan'] == plan and data['exit'] == status
            and all(data[k] == template[k] for k in
                    ('build_cache', 'evalscope', 'runner', 'capacity')), 'pilot contract')


def check_streams(rows):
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


def pilot(tag):
    cold = tag.startswith('cold-')
    variant = tag.split('-', 1)[1]
    template = OLD.read(BASE['PILOT'])
    previous = OLD.read('performance') if tag == CONTROL else read(CONTROL) if cold else template
    data, log = read(tag), read(tag + '-modes')
    rows = data['rows']
    check_identity(variant, data, log)
    require((data['results_sha256'], data['server_log_sha256']) == RAW[variant],
            'raw HTTP evidence')
    cmd, port = lease(tag, 320 if cold else 520, rows, [(log['server_pid'], rows)])
    args = list(template['server']['argv'])
    args[5] = port
    if tag == CONTROL:
        args[0] = ROOT + '/balance-program/q4t'
    require(cmd == pilot_command(tag) and data['server'] == dict(template['server'], argv=args)
            and previous['results_sha256'] != data['results_sha256']
            and previous['server_log_sha256'] != data['server_log_sha256'], 'matched HTTP run')
    check_plan(data, template, cold)
    OLD.OLD['cleanup'](data)
    require(BASE['ARENA']['peak'](previous, data) <= 0
            and data['quota']['peak_bytes'] == 31455653408
            and data['reservation'][-1]['freed'] == 1289
            and data['reservation'][-1]['plan_sha256'] == previous['reservation'][-1]['plan_sha256'],
            'reservation plan or peak allocation')
    check_streams(rows)
    tiers = [45056] if cold else [1024, 4096]
    if tag == CONTROL:
        before = [r for r in previous['rows'] if r['length'] == 45056]
        BASE['JOINT']['QUAD']['pairs'](before, rows, tiers)
        return []
    result = RULES['decode_decision'](previous['rows'], rows, tiers)
    require(json.loads(json.dumps(result, allow_nan=False)) == read(tag + '-result'),
            'decode, first total or median total decision')
    return result['misses']


def distinct(tags):
    logs, digests, request_ids = set(), set(), set()
    last = -math.inf
    for tag in tags:
        window = read(tag + '-window')
        require(last < window[0]['monotonic'], 'stage order')
        last = window[1]['monotonic']
        data = read(tag)
        logs.add(data['server_log_sha256'])
        digests.add(data['results_sha256'])
        for row in data['rows']:
            require(row['response_id'] not in request_ids, 'duplicate response')
            request_ids.add(row['response_id'])
    require(len(logs) == len(digests) == len(tags), 'duplicate records')


def check_scope(folder, pilots, extra=()):
    expected = set(extra)
    for tag in pilots:
        expected.update(tag + suffix for suffix in ('.json', '-lease.json', '-window.json',
                                                    '-queries.jsonl', '-modes.json'))
        if tag != CONTROL:
            expected.add(tag + '-result.json')
    actual = {p.name for p in folder.iterdir() if p.suffix in ('.json', '.jsonl')
              and p.name != 'change-validation.json'}
    require(actual == expected, 'unexpected or missing records')


def check_instructions(name, info):
    require(info['binary'] == PROGRAM[name][2] and info['scalar_ffma'] == 512
            and (info['instructions'], info['instruction_sha256']) == INSTRUCTIONS[name],
            'static instruction record')


def verify():
    variants = ['gdntile', 'gdnvec', 'gdnstrip']
    tags = [CONTROL] + ['cold-' + name for name in variants]
    check_scope(HERE, tags, ['instructions.json'])
    distinct(tags)
    require(not pilot(CONTROL), 'matched control')
    static = read('instructions')
    require(set(static) == set(variants), 'instruction inventory')
    for tag, name in zip(tags[1:], variants, strict=True):
        check_instructions(name, static[name])
        misses = pilot(tag)
        require(misses == [(45056, 'first total')], 'cold total must stop promotion')
        first = read(tag)['rows'][0]
        control = read(CONTROL)['rows'][0]
        for row in [first, control]:
            events = row['cache']
            require([e['event'] for e in events] == ['restore', 'save']
                    and events[-1]['disk_bytes'] == 1131884544
                    and all(0 <= e['ms'] < 1000 * row['ttft'] for e in events),
                    'cold prefix accounting')
        save = first['cache'][-1]['ms'] - control['cache'][-1]['ms']
        delta = 1000 * (first['ttft'] - control['ttft'])
        require(0 < save < delta, 'first-token delta and prefix write')
        print(tag, 'NO_GO', 'first total', round(first['latency'] - control['latency'], 6),
              'seconds, first token delta minus save delta', round(delta - save, 3), 'ms')
    print('Verified 4 independent leases and 12 ordinary requests. No promotion.')


if __name__ == '__main__':
    verify()
