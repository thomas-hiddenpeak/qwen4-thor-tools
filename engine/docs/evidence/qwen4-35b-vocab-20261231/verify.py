"""Replay ordinary 35B vocabulary pilots on Thor with exact BF16 inputs."""

from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROW = runpy.run_path(str(HERE.parent / 'qwen4-35b-row-lead-20261231/verify.py'))
TILES = ROW['TILES']
TIMING = ROW['TIMING']
GDN = ROW['GDN']
PARENT = ROW['PARENT']
RUN = ROW['RUN']
require = RUN.require
TAG = 'pilot-vocab'
PACKED = 'pilot-vocabpack'
COLD = 'cold-vocabpack'
DENSE = 248320 * 2048 * 2
IDENTITY = {
    'vocab': ('b4faa1a035a6a62a54909b7c05f0e10449832b14',
              '910bc820edf50cf44eecaa2ee3b5a28d4c8b36a2',
              '9da471ed7e4a0c5eb3ba20eb2b86d5548b31c1e561e16de89decada97b172219'),
    'vocabpack': ('95e564a6a7b83a3c927dae5665b8f7255b34de2a',
                  '0d0225628f2011cb9aefcb1444de2b5db8e75e68',
                  'd02ec81fbfd4569a36f3854e055617c316e9be7f0a7e4c3b2d754bb90f39e34d'),
    'vocabdual': ('206d50f52ded114f1a7d0a40358f889233c76f0e',
                  '906be7b5e0659842d69bd6f0e53b4fa99f230c2a',
                  '45e44cc4b93a7f3b17bdb2786a8e447693509f50eeb8ff7b171f68641a72c41c'),
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def storage(layout):
    require(layout['shape'] == [248320, 2048] and layout['key'] == 'lm_head.weight'
            and layout['index'] == 'd9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c'
            and layout['sha256'] == 'a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3',
            'vocabulary identity')
    hist = layout['histogram']
    require(all(str(int(e)) == e and 0 <= int(e) < 256 and type(n) is int and n > 0
                for e, n in hist.items()) and sum(hist.values()) == DENSE // 2 and set(layout['chunks']) ==
            {str(2**i) for i in range(5, 12)}, 'exponent coverage')
    for key, counts in layout['chunks'].items():
        n = int(key)
        require(counts['total'] * n == DENSE // 2 and set(counts['fits']) ==
                {str(i) for i in range(104, 116)}, 'group coverage')
        for start, hits in counts['fits'].items():
            codes = sum(hist.get(str(i), 0) for i in range(int(start), int(start) + 16))
            require(type(hits) is int and 0 <= hits <= counts['total'] and hits * n <= codes
                    and counts['total'] - hits <= DENSE // 2 - codes, 'invalid group counts')
    chunks = layout['chunks']['1024']
    hits = chunks['fits']['108']
    require(hits == max(chunks['fits'].values()) == 451529, 'selected exponent interval')
    return 4 * 248320 + hits * 1536 + (chunks['total'] - hits) * 2048


def host():
    require(sha256((HERE / 'layout.json').read_bytes()).hexdigest()
            == '44772189da86386c107b4a4a0df94277629c17eb9e09f887c99eedf2a9dd590c'
            and storage(read('layout')) == 786929152, 'layout record')
    require(sha256((HERE / 'host.cpp.in').read_bytes()).hexdigest()
            == 'ddb5c12d841090da4efb31e328d03b6ba368e8a648db3edc71e166503c56431c'
            and read('host') == dict(substitutions=8 * 65536, fits=8 * 4096, mixed=131072),
            'host bit tests')
    require(read('vocab-instructions') == dict(
        binary=IDENTITY['vocab'][2], kernel='VocabPair', reg=45, shared=5120, stack=0,
        local=0, digest='ed95b462107ffaa558481a5231c7cf5cc8cecc35993182f8b4449801f7986ef7',
        ffma=32, ldg_128=6, shared_read_128=2, stores=2, shuffle=10), 'paired kernel identity')


def check_mode(data, info, variant):
    require((info['source'], info['workspace'], data['binary']) == IDENTITY[variant]
            and data['workspace'] == IDENTITY[variant][1]
            and data['server_log_sha256'] == info['server_log_sha256']
            and info['lines'] == TIMING['read'](TIMING['TAG'] + '-modes')['lines']
            and sorted(info['projections']) == sorted(PARENT['ARENA']['PROJECTIONS'])
            and '--no-mtp' in data['server']['argv']
            and not data['server']['effective_q4t_environment']
            and not data['server']['removed_environment'], 'pilot identity and no-MTP mode')
    split = ' split=0' if variant == 'vocabdual' else ''
    require(info.get('storage', []) == ([] if variant == 'vocab' else [
        '[35b] stored_vocab rows=248320 bytes=786929152 dense=1017118720' + split]), 'storage selection')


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


def pilot(tag, reference, seconds, tiers):
    template = ROW['control']()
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


RAW = {
    'pilot-vocab': (
        '8a81b03fc98bbde4289fa38082cc650dd1584a2aeb5f69730aecd176b9d94d98',
        '96cf8ea394f27805d44f847798e4ea2f644862438ebbb1b4d01f10a7d89fb122'),
    'pilot-vocabpack': (
        '2ae9da12e287c825e4f3394a5fd69d3abf8b6c41ac15fe9d991c03b323a026d8',
        '1a802579859bda2e46854f3e792f74712a094a6c39e85f57bf4cb2a5ef7df457'),
    'cold-vocabpack': (
        '68f7b1fffef7f5a911ac7aad7d5e629bd1c0082c9dad49e9d917874043b50883',
        '014704caab030ab85d24a0956f7efe8fff19b25c408de199feaec89d9c79be80'),
    'pilot-vocabdual': (
        '12f71d66375b1115f7fee44aad12e55c674f5eeaa99286b9624e668e695b7f20',
        '1845532e902eb4d6a34e1a338158f61b7156b89d298dc7bb6a5df08c6b1b1288'),
    'cold-vocabdual': (
        'a332652669de63350b04d6c838931090bf7fca460cc46f54c885a94c74ee1736',
        '30cef1d449fbce8f41989bcef8811bd19c063160977c4a880c2e60de849ba092'),
}
EXPECTED = {
    TAG: [(n, rule) for n in (1024, 4096) for rule in ('decode', 'first total', 'median total')],
    PACKED: [], COLD: [], 'pilot-vocabdual': [], 'cold-vocabdual': [(45056, 'first total')],
}


def code(both):
    require(set(both) == {'vocabpack', 'vocabdual'}, 'storage variants')
    for key, record in both.items():
        kernels = record['kernels']
        require(record['binary'] == IDENTITY[key][2] and kernels == both['vocabpack']['kernels']
                and set(kernels) == {'Classify', 'Layout', 'ProjectStored', 'Restore', 'Store'},
                'generated instruction identity')
        fp = kernels['ProjectStored']
        require(fp['reg'] == 39 and fp['shared'] == 5120 and fp['ffma'] == 64
                and fp['shuffle'] == 5 and all(k['local'] == k['stack'] == 0
                                               for k in kernels.values()), 'storage instructions')


def save_ms(data):
    for row in data['rows']:
        durations = [event['ms'] for event in row['cache']]
        require(all(ms >= 0 for ms in durations)
                and sum(durations) < 1000 * row['ttft'], 'cache events outside first token')
    first, second, third = [row['cache'] for row in data['rows']]
    require(len(first) == 2 and first[0]['event'] == 'restore' and first[0]['prefix'] == 0
            and first[0]['error'] == 'none', 'independent cold start')
    event = first[1]
    require(event == dict(event='save', prefix=45049, ms=event['ms'], disk_bytes=1131884544,
                          error='none', layout='target', source='shared') and event['ms'] > 0,
            'prefix save identity')
    for hit in (second, third):
        require(len(hit) == 1 and hit[0] == dict(event='restore', prefix=45049, ms=hit[0]['ms'],
                                                source='shared', layout='target', error='none')
                and hit[0]['ms'] > 0, 'prefix restore identity')
    return event['ms']


def outcome(tag, misses):
    require(misses == EXPECTED[tag], 'unexpected stage outcome')
    print(tag, 'NO_GO' if misses else 'PILOT_PASS', misses)


def verify():
    TILES['check_scope'](HERE, list(RAW), ['vocab-instructions.json', 'stored-instructions.json',
                                         'layout.json', 'host.json'])
    host()
    require(sha256((HERE / 'stored-instructions.json').read_bytes()).hexdigest() ==
            'aea493b81f6a1e99771d222c0c9776a27b7efde035a67e771d3496b32cca100d',
            'storage instruction record')
    code(read('stored-instructions'))
    parent = ROW['control']()
    require(parent['results_sha256'] ==
            'ed0657a5a830121ef1c289e441a8cbb1f7d1d5be940747fb84032be99557f5ba',
            'accepted short control')
    control_tag = TILES['CONTROL']
    require(not TILES['pilot'](control_tag), 'independent 44K control')
    cold = TILES['read'](control_tag)
    require(cold['results_sha256'] ==
            '885e23bc1dd82eea0e722486639bd89b1dd42cd81caa5969971063d02edc3c50',
            'standalone control identity')
    previous = 0
    ids = set()
    for tag in RAW:
        start, end = read(tag + '-window')
        require(start['monotonic'] > previous, 'pilot overlap or order')
        previous = end['monotonic']
        ids.update(row['response_id'] for row in read(tag)['rows'])
        if tag.startswith('cold-'):
            outcome(tag, pilot(tag, cold, 320, [45056]))
        else:
            outcome(tag, pilot(tag, parent, 520, [1024, 4096]))
    require(len(ids) == 24, 'response reuse')
    times = [save_ms(data) for data in (cold, read(COLD), read('cold-vocabdual'))]
    require(times == [1002.367, 1081.021, 2217.653], '44K save times')
    print('NO_GO for adoption. 8192-only pilots cannot establish 4096 operation. '
          'The dual-layout trial missed first total at 44K. No MTP.')


if __name__ == '__main__':
    verify()
