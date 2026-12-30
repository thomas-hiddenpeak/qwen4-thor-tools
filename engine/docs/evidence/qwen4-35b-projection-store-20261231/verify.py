"""Check ordinary 35B HTTP against adjacent and historical strict controls."""

from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-reduce-20261231/verify.py'))
CHECK = PRIOR['CHECK']
CHECK.HERE = HERE
TILES = CHECK.TILES
ROOT = TILES['ROOT']
read = CHECK.read
require = CHECK.require
judge = PRIOR['judge']
split = PRIOR['split']
CANDIDATE = ('b132887a8951547f133b8780146bb686c13735cb',
             '9935519d2fd121b7ae79aeba8ec12ae60a3910e1',
             '4e67f1865c3544fba24545d82b375c6f0d564fccf29bc856dd9c049f72e51c4c')
CONTROL = ('1ddaf662532e0336f1773425aaea1e67c1534979',
           '13d7b7b9a880977d57739f8c1f87a2dc9c9af506',
           '48b3271a1906667aa12a8c5569ef7deaa2573d8b253fd1d9eec823917f886231')
CHECK.PROGRAMS['outpack'] = CANDIDATE
TILES['PROGRAM']['storecontrol'] = CONTROL
PAIR = ('cold-outpack', 'cold-storecontrol')
FILES = {tag + suffix for tag in PAIR for suffix in ('.json', '-modes.json')} | {
    'store-pair' + end for end in ('-result.json', '-lease.json', '-queries.jsonl', '-window.json')
}
RAW = {
    'cold-outpack': (
        '2bec964339f94dcfb9eac51163a85a663be27b51fbe7f517bf41e4583b396182',
        '7926eee5b70f2a14b5c74829cb98fb38e2924dc3b2cc74ecd2e8c1da567ca00a'),
    'cold-storecontrol': (
        '9d0650ec906260859bafb9d9a84c4ae99f05c18502537caeaf3a833d1e78b7d1',
        '4ea66090790ca250009c00c900a8cfc8d9b8421d3362d8bc5cd1a0dd44bc75c5'),
    'pilot-outpack': (
        '5cc57744aa8f5f572201af6c6038550e7df36aac5afbfd3e9a3a081b11f5f0b4',
        'be445be987ffb6010188c8e3943b0c5705edbb368cf04d38935df88008895774'),
}


def comparison(historical, paired, candidate):
    result = {k: judge(parent, candidate, [45056])
              for k, parent in [('historical', historical), ('paired', paired)]}
    failed = {k: v['misses'] for k, v in result.items() if v['misses']}
    return result, failed


def record_ids(rows, seen, count):
    PRIOR['CACHE'].cache_times(rows)
    ids = {row['response_id'] for row in rows}
    require(len(ids) == len(rows) == count and not ids.intersection(seen), 'reused response')
    seen.update(ids)


def paired_ids(before, after, seen, count):
    record_ids(before, seen, count)
    record_ids(after, seen, count)


def invocation(tag, program, port, template, data, info):
    expected = TILES['pilot_command'](tag)[4:] + [port]
    expected[expected.index('--binary') + 1] = program
    argv = template['server']['argv'].copy()
    argv[0], argv[5] = program, port
    require(info['command'] == expected and data['server'] == dict(template['server'], argv=argv),
            'inner HTTP command')


def boundaries(window, records):
    previous = window[0]['monotonic']
    for info, rows in records:
        require(previous < info['begin'] <= rows[0]['timing']['start_monotonic_seconds']
                < rows[-1]['timing']['end_monotonic_seconds'] <= info['end']
                < window[1]['monotonic'], 'server order or timing')
        previous = info['end']


def guarded(tag, data, info, template, parent):
    rows = data['rows']
    if tag == PAIR[1]:
        TILES['check_identity']('storecontrol', data, info)
        require(info['storage'] == info['preallocated'] == []
                and data['binary'] == parent['binary'], 'strict control')
        CHECK.accounted(rows)
    else:
        CHECK.ordinary('outpack', data, info)
    require((data['results_sha256'], data['server_log_sha256']) == RAW[tag], 'raw run')
    TILES['check_plan'](data, template, tag in PAIR)
    TILES['check_streams'](rows)
    CHECK.RUN.OLD['cleanup'](data)
    require(CHECK.BASE['ARENA']['peak'](parent, data) <= 0
            and data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')


def paired(template, ids):
    historical = TILES['read'](TILES['CONTROL'])
    record_ids(historical['rows'], ids, 3)
    candidate, control = data = [read(tag) for tag in PAIR]
    logs = [read(tag + '-modes') for tag in PAIR]
    records = [(log, d['rows']) for log, d in zip(logs, data, strict=True)]
    boundaries(read('store-pair-window'), records)
    lease, port = CHECK.exclusive('store-pair', 620, [
        (log['server_pid'], rows) for log, rows in records], 0)
    env = [s.replace('/cold-outpack/', '/store-pair/')
           for s in TILES['pilot_command'](PAIR[0])[:4]]
    require(lease['command'] == [*env, 'python3', '-IB', ROOT + '/store-pair.py', '--port', port],
            'pair driver')
    paths = [template['server']['argv'][0], ROOT + '/balance-program/q4t']
    for tag, item, log, path in zip(PAIR, data, logs, paths, strict=True):
        record_ids(item['rows'], ids, 3)
        guarded(tag, item, log, template, historical)
        invocation(tag, path, port, template, item, log)
    for k in ('server_log_sha256', 'results_sha256'):
        require(len({item[k] for item in [historical, *data]}) == 3, 'reused run')
    result, failed = comparison(historical['rows'], control['rows'], candidate['rows'])
    require(result == read('store-pair-result'), 'paired decision')
    deltas = [split(base, candidate) for base in [historical, control]]
    print('store-pair', failed or 'pass', 'save, remaining TTFT, generation (ms)', deltas)
    return failed, lease['finished']['monotonic']


def pilots(extra=()):
    tags = list(RAW)
    require(tags in [list(PAIR), [*PAIR, 'pilot-outpack']], 'pilot scope')
    short = tags[2:]
    CHECK.scope(HERE, short, FILES | set(extra))
    template, ids = CHECK.control(), set()
    failed, previous = paired(template, ids)
    if short:
        require(not failed, 'continued after stop')
        tag, = short
        data, log = read(tag), read(tag + '-modes')
        guarded(tag, data, log, template, template)
        lease, port = CHECK.exclusive(tag, 520, [(log['server_pid'], data['rows'])], previous)
        argv = template['server']['argv'].copy()
        argv[5] = port
        require(data['server'] == dict(template['server'], argv=argv)
                and lease['command'] == [*TILES['pilot_command'](tag), port], 'short command')
        paired_ids(template['rows'], data['rows'], ids, 6)
        result = judge(template['rows'], data['rows'], [1024, 4096])
        require(result == read(tag + '-result'), 'short decision')
        failed = {'short': result['misses']} if result['misses'] else {}
        previous = lease['finished']['monotonic']
        print(tag, failed or 'pass')
    return failed, previous, ids

NUMERIC = 'numeric2-outpack'
NUMERIC_FILES = {'aborted-probe.json', 'contracts.txt', 'row-mix.cu.in'} | {
    NUMERIC + end for end in ('.json', '-lease.json', '-window.json', '-queries.jsonl')
}
HASHES = {
    'binary': '23cdd54f13c0dfdb23fb4a8c87354155464a57587f1c485f882da7f3b10ff8c5',
    'expanded': 'dcfe3b70719ca772341c1a7117a77595d6dec379aba4c24a294b82a58cbfce8b',
    'contracts': '8443ff84d351417acf48ceaa83b33f6d5bc570bb45f23afc69418f3b84159e36',
    'mix_source': 'bdbbf01ec3a1a8533519e73e1c459b72656dcb05f638d29b736412c011084d6a',
    'scan_source': '82ebd7c387ecec505d63acab03e0ba742d03580d9b07df56e08f6e8bf96ef058',
    'scan_program': '0206165094c68ae05be62599a91537639d111264938f921734e333bd9a60d8cc',
    'capture_source': 'ac04bd9cc135c362be9ac86531c6976c85866d9496f60bd7b497cd191c1ec7ff',
    'driver': 'd3eb853a73fcc53e66a568494843edb97df6b6266d4cb514529cff7eab0b942e',
    'reference_script': '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
}


def stage_command(tag, record, port):
    home = f'{ROOT}/outpack/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-outpack', 'validation': 'full-outpack', 'natural': 'natural-outpack'}[tag]
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{ROOT}/{driver}.py', CANDIDATE[2], '--port', port],
            'stage driver or binary')


def numeric_processes(events, samples, processes):
    (scan, capture) = processes
    previous = events[0]['monotonic']
    expected = []
    for item in (scan, capture):
        pid, start, end = item['pid'], item['begin'], item['end']
        require(type(pid) is int and pid > 0 and pid not in expected
                and 0 < previous < start < end < events[1]['monotonic'], 'numeric process order')
        found = [s for s in samples if start <= s['monotonic'] <= end and s['pids']]
        require(found and all(s['pids'] == [pid] for s in found), 'numeric GPU ownership')
        expected.append(pid)
        previous = end
    require(scan['pid'] != capture['pid'], 'distinct numeric processes')
    CHECK.GDN['ordered_pids'](samples, events[0]['monotonic'], events[1]['monotonic'], expected)


def diagnostics(previous):
    failed = (HERE / 'aborted-probe.json').read_bytes()
    require(sha256(failed).hexdigest() ==
            '951726cb28a813eb92cd9ac45c22e3ea767208b4062379b2741dd45e444a1e3e',
            'original driver failure')
    aborted = json.loads(failed)
    start, stop = aborted['window']
    previous_end = aborted['receipt']['finished']['monotonic']
    require(aborted['receipt']['status'] == stop['status'] == 'COMMAND_FAILED'
            and aborted['receipt']['child_returncode'] == 1
            and aborted['error'].startswith('json.decoder.JSONDecodeError:')
            and previous < start['monotonic'] < stop['monotonic'] <= previous_end
            <= start['monotonic'] + 10, 'aborted diagnostic order')
    previous = previous_end
    lease, port = CHECK.exclusive(NUMERIC, 590, [], previous)
    stage_command(NUMERIC, lease, port)
    samples = [json.loads(line) for line in
               (HERE / (NUMERIC + '-queries.jsonl')).read_bytes().splitlines()]
    obs = read(NUMERIC)
    numeric_processes(read(NUMERIC + '-window'), samples, obs['processes'])
    require(sha256(capture_source().encode()).hexdigest() == obs['capture_source'],
            'expanded 35B probe')
    require({k: obs[k] for k in HASHES} == HASHES, 'probe identities')
    require(obs['mix_source'] == sha256((HERE / 'row-mix.cu.in').read_bytes()).hexdigest()
            and obs['hc'] == 'hc_comparison=pass lanes=54876160'
            and obs['gdn'] == dict(cases=36, output_values=339345408, state_values=18874368,
                                   mismatches=0, nonfinite=0), 'ordered tile or GDN')
    lines = obs['capture'].copy()
    require(lines.pop(1) == 'projection=pass cases=24 outputs=7307776 offsets=4 guards=16',
            'aligned, scalar and tail outputs')
    CHECK.accuracy(dict(obs, capture=lines), CHECK.RUN.read(CHECK.BASE['NUMERIC']))
    require((HERE / 'contracts.txt').read_bytes() ==
            (CHECK.BASE['HERE'] / 'contracts.txt').read_bytes(), '61 text cases')
    print('ordered writes, GDN, HC, vocabulary, 45 captures, CPU and text checks passed')
    return lease['finished']['monotonic']


def capture_source():
    base = CHECK.PRIOR['capture_source']()
    point = '  CheckVocab(model);'
    require(base.count(point) == 1, 'expanded 35B capture')
    return 'void CheckOrderedMix();\n' + base.replace(point, '  ::CheckOrderedMix();\n' + point)


def check_sources(engine):
    """Reconstruct the measured CUDA comparison from retained Git objects."""
    import subprocess

    def body(revision):
        text = subprocess.check_output(
            ['git', '-C', engine, 'show', revision + ':src/model/linear_attention.cu'], text=True)
        start = text.index('// 35B prefill. Sixteen')
        return text[start:text.index('// ---- Chunked tensor-core Gated', start)].strip()

    base = CHECK.BASE['probe_sources'](engine)['compare.cu'].decode()
    old, new = body(CHECK.BASE['SOURCE']), body(CANDIDATE[0])
    require(base.count(old) == 1 and new != old, 'prefill source boundary')
    candidate = base.replace(old, new)
    require(sha256(candidate.encode()).hexdigest() == HASHES['scan_source'],
            'reconstructed GDN probe')
    require(sha256(capture_source().encode()).hexdigest() == HASHES['capture_source'] and
            sha256((HERE / 'row-mix.cu.in').read_bytes()).hexdigest() == HASHES['mix_source'],
            'reconstructed projection and vocabulary probe')
    print('GDN, projection and capture probe sources match')

STAGING = CHECK.BASE['STAGING']
RUN = CHECK.RUN
PROGRAM = STAGING['HC']['rules']()
PROGRAM.HERE = HERE
PROGRAM.OLD['RUNNER'] = RUN.OLD['RUNNER']
PROGRAM.PROGRAM['outpack'] = CANDIDATE[2]
PROGRAM.WORKSPACE['outpack'] = CANDIDATE[1]
RAW_FULL = {
    'small': (
        'e3fc071531dffc20de7a17b803b6e4f8fa9faf393b3eb3a626c2ff3a38e96829',
        '2a3d40edae3bd5272b9c64f956912281d32ae4c97cebbda3ffb1ecb33096a2e5'),
    'long': (
        '52960571020b26c5d988f45246365698448c34e52d71c901687709e73f3cafdb',
        '550084a4e00c288e5aefd33ac8ed5743185502da2c4e00027bcb36172f1a5231'),
    'performance': (
        'b816a39024bf33933371cb067a6295263a21ccb941103ba5e2cd4fd3435d2bae',
        'b460dc032687bbc6c3f63036fc4ce26565424f977a57ff6ab7af3569dab9e4d7'),
}
FULL_FILES = {tag + suffix for tag in ('small', 'long', 'performance')
              for suffix in ('.json', '-modes.json')} | {
    'validation' + end for end in ('-result.json', '-lease.json', '-queries.jsonl', '-window.json')
}


def five(before, after, earlier):
    def time(rows):
        save = next(r for r in rows if r['length'] == 45056)['cache'][-1]
        require(save['event'] == 'save' and save['prefix'] == 45049 and save['ms'] > 0,
                'cold save identity')
        return save['ms']

    saved = [time(rows) for rows in (earlier, before, after)]
    require(saved[:2] == [2389.007, 1906.247], '44K save references')
    result = judge(before, after, CHECK.BASE['JOINT']['TIERS'])
    result['save_ms'] = saved
    if saved[2] > .8 * saved[0]:
        result['misses'].append([45056, '44K prefix save'])
    return result


def save_delta(pilot, full, tier):
    def cold(series):
        row = next(item for item in series if item['length'] == tier)
        restore, save = row['cache']
        require(restore['event'] == 'restore' and restore['prefix'] == 0
                and save['event'] == 'save' and save['prefix'] == row['actual_input'] - 1
                and 0 < save['ms'] < row['ttft'] * 1000, 'uncached request')
        return row, save

    a, x = cold(pilot)
    b, y = cold(full)
    require(all(a[k] == b[k] for k in ('prompt_sha256', 'output_sha256', 'actual_input',
                                       'actual_output')) and a['response_id'] != b['response_id'],
            'unmatched pilot and full requests')
    total = (b['ttft'] - a['ttft']) * 1000
    save = y['ms'] - x['ms']
    return tuple(round(ms, 3) for ms in (total, save, total - save))


def validation(previous, ids):
    manifest = RUN.OLD['read']('quality')
    servers = []
    for tag, tasks in [('small', manifest[:9]), ('long', manifest[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = RUN.read(tag)
        CHECK.ordinary('outpack', data, info)
        require((data['results_sha256'], data['server_log_sha256']) == RAW_FULL[tag],
                'validation identity')
        require(CHECK.BASE['ARENA']['peak'](parent, data) <= 0 and all(
            parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity', 'runner',
                                           'evalscope')) and data['server_log_sha256'] !=
            parent['server_log_sha256'] and data['results_sha256'] != parent['results_sha256'],
            'validation conditions')
        before = RUN.http(tag, 'balance')
        after = PROGRAM.http(tag, 'outpack')
        paired_ids(before, after, ids, 15 if tasks is None else len(tasks))
        require([r['output_sha256'] for r in before] == [r['output_sha256'] for r in after],
                'validation outputs')
        if tasks is not None:
            require(RUN.OLD['quality'](before, tasks) == RUN.OLD['quality'](after, tasks)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        servers.append((info['server_pid'], after))
    lease, port = CHECK.exclusive('validation', 4800, servers, previous)
    stage_command('validation', lease, port)
    require(read('small')['server']['argv'][5] == port and len({p for p, _ in servers}) == 3,
            'three validation servers')
    result = five(before, after, CHECK.BASE['PARENT'].read('performance')['rows'])
    require(result == read('validation-result'), 'five-tier HTTP decision')
    # Descriptive partition of identical cold prompts in two launches.
    # Always apply the gates above to the complete HTTP observations.
    for tag, n in [('pilot-outpack', 4096), ('cold-outpack', 45056)]:
        print(n, 'full minus pilot in ms (TTFT, save, remainder)',
              save_delta(read(tag)['rows'], after, n))
    print('11 retrievals and 15 performance streams verified', result['misses'])
    return result['misses'], lease['finished']['monotonic']


def verify():
    misses, previous, ids = pilots(NUMERIC_FILES | FULL_FILES)
    require(not misses and len(RAW) == 3, 'two pilot gates')
    misses, previous = validation(diagnostics(previous), ids)
    require(misses == [[4096, 'uncached first token'], [45056, '44K prefix save']], 'changed five-tier decision')
    print('NO_GO, ordinary candidate retained for study')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT',
                        help='also compare probe source hashes using the measured Git revisions')
    options = parser.parse_args()
    verify()
    if options.check_sources is not None:
        check_sources(options.check_sources)
