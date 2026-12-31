"""Replay the non-speculative 35B prefix workload on Thor."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import runpy

HERE = Path(__file__).resolve().parent
PROFILE = runpy.run_path(str(HERE.parent / 'qwen4-35b-prefix-io-20261231/verify.py'))
CHECK = PROFILE['CHECK']
CHECK.HERE = HERE
ROOT = PROFILE['ROOT']
PARENT = PROFILE['PARENT']
BASE = PROFILE['BASE']
read = CHECK.read
require = CHECK.require
SOURCE = 'e9b66bc9d21cd9a129c4f990970e69f59c948f54'
WORKSPACE = 'a50d16b05613e2617ce4aa4607baf127c6234674'
DRIVER = '69dd364f110f64ebe9b3eca98feb407ceb4360ff2e4ebafd1aaa74c37ef962dd'
FILES = {'burst-profile' + end for end in ('-lease.json', '-queries.jsonl', '-window.json')} | {
    stage + end for stage in ('alone', 'sequence')
    for end in ('.json', '-worker.json', '-worker.txt')
}
RAW = {
    'alone': (
        'bbb479ec2bb3d9d1fe6b29d421d548ca291be15c51867730e9f3034d18e2e925',
        '3115d64a2ebc9ad5689ff75ca7ccde4a8d3270fb556b81de68889ec51387c09f',
        '972fb66e12beb35315929c3f57c80216745d9b6e28ef42197ac06867a6788294',
        'adc43efce47086b4f19808860ba8abe9675c1e381e97f312574501f40251e1f9'),
    'sequence': (
        '7beab7d846c834ab6cb66b10b9ffb0d82bf90d648eefe63ccbed9b6af5da19c6',
        'f3b611d0feea4e2e1ee840097f93774d838525ac29073595ec3c2ed87cfb0ec6',
        '84486d1f252a088db859324f321dd2b43ed15e2a533571f4afc09a6822af5c26',
        '8eeb84b26a6536f85520df4c84752e12c1bc3da65722a3be8e6b83ba18444a5f'),
}


def sample(line, duration, span):
    """Read relative microseconds and optional 64 MiB pwrite start bins."""
    times = []
    labels = []
    positions = []
    plain = []
    for token in line.split():
        m = re.fullmatch(r'(-?[0-9]{1,10})([A-Z])([0-9]{0,3})', token)
        require(m, 'invalid syscall trace')
        t, code, suffix = m.groups()
        require((code == 'W') == bool(suffix), 'file position without write')
        if suffix:
            index = int(suffix)
            require(index * (64 << 20) < span and (not positions or positions[-1] <= index),
                    'out-of-bounds or reordered pwrite')
            positions.append(index)
        times.append(int(t))
        labels.append(int(suffix) if suffix else None)
        plain.append(t + code)
    durations, count = PROFILE['estimate'](' '.join(plain), duration)
    bins = Counter()
    for lo, hi, pos in zip(times, times[1:], labels):
        if pos is not None:
            bins[pos] += min(duration, hi) - max(0, lo)
    require(sum(bins.values()) == durations['pwrite'], 'unaccounted write sample')
    return durations, count, bins


def intervals(rows, windows, traces):
    require(len(rows) == len(windows) == len(traces) and len(rows) in (3, 9),
            'incomplete cache sample series')
    charge = 0
    records = []
    for i, (row, rec, line) in enumerate(zip(rows, windows, traces, strict=True)):
        op = 'restore' if i % 3 else 'save'
        event = row['cache'][-1]
        start = row['timing']['start_monotonic_seconds']
        end = rec['end']
        duration = round(event['ms'] * 1000)
        require(rec['id'] == row['response_id'] and rec['event'] == event['event'] == op
                and event['prefix'] == row['actual_input'] - 1
                and start < end - duration * 1e-6 < end < start + row['ttft']
                and start < rec['prior_poll'] < end, 'cache event attribution')
        save = rec.get('save')
        require((op == 'save') == ('save' in rec), 'save/restore mismatch')
        if op == 'save':
            charge = PROFILE['save'](save, event, charge)
        times, count, bins = sample(line, duration, save['file_span'] if save else 0)
        require(times['pwrite' if op == 'save' else 'pread'] > 0
                and dict(times) == rec['estimated_us'] and count == rec['samples'],
                'worker timing changed')
        if op == 'save':
            records.append((duration, times['pwrite'], save['slow_writes']))
            print(row['length'], 'save µs, estimated pwrite µs, slow calls', records[-1],
                  'by 64 MiB start bin', dict(bins))
    return records[-1]


def profile_run(stage, lengths, seen):
    obs = read(stage)
    info = read(stage + '-worker')
    trace = HERE / (stage + '-worker.txt')
    rows = obs['rows']
    parent = PARENT.read('performance')
    pilot = PARENT.read(BASE['PILOT'])
    argv = list(parent['server']['argv'])
    port = obs['server']['argv'][5]
    argv[0], argv[5] = ROOT + '/balance-program/q4t', port
    require(info['source'] == SOURCE and info['workspace'] == obs['workspace'] == WORKSPACE
            and parent['binary'] == info['binary'] == obs['binary'] == PROFILE['CONTROL']
            and info['driver'] == DRIVER and info['server_log_sha256'] == obs['server_log_sha256']
            and (obs['results_sha256'], obs['server_log_sha256'], info['raw'],
                 sha256(trace.read_bytes()).hexdigest()) == RAW[stage], 'strict control identity')
    require(info['capabilities'] == [
        '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
        '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        and '--no-mtp' in argv and port.isdecimal() and 0 < int(port) < 65536
        and obs['server'] == dict(parent['server'], argv=argv,
                                  effective_q4t_environment={'Q4T_SESSION_SAVE_TIMING': '1'}),
        'ordinary inference only')
    requests = [dict(input_tokens=n, max_tokens=256, total_tokens=n + 256, repeats=3)
                for n in lengths]
    ids = {row['response_id'] for row in rows}
    require(obs['plan'] == dict(pilot['plan'], lengths=lengths, requests=requests)
            and obs['exit'] == dict(pilot['exit'], completed=len(lengths))
            and all(obs[k] == parent[k] for k in ('runner', 'capacity', 'build_cache', 'evalscope'))
            and len(ids) == 3 * len(lengths) and ids.isdisjoint(seen)
            and BASE['ARENA']['peak'](parent, obs) <= 0, 'partial order, identity or peak')
    seen.update(ids)
    PARENT.OLD['cleanup'](obs)
    PROFILE['cache_times'](rows)
    CHECK.TILES['check_streams'](rows)
    control = [x for x in PARENT.http('performance', 'balance') if x['length'] in lengths]
    BASE['JOINT']['QUAD']['pairs'](control, rows, lengths)
    outcome = intervals([r for r in rows if r['cache']], info['windows'],
                        trace.read_text().splitlines())
    return (info['pid'], rows), outcome, port


def profile():
    ids = set()
    first, single, port = profile_run('alone', [45056], ids)
    second, ordered, _ = profile_run('sequence', [1024, 4096, 8192, 45056], ids)
    rec, expected = CHECK.exclusive('burst-profile', 750, [first, second], 0)
    home = ROOT + '/burstctrl/.q4t-work/burst-profile/isolated-home'
    require(first[0] != second[0] and port == expected and rec['command'] == [
        'env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
        f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
        f'{ROOT}/burst-diagnostic.py', '--port', port], 'profile servers or driver')
    duration, write, slow = max(single, ordered)
    print('44K slow writes and majority pwrite:', write * 2 > duration and slow > 0)
    return rec['finished']['monotonic'], ids


STORE = runpy.run_path(str(HERE.parent / 'qwen4-35b-projection-store-20261231/verify.py'))
TILES = CHECK.TILES
paired_ids = STORE['paired_ids']
CANDIDATE = ('66a04789c0442a8994dd20195a5697b114c0dcff',
             'cd3e9b079b010fd3e7ce7c52dabf3297953ac568',
             'b9eb38ab3fb98c62b04801d199b4ff1e1d41dce06ed827bfc18f0da3e9ef6e64')
CHECK.PROGRAMS['burst'] = CANDIDATE
SHORT = 'pilot-burst'
LONG = 'cold-burst'
SAVE_LIMIT = 1911.2056
PILOT_IDS = {
    'pilot-burst': (
        'df503f612eb17eb650814879d5784c4a0d584f4dd236d4e7062bd39b55ad0963',
        'b0ec3378ecfbbd5705cedfe939e23101d231cd7aa86ef651ba798550ab96b3e5'),
    'cold-burst': (
        'c63cdf4900c8069f73436181ae5d17251676f783e33bea6c0a7a47a10968f17c',
        '49a805cc24064634049b4f65c97a6fdcd85817ef67175dce023e207b03685856'),
}


def save_time(row):
    save = row['cache'][-1]
    require(save['event'] == 'save' and save['prefix'] == row['actual_input'] - 1
            and save['ms'] > 0, 'save identity')
    return save['ms']


def restore_ms(rows):
    values = []
    for row in rows[1:]:
        event, = row['cache']
        require(row['length'] == 45056 and event['event'] == 'restore'
                and event['prefix'] == 45049 and event['ms'] > 0, 'missing restore')
        values.append(event['ms'])
    require(len(values) == 2, 'restore count')
    return sum(values) / 2


def extra_gate(misses, rows, control):
    if rows[0]['length'] == 45056:
        if save_time(rows[0]) > SAVE_LIMIT:
            misses.append([45056, 'save duration'])
        if restore_ms(rows) >= restore_ms(control):
            misses.append([45056, 'restore duration'])
    else:
        if save_time(rows[3]) >= save_time(control[3]):
            misses.append([4096, 'save duration'])


def pilot(tag, template, previous, ids):
    data, info = read(tag), read(tag + '-modes')
    cold = tag == LONG
    rows = data['rows']
    CHECK.ordinary('burst', data, info)
    require((data['results_sha256'], data['server_log_sha256']) == PILOT_IDS[tag], 'raw run')
    lease, port = CHECK.exclusive(tag, 320 if cold else 520,
                                  [(info['server_pid'], rows)], previous)
    argv = template['server']['argv'].copy()
    argv[5] = port
    require(data['server'] == dict(template['server'], argv=argv) and
            lease['command'] == [*TILES['pilot_command'](tag), port], 'pilot command')
    TILES['check_plan'](data, template, cold)
    TILES['check_streams'](rows)
    CHECK.RUN.OLD['cleanup'](data)
    parent = TILES['read'](TILES['CONTROL']) if cold else template
    require(CHECK.BASE['ARENA']['peak'](parent, data) <= 0
            and data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    STORE['paired_ids'](parent['rows'], rows, ids, 3 if cold else 6)
    result = STORE['judge'](parent['rows'], rows, [45056] if cold else [1024, 4096])
    require(info['layer_save'] == [], 'unexpected layer saves')
    extra_gate(result['misses'], rows, read('alone')['rows'] if cold else parent['rows'])
    require(result == read(tag + '-result'), 'pilot decision')
    print(tag, result['misses'] or 'pass')
    return result['misses'], lease['finished']['monotonic']


def pilots(extra=()):
    require(list(PILOT_IDS) in ([SHORT], [SHORT, LONG]), 'pilot order')
    CHECK.scope(HERE, PILOT_IDS, FILES.union(extra))
    template = CHECK.control()
    previous, ids = profile()
    misses = []
    for tag in PILOT_IDS:
        require(not misses, 'continued after stop')
        misses, previous = pilot(tag, template, previous, ids)
    return misses, previous, ids


NUMERIC = 'numeric-burst'
NUMERIC_FILES = {
    'pair.cpp.in', 'peer.cpp.in', 'cache-contracts.txt', 'short-write.txt',
    'contracts.txt', 'row-mix.cu.in',
} | {
    NUMERIC + end for end in ('.json', '-lease.json', '-window.json', '-queries.jsonl')
}
HOST_HASHES = {
    'pair.cpp.in': 'e9a632b00cdac56e6a49e3cb7bdd3624ca371dc5d52c54f310900a7e402dce9b',
    'peer.cpp.in': '43ce589e82a3e115506351d8cc46d2205b7e9a3bb935b21aa63778de1939859e',
    'cache-contracts.txt': '95cbd084cc108eacf799a33234f546f55130899eef6054d7f593984d6ad11f60',
}
HASHES = {
    'binary': '1dcc4c1744b963f17685d79eec41e93ea364d020e932e45c7addb70f21b5bdaf',
    'expanded': '5eb21d2bc1f3498e85864e38f3407cd4d5bf824bdca661adeca27b982d7722e6',
    'contracts': 'a98823033ac3b19bd69d6b8aab85cf67515153d8ce6a7a0bde2f329d5e39174d',
    'mix_source': 'bdbbf01ec3a1a8533519e73e1c459b72656dcb05f638d29b736412c011084d6a',
    'scan_source': '82ebd7c387ecec505d63acab03e0ba742d03580d9b07df56e08f6e8bf96ef058',
    'scan_program': '8adceb17fb4d9ebf46df05f32d472b9e89b88508c8b47847de737735c715d0ef',
    'capture_source': 'ac04bd9cc135c362be9ac86531c6976c85866d9496f60bd7b497cd191c1ec7ff',
    'driver': '10a232405500872fc91ea1c7598665e9c387cb01afca4069c50b89a3f410292e',
    'reference_script': '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
}


def stage_command(tag, record, port):
    home = f'{ROOT}/burst/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-burst', 'burst-validation': 'full-burst',
              'burst-natural': 'natural-burst'}[tag]
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{ROOT}/{driver}.py', CANDIDATE[2], '--port', port],
            'stage driver or binary')


def diagnostics(previous):
    lease, port = CHECK.exclusive(NUMERIC, 600, [], previous)
    stage_command(NUMERIC, lease, port)
    samples = [json.loads(line) for line in
               (HERE / (NUMERIC + '-queries.jsonl')).read_bytes().splitlines()]
    obs = read(NUMERIC)
    STORE['numeric_processes'](read(NUMERIC + '-window'), samples, obs['processes'])
    require(sha256(STORE['capture_source']().encode()).hexdigest() == obs['capture_source'],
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
    require((HERE / 'short-write.txt').read_bytes() ==
            (BASE['HERE'] / 'short-write.txt').read_bytes(), 'positive partial write failed')
    for name, digest in HOST_HASHES.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, 'host contracts')
    print('ordered writes, GDN, HC, vocabulary, 45 captures, CPU and text checks passed')
    return lease['finished']['monotonic']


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
    require(sha256(STORE['capture_source']().encode()).hexdigest() == HASHES['capture_source'] and
            sha256((HERE / 'row-mix.cu.in').read_bytes()).hexdigest() == HASHES['mix_source'],
            'reconstructed projection and vocabulary probe')
    fixture = subprocess.check_output(
        ['git', '-C', engine, 'show', CANDIDATE[0] + ':tests/server_session_isolation_test.cpp'],
        text=True)
    marker = 'struct SessionCacheTestPeer {\n'
    fixture = fixture.replace(marker, marker + (HERE / 'peer.cpp.in').read_text())
    fixture += '\n' + (HERE / 'pair.cpp.in').read_text()
    require(sha256(fixture.encode()).hexdigest() ==
            '82e7f25430f7a4a8bb2a262fc6693cfed92394333398f87b394d324924a2bbc4',
            'prefix CPU probe')
    print('GDN, projection, capture and cache probe sources match')


STAGING = CHECK.BASE['STAGING']
RUN = CHECK.RUN
PROGRAM = STAGING['HC']['rules']()
PROGRAM.HERE = HERE
PROGRAM.OLD['RUNNER'] = RUN.OLD['RUNNER']
PROGRAM.PROGRAM['prefix-burst'] = CANDIDATE[2]
PROGRAM.WORKSPACE['prefix-burst'] = CANDIDATE[1]
RAW_FULL = {
    'small': (
        '39cd7da91a67bb66a77ba642ca75d273876ca203a719fccd5e523ece190b1a8e',
        'd5206ffcd5b292f95ea72514df1fd5bcf530efdf0cedb7463306f8e71f73ad20'),
    'long': (
        '53e0aada360fadb048e39c1925c5de5f78107de14913b2dff100130740f3c155',
        '7af8b3992b9fab954cb5a253c9af2f2db2f68f4b83e0cc1c2a0bd17cf585db2e'),
    'performance': (
        '74a22d478687ce67e17d0616a6d9eb04c71fadf859386285c2048eab44f529bc',
        'b09638d58c87cbcc74d9bb334e070a1399a7689cf95f10cbf10f8ddb4d3b306b'),
}
FULL_FILES = {tag + suffix for tag in ('small', 'long', 'performance')
              for suffix in ('.json', '-modes.json')} | {
    'burst-validation' + end for end in ('-result.json', '-lease.json', '-queries.jsonl', '-window.json')
}


def validation(previous, ids):
    manifest = RUN.OLD['read']('quality')
    servers = []
    for tag, tasks in [('small', manifest[:9]), ('long', manifest[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = RUN.read(tag)
        CHECK.ordinary('burst', data, info)
        require((data['results_sha256'], data['server_log_sha256']) == RAW_FULL[tag],
                'validation identity')
        require(CHECK.BASE['ARENA']['peak'](parent, data) <= 0 and all(
            parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity', 'runner',
                                           'evalscope')) and data['server_log_sha256'] !=
            parent['server_log_sha256'] and data['results_sha256'] != parent['results_sha256'],
            'validation conditions')
        before = RUN.http(tag, 'balance')
        after = PROGRAM.http(tag, 'prefix-burst')
        paired_ids(before, after, ids, 15 if tasks is None else len(tasks))
        require([r['output_sha256'] for r in before] == [r['output_sha256'] for r in after],
                'validation outputs')
        if tasks is not None:
            require(RUN.OLD['quality'](before, tasks) == RUN.OLD['quality'](after, tasks)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        require(not info['layer_save'], 'unexpected layer writes')
        servers.append((info['server_pid'], after))
    lease, port = CHECK.exclusive('burst-validation', 4800, servers, previous)
    stage_command('burst-validation', lease, port)
    require(read('small')['server']['argv'][5] == port and len({p for p, _ in servers}) == 3,
            'three validation servers')
    result = STORE['five'](before, after, CHECK.BASE['PARENT'].read('performance')['rows'])
    require(result == read('burst-validation-result'), 'five-tier HTTP decision')
    # Descriptive partition of identical cold prompts in two launches.
    # Always apply the gates above to the complete HTTP observations.
    for tag, n in [(SHORT, 4096), (LONG, 45056)]:
        delta = STORE['save_delta'](read(tag)['rows'], after, n)
        print(n, 'full minus pilot in ms (TTFT, save, remainder)', delta)
    print('11 retrievals and 15 performance streams verified', result['misses'])
    return result['misses'], lease['finished']['monotonic']


NATURAL_FILES = {'natural.json', 'natural-modes.json'} | {
    'burst-natural' + suffix for suffix in ('-lease.json', '-window.json', '-queries.jsonl')}


def natural_gains(before, after):
    misses = []
    for n in ('1024', '4096', '16384'):
        a, b = before[n], after[n]
        if b['first_s'] >= a['first_s']:
            misses.append([n, 'first token'])
        if b['elapsed_s'] >= a['elapsed_s']:
            misses.append([n, 'total'])
        if b['decode_tps'] < (1.02 if n == '16384' else 1.05) * a['decode_tps']:
            misses.append([n, 'decode'])
    return misses


def natural_cache(data, seen):
    events = data['server']['cache']
    offset = 0
    for row in data['rows']:
        q = row['q4t']
        request = q['request_id']
        require(request and request not in seen, 'natural request reused')
        seen.add(request)
        if row['length'] == 1024:
            continue
        require(offset + 2 <= len(events), 'missing natural cache events')
        elapsed = 0.0
        for name, source, prefix in [('restore', 'session', 0),
                                     ('save', 'shared', q['prompt_tokens'] - 1)]:
            entry = events[offset]
            require(isinstance(entry['ms'], str), 'expected a logged millisecond string')
            ms = float(entry['ms'])
            require(entry['event'] == name and entry['request'] == request
                    and entry['layout'] == 'target' and entry['source'] == source
                    and entry['error'] == 'none' and entry['prefix'] == str(prefix)
                    and math.isfinite(ms) and ms >= 0 and (name == 'restore' or ms > 0),
                    'natural cache identity or duration')
            elapsed += ms
            offset += 1
        require(math.isfinite(q['first_s']) and elapsed < q['first_s'] * 1000,
                'natural cache outside first token window')
    require(offset == len(events), 'extra natural cache events')


def natural(previous, ids):
    before, after = RUN.read('natural'), read('natural')
    info = read('natural-modes')
    lease, port = CHECK.exclusive('burst-natural', 900, [], previous)
    stage_command('burst-natural', lease, port)
    window = read('burst-natural-window')
    samples = [json.loads(line) for line in (HERE / 'burst-natural-queries.jsonl').read_bytes().splitlines()]
    CHECK.GDN['ordered_pids'](samples, window[0]['monotonic'], window[1]['monotonic'],
                              [info['server_pid']])
    CHECK.BASE['natural_window'](after['rows'], window)
    # The older transcript pins the prompt bytes. Do not use its speculative
    # speeds. The plain run is separately checked against the same inputs.
    RUN.reference_report(before)
    PROGRAM.PROGRAM['expert'] = CANDIDATE[2]
    PROGRAM.reference_report(after)
    STAGING['HC']['same_responses'](before['rows'], after['rows'])
    STAGING['plain']()
    plain = STAGING['RUN'].read('plain')
    matched = STAGING['plain_summary'](plain, after)
    server = after['server']
    require(CHECK.BASE['ARENA']['peak'](before['server'], server) <= 0
            and info['source'] == CANDIDATE[0] and info['workspace'] == CANDIDATE[1]
            and info['lines'] == read('cold-burst-modes')['lines']
            and sorted(info['projections']) == sorted(CHECK.BASE['ARENA']['PROJECTIONS'])
            and info['storage'] == [CHECK.PRIOR['STORAGE'] + '1'] and not info['preallocated']
            and info['server_log_sha256'] == server['server_log'] == 'b6b8192de0cc8a9ac80781f07a079f70b05a1bc3da396680547403080787a94b'
            and not info['layer_save'],
            'natural mode, process or peak')
    natural_cache(before, ids)
    natural_cache(after, ids)
    require(matched == {1024: {'first_s': False, 'decode_tps': False, 'elapsed_s': False}, 4096: {'first_s': False, 'decode_tps': False, 'elapsed_s': False}, 16384: {'first_s': False, 'decode_tps': False, 'elapsed_s': False}}, 'plain vLLM comparison')
    misses = natural_gains(before['q4t'], after['q4t'])
    print('natural medians vs strict', misses or 'pass', 'vs non-speculative vLLM', matched)
    return misses


def verify():
    misses, previous, ids = pilots(NUMERIC_FILES | FULL_FILES | NATURAL_FILES)
    require(not misses and len(PILOT_IDS) == 2, 'two pilot gates')
    misses, previous = validation(diagnostics(previous), ids)
    require(not misses, 'five-tier gate')
    require(natural(previous, ids) == [], 'natural decision')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT',
                        help='also compare probe source hashes using the measured Git revisions')
    options = parser.parse_args()
    verify()
    if options.check_sources is not None:
        check_sources(options.check_sources)
