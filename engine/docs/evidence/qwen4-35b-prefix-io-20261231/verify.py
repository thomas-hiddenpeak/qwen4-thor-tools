"""Reconstruct the Thor ordinary HTTP timing diagnosis and its decision."""

from collections import Counter
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / 'qwen4-35b-ordered-stages-20261231/verify.py'
_spec = importlib.util.spec_from_file_location('prior_stages', HISTORY)
CHECK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CHECK)
# Use an independent reader over the current artifacts, preserving the
# original parent and the registered decision in the preceding workspace.
CHECK.HERE = HERE
read = CHECK.read
require = CHECK.require
PARENT = CHECK.RUN
BASE = CHECK.BASE
ROOT = CHECK.TILES['ROOT']
CONTROL = '48b3271a1906667aa12a8c5569ef7deaa2573d8b253fd1d9eec823917f886231'
WORKSPACE = 'a6514969705e959c056c6d0b9a610c240b85c3b5'
SOURCE = '3d388be78b99f2657e2eb1271b42b56ebad30cd6'
DRIVER = '5132fedcf8b512ad6217e43bf2e35bcd29b9c697da0cefb5bea7a61819b61ca2'
CATEGORIES = dict(H='wait_header', I='input', W='pwrite', A='reply', R='pread',
                  O='output', X='other', U='unknown')
BASE_FILES = {'baseline.json', 'baseline-lease.json', 'baseline-window.json',
              'baseline-queries.jsonl', 'worker.json', 'worker.txt'}


def estimate(line, duration):
    """Clip adjacent poll intervals to the event. Offsets are integer us."""
    observations = []
    for item in line.split():
        require(re.fullmatch(r'-?[0-9]{1,10}[A-Z]', item) and item[-1] in CATEGORIES,
                'worker state')
        observations.append((int(item[:-1]), CATEGORIES[item[-1]]))
    require(len(observations) > 26 and 0 < duration
            and observations[0][0] <= 0 < observations[1][0]
            and observations[-2][0] < duration <= observations[-1][0], 'worker window')
    times = Counter()
    for (lo, name), (hi, _) in zip(observations, observations[1:]):
        require(lo < hi, 'worker chronology')
        times[name] += min(duration, hi) - max(lo, 0)
    require(sum(times.values()) == duration, 'worker coverage')
    return times, len(observations) - 1


def save(data, event, charge):
    prefix = event['prefix']
    size = CHECK.RULES['aligned_bytes'](prefix)
    require(all(type(v) in (int, float) and math.isfinite(v) for v in data.values())
            and data['success'] == data['valid'] == 1 and data['incremental'] == 0
            and 0 < data['data_bytes'] <= size == data['file_span'] == data['disk_bytes']
            and data['allocated_bytes'] >= 0 and data['allocated_bytes'] % 512 == 0
            and not data['reused_bytes'] and not data['reused_blocks'], 'saved layout')
    current = charge + max(size, data['allocated_bytes'])
    require(current == event['disk_bytes'] <= (8 << 30), 'cumulative disk charge')
    require(data['copy_api_calls'] == data['padding_calls'] == data['pwrite_calls']
            == data['in_write_sha256_calls'] > 0 and data['sha256_calls'] == data['sha256_ms'] == 0
            and 0 <= data['slow_writes'] <= data['pwrite_calls'], 'interleaved hashing')
    dispatch = data['pwrite_ms']
    require(0 < data['in_write_sha256_ms'] <= dispatch and 0 < data['max_write_ms'] <= dispatch
            and 0 < data['copy_api_ms'] and abs(data['wall_ms'] - event['ms']) < 5
            and data['wall_ms'] + .01 >= dispatch + data['copy_api_ms'], 'save timing')
    return current


def intervals(rows, windows, lines):
    require(len(rows) == len(windows) == len(lines) == 12, 'four save / restore pairs of hits')
    charge = 0
    for i, (row, record, trace) in enumerate(zip(rows, windows, lines, strict=True)):
        event = row['cache'][-1]
        duration = round(1000 * event['ms'])
        op = 'save' if i % 3 == 0 else 'restore'
        require(event['event'] == record['event'] == op and record['id'] == row['response_id']
                and event['prefix'] == row['actual_input'] - 1 and event['error'] == 'none'
                and event['source'] == 'shared' and event['layout'] == 'target',
                'request to sample mapping')
        start = row['timing']['start_monotonic_seconds']
        end = record['end']
        require(start < end - duration * 1e-6 < end < start + row['ttft']
                and start < record['prior_poll'] < end, 'cache within client time')
        times, count = estimate(trace, duration)
        require(dict(times) == record['estimated_us'] and record['samples'] == count
                and times['pwrite' if op == 'save' else 'pread'] > 0, 'worker classification')
        if op == 'save':
            charge = save(record['save'], event, charge)
        else:
            require('save' not in record, 'restore attributed as a write')
    return 2 * windows[-3]['estimated_us']['pwrite'] > round(rows[-3]['cache'][-1]['ms'] * 1000)


def cache_times(rows):
    for row in rows:
        times = [item['ms'] for item in row['cache']]
        require(all(type(ms) in (int, float) and math.isfinite(ms) and ms >= 0
                    for ms in times) and sum(times) < 1000 * row['ttft'],
                'cache time outside first token window')


def diagnostic():
    obs = read('baseline')
    info = read('worker')
    parent = PARENT.read('performance')
    rows = obs['rows']
    record, port = CHECK.exclusive('baseline', 1100, [(info['pid'], rows)], 0)
    home = ROOT + '/prefix-io-control/.q4t-work/baseline/isolated-home'
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{ROOT}/prefix-io-diagnostic.py', '--port', port],
            'diagnosis launcher')
    argv = parent['server']['argv'].copy()
    argv[0], argv[5] = ROOT + '/balance-program/q4t', port
    require(info['source'] == SOURCE and info['workspace'] == obs['workspace'] == WORKSPACE
            and parent['binary'] == info['binary'] == obs['binary'] == CONTROL
            and info['driver'] == DRIVER and info['server_log_sha256'] == obs['server_log_sha256']
            and obs['server_log_sha256'] == '19ec1f977acc4ee82eb2ba3720a08a0751a4dc581c248fd33432bf532ccfeb6a'
            and obs['results_sha256'] == '99178d918093123fea26b9c1bde592d1635bfd4cc98ad1191ff7bbcabc1b7211'
            and info['raw'] == '5d7762e9dc14c33bf58b38f357322a8928f1dd6b949ca7e8c34daba3b536d9cc'
            and sha256((HERE / 'worker.txt').read_bytes()).hexdigest() == 'fed85da70914982f338431ef7ef690d4ad8cf59743ea12cf668bf84471b2033c',
            'diagnostic identities')
    require(info['capabilities'] == [
        '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
        '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        and '--no-mtp' in argv and obs['server'] == dict(parent['server'], argv=argv,
            effective_q4t_environment={'Q4T_SESSION_SAVE_TIMING': '1'}), 'ordinary server mode')
    require(all(obs[key] == parent[key] for key in
                ('runner', 'capacity', 'build_cache', 'plan', 'exit', 'evalscope'))
            and len({r['response_id'] for r in rows}) == 15
            and BASE['ARENA']['peak'](parent, obs) <= 0, 'same performance plan or peak')
    PARENT.OLD['cleanup'](obs)
    cache_times(rows)
    CHECK.TILES['check_streams'](rows)
    BASE['JOINT']['QUAD']['pairs'](PARENT.http('performance', 'balance'), rows, BASE['JOINT']['TIERS'])
    heavy = intervals(rows[3:], info['windows'], (HERE / 'worker.txt').read_text().splitlines())
    print('200K cache worker pwrite exceeds half of save time:', heavy)
    return heavy, record['finished']['monotonic']


CANDIDATE = ('c03f66c476094c945b34c29f0296a339c5ffb831',
             'fedbe5a4dd65538a82087f352ab0eb5520bdca50',
             '9a29e2e2b4ac4742727299386db7f887997088037fc6b6fb1a662c716845d264')
CHECK.PROGRAMS['kvstage'] = CANDIDATE
CHECK.RAW.update({
    'cold-kvstage': (
        'db1960893224aad8558076fee84a474591b5dc8b688e54ec02e9419cafc0d41e',
        '038ecbae8c162e7cf82cc198626ac63ee3ad903f035c8704fa66189e1b04b080'),
})


def prepared(rows, lines):
    expected = [r for r in rows if r['length'] in (45056, 204800)
                and r['cache'][-1]['event'] == 'save']
    require(len(lines) == len(expected), 'missing or unexpected preparation')
    for row, line in zip(expected, lines):
        save = row['cache'][-1]
        prefix = save['prefix']
        ready = (prefix - 1) // 8192 * 8192
        # Ten layers, 2048 bytes per KV row. Partial blocks and the entire
        # last pending chunk are copied only at the final boundary.
        blocks = ready // 4096 * 10
        header = (f"[prefix-kv] request={row['response_id']} prefix={prefix} "
                  f"ready={ready} blocks={blocks} ")
        parts = re.fullmatch(re.escape(header) + r'early_ms=([0-9]+\.[0-9]{3}) '
                             r'tail_ms=([0-9]+\.[0-9]{3}) saved=1', line)
        require(parts, 'early immutable KV block count')
        early, tail = map(float, parts.groups())
        require(early > 0 and tail > 0 and abs(early + tail - save['ms']) <= .001001,
                'incomplete cache save time')


def first_tokens(decision):
    return [[n, 'uncached first token'] for n in (45056, 204800)
            if str(n) in decision['changes']
            and decision['changes'][str(n)]['first_ms'][0] >= 0]


def cold():
    tag = 'cold-kvstage'
    CHECK.scope(HERE, [tag], BASE_FILES)
    heavy, previous = diagnostic()
    require(heavy, 'did not meet write diagnostic threshold')
    template = CHECK.control()
    data, info = read(tag), read(tag + '-modes')
    rows = data['rows']
    CHECK.ordinary('kvstage', data, info)
    require((data['results_sha256'], data['server_log_sha256']) == CHECK.RAW[tag],
            'raw HTTP identities')
    lease, port = CHECK.exclusive(tag, 320, [(info['server_pid'], rows)], previous)
    argv = template['server']['argv'].copy()
    argv[5] = port
    require(data['server'] == dict(template['server'], argv=argv) and
            lease['command'] == [*CHECK.TILES['pilot_command'](tag), port], 'HTTP command')
    CHECK.TILES['check_plan'](data, template, True)
    CHECK.TILES['check_streams'](rows)
    PARENT.OLD['cleanup'](data)
    parent = CHECK.TILES['read'](CHECK.TILES['CONTROL'])
    require(BASE['ARENA']['peak'](parent, data) <= 0 and
            data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    CHECK.PRIOR['V']['save_ms'](data)
    ids = {r['response_id'] for r in read('baseline')['rows']}
    require(len(ids.union(r['response_id'] for r in rows)) == 18, 'reused response')
    cache_times(rows)
    prepared(rows, info['staging'])
    # Reuse all prior rowhead requirements. The new cold TTFT protection is
    # additive and uses the first observation, not the median across hits.
    result = CHECK.assess('rowhead', parent['rows'], rows, [45056])
    require(result == read(tag + '-result'), 'pilot comparison')
    return result['misses'] + first_tokens(result)

def verify():
    misses = cold()
    require(misses == [[45056, 'uncached first token']], 'changed HTTP decision')
    print('44K ordinary candidate NO_GO:', misses)


if __name__ == '__main__':
    verify()
