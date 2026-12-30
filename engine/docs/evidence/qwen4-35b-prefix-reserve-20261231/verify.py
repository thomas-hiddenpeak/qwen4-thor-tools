"""Recheck ordinary 35B long-prefix allocation and full-head inference."""

from hashlib import sha256
import json
import re
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
V = runpy.run_path(str(HERE.parent / 'qwen4-35b-vocab-20261231/verify.py'))
TILES = V['TILES']
GDN = V['GDN']
BASE = V['PARENT']
RUN = V['RUN']
require = RUN.require
PROGRAM = 'dd385beb8232bb09a2ba0ccab541ead4cbd3f3d8e39b2ed15cce7d5f677f01c1'
SOURCE = 'bc62149167ad0fbb8b08186787db1addf75fda3f'
WORKSPACE = '2a82da131e6b27fe6617b4757691e8b5e2b2b070'
COLD = 'cold-reserve'
SHORT = 'pilot-reserve'
STORAGE = '[35b] stored_vocab rows=248320 bytes=786929152 dense=1017118720 split='
RESERVED = '[35b] shared_prefix_reserve requested=1131880448 allocated=1131884544 span=0'


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def samples(tag, lease):
    raw = (HERE / (tag + '-queries.jsonl')).read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    require(sha256(raw).hexdigest() == lease['retained_samples_sha256']
            and len(records) == lease['retained_samples'], 'retained monitor queries')
    return records


def preflight(info, receipt, queries, start, end, cold):
    require((info['workspace'], info['binary']) == (WORKSPACE, PROGRAM)
            and info['early_error'] == ("FileNotFoundError: [Errno 2] No such file or directory: '"
                                        + TILES['ROOT'] + "/reserve/tools/evalscope/.venv/bin/python'")
            and info['runner']['event'] == 'runner_start' and info['runner']['mode'] == 'performance'
            and info['log_sha256'] ==
            '9f21d718a656bfc742a2c4e8b56fb223dadf02b0cb22845fdc3c23bfc5940815',
            'retained pre-launch failure')
    inventory = info['inventory']
    require(set(inventory) == {'events.jsonl', 'performance-plan.json', 'response_identity.py',
                               'CMakeCache.txt', 'commit.txt', 'binary.sha256', 'run_acceptance.py',
                               'worktree.patch'}
            and inventory['binary.sha256'] == sha256(PROGRAM.encode()).hexdigest()
            and inventory['commit.txt'] == sha256((WORKSPACE + '\n').encode()).hexdigest()
            and inventory['worktree.patch'] == sha256(b'').hexdigest()
            and inventory['CMakeCache.txt'] == cold['build_cache']
            and inventory['run_acceptance.py'] == cold['runner'], 'preflight inventory')
    port = receipt['command'][-1]
    lo, hi = start['monotonic'], end['monotonic']
    require(receipt['status'] == end['status'] == 'COMMAND_FAILED'
            and type(receipt['child_returncode']) is int and receipt['child_returncode'] == 1
            and start['event'] == 'lease_acquired' and end['event'] == 'lease_released'
            and start['pid'] == end['pid'] == receipt['finished']['pid'] > 0
            and lo < info['runner']['monotonic_seconds'] < hi <= receipt['finished']['monotonic']
            <= lo + 5 and all(sample['pids'] == [] for sample in queries)
            and port.isdecimal() and 0 < int(port) < 65536
            and receipt['command'] == [*TILES['pilot_command'](COLD), port], 'failed command')
    GDN['ROUND']['monitor'](receipt, queries, lo, hi, 3)


def mode(data, log, split=0):
    require((log['source'], log['workspace'], data['binary']) == (SOURCE, WORKSPACE, PROGRAM)
            and data['workspace'] == WORKSPACE
            and log['server_log_sha256'] == data['server_log_sha256']
            and log['lines'] == ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                                 '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
            and sorted(log['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and log['storage'] == [STORAGE + str(split)]
            and '--no-mtp' in data['server']['argv']
            and not data['server']['effective_q4t_environment']
            and not data['server']['removed_environment'], 'source, storage or ordinary mode')


def bound(tag, seconds, servers, previous):
    record = read(tag + '-lease')
    window = read(tag + '-window')
    rows = [r for _, batch in servers for r in batch]
    observed = samples(tag, record)
    require(window[0]['monotonic'] > previous and record['status'] == 'COMPLETED'
            and type(record['child_returncode']) is int and record['child_returncode'] == 0
            and record['lock_path'] == 'gpu-exclusive.lock' and record['external_lease'] is False
            and record['poll_interval_seconds'] == 1.0 and record['performance_acceptance'] is False,
            'lease status or stage ordering')
    GDN['monitor_session'](record, observed)
    BASE['JOINT']['check_window'](window, record, seconds, rows)
    if servers:
        GDN['ordered_pids'](observed, window[0]['monotonic'], window[1]['monotonic'],
                            [pid for pid, _ in servers])
        GDN['check_coverage'](observed, servers)
    port = record['command'][-1]
    require(port.isdecimal() and 0 < int(port) < 65536, 'server port')
    return record, port


def reservation(data, info, cold):
    require(info['preallocated'] == ([RESERVED] if cold else []), 'prefix selection')
    if cold:
        V['save_ms'](data)
    for row in data['rows']:
        require(sum(ev['ms'] for ev in row['cache']) < 1000 * row['ttft'], 'cache event bound')


def pilot(tag, parent, template, previous):
    data, log = read(tag), read(tag + '-modes')
    cold = tag == COLD
    rows = data['rows']
    mode(data, log)
    record, port = bound(tag, 315 if cold else 520, [(log['server_pid'], rows)], previous)
    args = list(template['server']['argv'])
    args[5] = port
    require(data['server'] == dict(template['server'], argv=args)
            and record['command'] == [*TILES['pilot_command'](tag), port]
            and len({r['response_id'] for r in rows}) == (3 if cold else 6), 'pilot command')
    TILES['check_plan'](data, template, cold)
    TILES['check_streams'](rows)
    RUN.OLD['cleanup'](data)
    require(BASE['ARENA']['peak'](parent, data) <= 0
            and data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    reservation(data, log, cold)
    result = TILES['RULES']['decode_decision'](parent['rows'], rows,
                                             [45056] if cold else [1024, 4096])
    require(json.loads(json.dumps(result, allow_nan=False)) == read(tag + '-result')
            and not result['misses'], 'HTTP gate')
    print(tag, 'ordinary pilot passed', result['changes'])
    return record['finished']['monotonic']


def pilots():
    receipt = read('preflight-lease')
    preflight(read('preflight'), receipt, samples('preflight', receipt),
              *read('preflight-window'), read(COLD))
    control = TILES['CONTROL']
    require(not TILES['pilot'](control), '44K HTTP control')
    parent = V['ROW']['control']()
    require(parent['results_sha256'] ==
            'ed0657a5a830121ef1c289e441a8cbb1f7d1d5be940747fb84032be99557f5ba',
            'short HTTP control')
    end = pilot(COLD, TILES['read'](control), parent, receipt['finished']['monotonic'])
    return pilot(SHORT, parent, parent, end)

NUMERIC = 'numeric-reserve'
STAGING = BASE['STAGING']


def stage_command(tag, record, port):
    root = TILES['ROOT']
    home = f'{root}/reserve/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'check-reserve', 'validation': 'full-reserve',
              'natural': 'natural-reserve'}[tag]
    suffix = [PROGRAM] if tag != 'natural' else []
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{root}/{driver}.py', *suffix, '--port', port],
            'stage driver or binary')


def cpu_contracts():
    current = HERE / 'cache-contracts.txt'
    tested = current.read_text().splitlines()
    require(sha256(current.read_bytes()).hexdigest() ==
            'fe4936ed47dbad1e15e0812145580aac5a7e7903ba476229deca2a69d8de26af'
            and tested[-1] == '33 tests, 33 passed, 0 failed, 0 skipped', 'worker contracts')
    extra = {'[PASS] cache_io_prefix_reservation_requires_admitted_size_and_domain',
             '[PASS] cache_io_reserved_prefix_preserves_eof_and_retiring_on_short_write'}
    selected = [x for x in tested if x.startswith('[PASS] ')]
    old = (BASE['HERE'] / 'cache-contracts.txt').read_text().splitlines()
    require(len(set(selected)) == len(selected) == 33
            and set(selected) == extra | {x for x in old if x.startswith('[PASS] ')},
            'preserved and new storage tests')
    BASE['short_writes']((HERE / 'short-write.txt').read_text().splitlines())
    require((HERE / 'contracts.txt').read_bytes() == (BASE['HERE'] / 'contracts.txt').read_bytes(),
            '61 required text cases')


def capture_source():
    probe = (HERE / 'capture-test.cpp.in').read_text()
    require(sha256(probe.encode()).hexdigest() ==
            '48ecb4ed708204d241c54b6f486bd3f59609035368ad365436b65cc0e52f1031', 'probe identity')
    source = (HERE.parents[2] / 'tools/verify/text_capture.cpp').read_text()
    for old, new in [
        ('#include "q4t/model/model_owner.h"',
         '#include "q4t/model/model_owner.h"\n#include "src/model/vocab_storage.cuh"'),
        ('void Capture(', probe + '\nvoid Capture('),
        ('cfg.max_prefill = 512;', 'cfg.max_prefill = 4096;'),
        ('  CheckExperts(model);', '  CheckVocab(model);\n  CheckExperts(model);'),
    ]:
        require(source.count(old) == 1, 'capture insertion point')
        source = source.replace(old, new)
    return source


def numeric(obs, baseline, source):
    require(obs['capture_source'] == sha256(source.encode()).hexdigest()
            and obs['binary'] == '27b70527e64b8f11e8cc04cddc3b3da63dbe35d59480c3f7fc28737558bd2d1d'
            and obs['expanded'] == 'd6b1a388672af50db556393a0b3b5c65d524b9ef91a3b71ee4d4e27c6544a8b5'
            and obs['driver'] == 'a99f93d6123518cb0850e59d365e8dd320b773b4481bf0ced332d4e3d5375760'
            and obs['contracts'] == '86a0cd3b427eebb1d8b52cff2876afacc3fa9616961270d66dc209978a1f933c'
            and obs['reference_script'] ==
            '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
            'numerical diagnostics identity')
    require(obs['capture'] == [
        'ordered_projection=pass cases=24',
        'stored_vocab=pass words_per_layout=508559360 layouts=2 head_rows=12 single_rows=8 negative=2',
        'expert_decode=pass layers=3 lanes=6144',
        'layers=40 slots=2 first=11751 second=13 decode_equal=1',
    ] and obs['storage'] == [STORAGE + '1', STORAGE + '0'], 'both layouts and 40 layers')
    reference = obs['comparison']
    require(len(obs['captures']) == 45 and obs['captures'] == baseline['captures']
            and reference == baseline['comparison']
            and reference['first'] == reference['native_first'] == 11751
            and reference['second'] == reference['native_second'] == 13
            and all(0 <= reference[k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'capture or CPU tolerance')


def diagnostics(previous):
    record, port = bound(NUMERIC, 600, [], previous)
    stage_command(NUMERIC, record, port)
    observations = samples(NUMERIC, record)
    pids = {p for sample in observations for p in sample['pids']}
    require(len(pids) == 1, 'sole numerical model process')
    lo, hi = read(NUMERIC + '-window')
    GDN['ordered_pids'](observations, lo['monotonic'], hi['monotonic'], list(pids))
    cpu_contracts()
    numeric(read(NUMERIC), RUN.read(BASE['NUMERIC']), capture_source())
    print('storage contracts, 61 text cases, two layouts and CPU comparison passed')
    return record['finished']['monotonic']

CANDIDATE = STAGING['HC']['rules']()
CANDIDATE.HERE = HERE
CANDIDATE.OLD['RUNNER'] = RUN.OLD['RUNNER']
CANDIDATE.PROGRAM.update(reserve=PROGRAM, expert=PROGRAM)
CANDIDATE.WORKSPACE['reserve'] = WORKSPACE


def accounted(rows, markers):
    seen = []
    events = [ev for row in rows for ev in row['cache'] if ev['event'] == 'save']
    previous = 0
    for event in events:
        size = TILES['RULES']['aligned_bytes'](event['prefix'])
        charged = event['disk_bytes']
        require(previous + size <= charged <= 8 << 30 and charged % 512 == 0,
                'actual prefix disk charge')
        if size >= 512 << 20:
            require(len(markers) > len(seen), 'missing long prefix reservation')
            message = markers[len(seen)]
            match = re.fullmatch(r'\[35b\] shared_prefix_reserve requested=(\d+) '
                                 r'allocated=(\d+) span=0', message)
            require(match is not None and int(match[1]) == size and int(match[2]) % 512 == 0
                    and size <= int(match[2]) == charged - previous,
                    'anonymous extent, disk charge or EOF')
            seen.append(message)
        previous = charged
    require(markers == seen, 'extra or missing reservation')


def five(before, after, earlier):
    tiers = BASE['JOINT']['TIERS']
    result = TILES['RULES']['decode_decision'](before, after, tiers)
    # Preserve the same 44K saving limit used to promote the ordinary parent.
    def time(rows):
        row = next(r for r in rows if r['length'] == 45056)
        saved = row['cache'][-1]
        require(saved['event'] == 'save' and saved['prefix'] == 45049
                and 0 < saved['ms'] < row['ttft'] * 1000, '44K cold prefix')
        return saved['ms']
    current, previous, original = map(time, (after, before, earlier))
    require(original == 2389.007 and previous == 1906.247, '44K historical gate')
    result['save_ms'] = [original, previous, current]
    if current > .8 * original:
        result['misses'].append((45056, '44K prefix save'))
    return json.loads(json.dumps(result, allow_nan=False))


def validation(previous):
    manifest = RUN.OLD['read']('quality')
    servers, logs = [], set()
    for tag, tasks in [('small', manifest[:9]), ('long', manifest[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = RUN.read(tag)
        mode(data, info)
        logs.add(data['server_log_sha256'])
        require(BASE['ARENA']['peak'](parent, data) <= 0
                and all(parent[key] == data[key] for key in
                        ('exit', 'build_cache', 'plan', 'capacity', 'runner', 'evalscope'))
                and data['server_log_sha256'] != parent['server_log_sha256']
                and re.fullmatch('[a-f0-9]{64}', data['results_sha256'])
                and data['results_sha256'] != parent['results_sha256'], 'validation conditions')
        before = RUN.http(tag, 'balance')
        after = CANDIDATE.http(tag, 'reserve')
        accounted(after, info['preallocated'])
        for row in after:
            require(sum(ev['ms'] for ev in row['cache']) < 1000 * row['ttft'],
                    'client first token bounds')
        if tasks is not None:
            RUN.OLD['cache_paths'](before, quality=True)
            RUN.OLD['cache_paths'](after, quality=True)
            require(RUN.OLD['quality'](before, tasks) == RUN.OLD['quality'](after, tasks)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        servers.append((info['server_pid'], after))
    record, port = bound('validation', 4800, servers, previous)
    stage_command('validation', record, port)
    ids = [r['response_id'] for _, rows in servers for r in rows]
    require(read('small')['server']['argv'][5] == port and len(logs) == len({p for p, _ in servers}) == 3
            and len(ids) == len(set(ids)) == 26, 'three servers')
    result = five(before, after, BASE['PARENT'].read('performance')['rows'])
    require(result == read('validation-result'), 'five-tier HTTP decision')
    print('retrieval and five-tier response check', result['misses'])
    return result['misses'], record['finished']['monotonic']


RAW = {
    'cold-reserve': (
        '15bc0af50c83baf86d90c7064f563d6611b00876104fb9381e86d5577d28aa3e',
        'd015b351899d0c2ec74769489e1cafcf0d2f4f2e2d357d34f85523f4286ff042'),
    'pilot-reserve': (
        'fe113a8efa12f9aac3c57e1ccd4ef0c050a629c35f2f69a99e143c2a53c3562c',
        '871f8b7140000eb561f25c747db68059a1c454508784e2bc1390fef7ca1f6352'),
    'small': (
        '2c756e070d060cfdc8bd6d18be94e6f9edf2fb6704a13c588c44e6075cba01f2',
        '1af86fb59855727f812f2edca1a5fd91cb5d634265231a155f18d40c6f8a9643'),
    'long': (
        '0c07ecd5aebc99d3a6df956eef2415e9845f6142945e9e996f8a1904f5cdbc3d',
        'c23d7203b52fe6c125dd703c63c8dd9ae3df4cd4fc373cfcc81c22ba6aed2c6a'),
    'performance': (
        '7c98f387d33957be7950a5047ce5a76d1e962148abd8edb988133235ca1209fa',
        '29e0ffe7e880ccc6d0e4a9381bcf8ad236be0d5fa678c683923a7130739a17fa'),
}

def prior_context():
    # These are the accepted parent's ordinary measurements, never results
    # from the candidate that stopped at the five-tier gate.
    parent = RUN.read('natural')
    RUN.reference_report(parent)
    STAGING['plain']()
    reference = STAGING['RUN'].read('plain')
    targets = STAGING['plain_summary'](reference, parent)
    shares = []
    for tier in ('1024', '4096', '16384'):
        own, plain = parent['q4t'][tier], reference['plain'][tier]
        require(not any(targets[int(tier)].values()), 'prior ordinary gaps')
        extra = own['elapsed_s'] - plain['elapsed_s']
        shares.append(round(100 * (own['first_s'] - plain['first_s']) / extra, 1))
    require(shares == [20.6, 50.1, 80.6], 'prior first-token share of median gaps')
    print('prior q4t vs vLLM plain, first-token share of total gap (%)', shares)




def scope(folder, natural):
    expected = set()
    stages = ('preflight', COLD, SHORT, NUMERIC, 'validation') + (('natural',) if natural else ())
    for tag in stages:
        expected.update(tag + suffix for suffix in ('-window.json', '-queries.jsonl', '-lease.json'))
    for tag in (COLD, SHORT, 'small', 'long', 'performance') + (('natural',) if natural else ()):
        expected.update([tag + '.json', tag + '-modes.json'])
    expected.update([NUMERIC + '.json', 'preflight.json', 'cache-contracts.txt', 'contracts.txt',
                     'capture-test.cpp.in', 'short-write.txt'])
    expected.update(tag + '-result.json' for tag in (COLD, SHORT, 'validation', 'natural')
                    if tag != 'natural' or natural)
    actual = {p.name for p in folder.iterdir() if p.suffix in ('.json', '.jsonl', '.txt', '.in')
              and p.name != 'change-validation.json'}
    require(actual == expected, 'unplanned or missing records')


def distinct():
    tags = [COLD, SHORT, 'small', 'long', 'performance']
    seen = set()
    for tag in tags:
        data = read(tag)
        require((data['results_sha256'], data['server_log_sha256']) == RAW[tag],
                'recorded raw client or server identity')
        seen.update(row['response_id'] for row in data['rows'])
    require(len(seen) == 35, 'reused HTTP response')



def verify():
    scope(HERE, False)
    distinct()
    prior_context()
    misses, _ = validation(diagnostics(pilots()))
    require(misses == [[204800, 'first total'], [45056, '44K prefix save']],
            'preserve all original stop conditions')
    print('NO_GO, ordinary five-tier decision', misses, 'no natural-text runs')


if __name__ == '__main__':
    verify()
