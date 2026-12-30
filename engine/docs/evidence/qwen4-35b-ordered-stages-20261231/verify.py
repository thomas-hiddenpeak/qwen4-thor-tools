"""Replay the ordinary 35B prefill and single-row decisions on Thor."""

from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(HERE.parent / 'qwen4-35b-prefix-reserve-20261231/verify.py'))
BASE = PRIOR['BASE']
TILES = PRIOR['TILES']
GDN = PRIOR['GDN']
RULES = TILES['RULES']
RUN = PRIOR['RUN']
require = RUN.require
PROGRAMS = {
    'stage16': (
        '8c84bcd03439feaa03a68cbe67f31dae9da909af',
        '6e84561470b2867433cc7816332b2ca7c196ffb6',
        '4220fbdcd4ef4abe75012ab95fb7ee94ba457fb4d9d97675cf7b408f7b30dbdf'),
    'rowhead': (
        'e58c65d90fbb3c8b0297cc38fd8870f689d9ab9c',
        'd7b37f14ee60e3f1b4fc1471ab00e749deffeba0',
        '1fae6728c8b74f0a21d78a61e431aa35b97b3815d31ca8ec09c41e0f24d080c2'),
}
RAW = {
    'pilot-stage16': (
        '7d846e9373f47e344debc8dcbddf1f614cd3c25c10efa9041a49c6b2d3df047b',
        'aea4596b6069b43e52c4169aaced1d5fe5d5e0990cc257fac71ffd8aef14f921'),
    'pilot-rowhead': (
        'c4e21cbe8371ad31ede9f3e257b67316997f695b00a8a547933c7e3b23294f0e',
        '74ee7188cef1e1a14b95962b7be72a0ae43190d435ccbcaa6861e22f95fae819'),
    'cold-rowhead': (
        '2378834cf88f1e9661277ff6f79cbc4a753b5f9301d78c99dfa344e20de71e0c',
        'e6ef2433f8c4b028df887b7077cafebc45a11f5ed5b0695c80ea0951f2c77383'),
}


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def assess(variant, before, after, tiers):
    from statistics import median
    require(variant in ('stage16', 'rowhead'), 'unknown candidate')
    result = RULES['decode_decision'](before, after, tiers)
    for n in tiers:
        change = result['changes'][n]
        if n in (1024, 4096) and .02 <= change['decode_gain'] < .05:
            result['misses'].append((n, 'short decode'))
        def first(rows):
            series = [r['ttft'] for r in rows if r['length'] == n]
            return median(series) if n == 1024 else series[0]
        a, b = first(before), first(after)
        change['first_reduction'] = 1 - b / a
        if variant == 'stage16' and b > .95 * a:
            result['misses'].append((n, 'uncached first token'))
    return json.loads(json.dumps(result, allow_nan=False))


def ordinary(variant, data, info):
    source, workspace, program = PROGRAMS[variant]
    require(data['workspace'] == workspace == info['workspace'] and info['source'] == source
            and data['binary'] == program and info['server_log_sha256'] == data['server_log_sha256']
            and info['storage'] == [PRIOR['STORAGE'] + '0'] and info['preallocated'] == []
            and info['lines'] == ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                                  '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
            and sorted(info['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and '--no-mtp' in data['server']['argv']
            and not data['server']['effective_q4t_environment']
            and not data['server']['removed_environment'], 'non-speculative program or vocabulary')
    accounted(data['rows'])
    for row in data['rows']:
        require(sum(ev['ms'] for ev in row['cache']) < 1000 * row['ttft'], 'cache beyond TTFT')


def exclusive(tag, seconds, servers, previous):
    rec = read(tag + '-lease')
    window = read(tag + '-window')
    raw = (HERE / (tag + '-queries.jsonl')).read_bytes()
    observations = [json.loads(line) for line in raw.splitlines()]
    require(window[0]['monotonic'] > previous and rec['retained_samples'] == len(observations)
            and rec['retained_samples_sha256'] == sha256(raw).hexdigest()
            and rec['status'] == 'COMPLETED' and rec['compute_backend'] == 'nvml'
            and rec['lock_path'] == 'gpu-exclusive.lock' and rec['external_lease'] is False
            and rec['performance_acceptance'] is False and rec['poll_interval_seconds'] == 1.
            and type(rec['child_returncode']) is int and rec['child_returncode'] == 0,
            'stage order or monitor integrity')
    GDN['monitor_session'](rec, observations)
    rows = [row for _, batch in servers for row in batch]
    BASE['JOINT']['check_window'](window, rec, seconds, rows)
    if servers:
        GDN['ordered_pids'](observations, window[0]['monotonic'], window[1]['monotonic'],
                            [pid for pid, _ in servers])
        GDN['check_coverage'](observations, servers)
    port = rec['command'][-1]
    require(port.isdecimal() and 0 < int(port) < 65536, 'stage port')
    return rec, port


def pilot(tag, template, previous, ids):
    kind, variant = tag.split('-')
    cold = kind == 'cold'
    require(kind in ('cold', 'pilot'), 'pilot stage')
    data, info = read(tag), read(tag + '-modes')
    rows = data['rows']
    ordinary(variant, data, info)
    require((data['results_sha256'], data['server_log_sha256']) == RAW[tag], 'raw run identity')
    rec, port = exclusive(tag, 320 if cold else 520, [(info['server_pid'], rows)], previous)
    args = list(template['server']['argv'])
    args[5] = port
    require(data['server'] == dict(template['server'], argv=args)
            and rec['command'] == [*TILES['pilot_command'](tag), port], 'pilot command')
    TILES['check_plan'](data, template, cold)
    TILES['check_streams'](rows)
    RUN.OLD['cleanup'](data)
    parent = TILES['read'](TILES['CONTROL']) if cold else template
    require(BASE['ARENA']['peak'](parent, data) <= 0
            and data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    if cold:
        PRIOR['V']['save_ms'](data)
    new = {row['response_id'] for row in rows}
    require(len(new) == (3 if cold else 6) and not ids.intersection(new), 'reused response')
    ids.update(new)
    outcome = assess(variant, parent['rows'], rows, [45056] if cold else [1024, 4096])
    require(outcome == read(tag + '-result'), 'pilot decision')
    print(tag, outcome['misses'] or 'pilot passed')
    return outcome['misses'], rec['finished']['monotonic']


def control():
    require(not TILES['pilot'](TILES['CONTROL']), '44K HTTP control')
    reference = PRIOR['V']['ROW']['control']()
    require(reference['results_sha256'] ==
            'ed0657a5a830121ef1c289e441a8cbb1f7d1d5be940747fb84032be99557f5ba',
            'short HTTP control')
    return reference


STAGES = (
    ('pilot-stage16', [[1024, 'uncached first token'], [4096, 'uncached first token']]),
    ('pilot-rowhead', []),
    ('cold-rowhead', []),
)

def scope(folder, tags, extra=()):
    files = {tag + end for tag in tags
             for end in ('.json', '-modes.json', '-result.json', '-window.json',
                         '-lease.json', '-queries.jsonl')}
    files.update(extra)
    observed = {p.name for p in folder.iterdir() if p.name not in (
        'verify.py', 'README.md', 'change-validation.json', 'SHA256SUMS', '__pycache__')}
    require(files == observed, 'unexpected or missing stage records')


def pilots():
    template = control()
    ids = set()
    end = 0
    for tag, expected in STAGES:
        misses, end = pilot(tag, template, end, ids)
        require(misses == expected, 'stop reason changed')
    return end, ids


NUMERIC = 'numeric-rowhead'
PROGRAM = PROGRAMS['rowhead'][2]
STAGING = BASE['STAGING']


def stage_command(tag, record, port):
    root = TILES['ROOT']
    home = f'{root}/rowhead/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'check-rowhead', 'validation': 'full-rowhead'}[tag]
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{root}/{driver}.py', PROGRAM, '--port', port],
            'stage driver or binary')


def numeric(obs, baseline, source):
    require(obs['capture_source'] == sha256(source.encode()).hexdigest()
            and obs['binary'] == 'ba4c9d074b67542f5da15d7cb6c799d1e0149b5768541c55fbe8fda8c41765c1'
            and obs['expanded'] == 'b83fb446d882b32fbeb6a3e425bdbd16ff3d4f6485cdc5f332b54bf5b4481e40'
            and obs['driver'] == '4cd7144291791df57b429ae80646b4133df49ac479f28c5eb843a77d36c199dc'
            and obs['contracts'] == '35e77dc587b23f94693f790be9b8cc8b74c310bf1b51e60cdab877491b757c1e'
            and obs['reference_script'] ==
            '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
            'numerical diagnostics identity')
    accuracy(obs, baseline)


def accuracy(obs, baseline):
    require(obs['capture'] == [
        'ordered_projection=pass cases=24',
        '{"cases":64,"outputs":1589504,"mismatches":0}',
        'stored_vocab=pass words_per_layout=508559360 layouts=2 head_rows=12 single_rows=8 negative=2',
        'expert_decode=pass layers=3 lanes=6144',
        'layers=40 slots=2 first=11751 second=13 decode_equal=1',
    ] and obs['storage'] == [PRIOR['STORAGE'] + '1', PRIOR['STORAGE'] + '0'],
            'both layouts and 40 layers')
    reference = obs['comparison']
    require(len(obs['captures']) == 45 and obs['captures'] == baseline['captures']
            and reference == baseline['comparison']
            and reference['first'] == reference['native_first'] == 11751
            and reference['second'] == reference['native_second'] == 13
            and all(0 <= reference[k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'capture or CPU tolerance')


def diagnostics(previous):
    record, port = exclusive(NUMERIC, 600, [], previous)
    stage_command(NUMERIC, record, port)
    observations = [json.loads(x) for x in (HERE / (NUMERIC + '-queries.jsonl')).read_bytes().splitlines()]
    lo, hi = read(NUMERIC + '-window')
    GDN['ordered_pids'](observations, lo['monotonic'], hi['monotonic'], None)
    obs = read(NUMERIC)
    require(obs['mix_source'] == sha256((HERE / 'row-mix.cu.in').read_bytes()).hexdigest() ==
            'a94d7f0f9065314fda4db9f1b3539484596ba86eef17f57e8aef41b4e86ee932',
            'single-row comparison')
    source = PRIOR['capture_source']()
    old = '  CheckVocab(model);'
    require(source.count(old) == 1, 'expanded capture')
    source = 'void CheckOrderedMix();\n' + source.replace(old, '  ::CheckOrderedMix();\n' + old)
    numeric(obs, RUN.read(BASE['NUMERIC']), source)
    require((HERE / 'contracts.txt').read_bytes() == (BASE['HERE'] / 'contracts.txt').read_bytes(),
            '61 required text cases')
    print('64 row comparisons, two vocabulary layouts, 45 captures and independent CPU comparison passed')
    return record['finished']['monotonic']


def expected_records():
    parts = ('small', 'long', 'performance')
    files = {'contracts.txt', 'row-mix.cu.in', NUMERIC + '.json', 'validation-result.json'}
    for stage in (NUMERIC, 'validation'):
        files.update(stage + end for end in ('-queries.jsonl', '-lease.json', '-window.json'))
    files.update(tag + end for tag in parts for end in ('.json', '-modes.json'))
    return files


RAW_FULL = {
    'small': (
        '8db616dd27ef3089d785d2c36c0e388d5dba66a268a4f70965fc5bc4e4fac427',
        '846599f4a453bbe2d8db27b738a80bd43f80e1585037d1c6dc817aafe363b578'),
    'long': (
        'f7eafd7e0cc8de0e0f544ec59551974148bf902f5aa05bc7f74cbee56254d9d6',
        'ff8a7a26d2c6c6efecd27e28f6f4aacc5b099b96a4740a924ad08774edd5b734'),
    'performance': (
        'ff11837d6bd0f94723ed303878df67296687bd8701d41cfd16bde955b9d457a0',
        'a3896885c23ced694a998f7273fc865d39661f5c4dc243208f6871264f95a7b3'),
}
CANDIDATE = STAGING['HC']['rules']()
CANDIDATE.HERE = HERE
CANDIDATE.OLD['RUNNER'] = RUN.OLD['RUNNER']
CANDIDATE.PROGRAM['rowhead'] = PROGRAM
CANDIDATE.WORKSPACE['rowhead'] = PROGRAMS['rowhead'][1]


def accounted(rows):
    events = [ev for row in rows for ev in row['cache'] if ev['event'] == 'save']
    previous = 0
    for event in events:
        size = TILES['RULES']['aligned_bytes'](event['prefix'])
        charged = event['disk_bytes']
        require(previous + size <= charged <= 8 << 30 and charged % 512 == 0,
                'actual prefix disk charge')
        previous = charged


def five(before, after, earlier):
    tiers = BASE['JOINT']['TIERS']
    result = assess('rowhead', before, after, tiers)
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


def validation(previous, ids):
    manifest = RUN.OLD['read']('quality')
    servers, logs = [], set()
    for tag, tasks in [('small', manifest[:9]), ('long', manifest[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = RUN.read(tag)
        ordinary('rowhead', data, info)
        require((data['results_sha256'], data['server_log_sha256']) == RAW_FULL[tag],
                'validation run identity')
        logs.add(data['server_log_sha256'])
        require(BASE['ARENA']['peak'](parent, data) <= 0
                and all(parent[key] == data[key] for key in
                        ('exit', 'build_cache', 'plan', 'capacity', 'runner', 'evalscope'))
                and data['server_log_sha256'] != parent['server_log_sha256']
                and data['results_sha256'] != parent['results_sha256'], 'validation conditions')
        before = RUN.http(tag, 'balance')
        after = CANDIDATE.http(tag, 'rowhead')
        require([r['output_sha256'] for r in before] == [r['output_sha256'] for r in after],
                'validation outputs')
        if tasks is not None:
            require(RUN.OLD['quality'](before, tasks) == RUN.OLD['quality'](after, tasks)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        servers.append((info['server_pid'], after))
    record, port = exclusive('validation', 4800, servers, previous)
    stage_command('validation', record, port)
    current_ids = [r['response_id'] for _, rows in servers for r in rows]
    require(read('small')['server']['argv'][5] == port
            and len(logs) == len({p for p, _ in servers}) == 3
            and len(current_ids) == len(set(current_ids)) == 26
            and not ids.intersection(current_ids), 'three servers')
    ids.update(current_ids)
    result = five(before, after, BASE['PARENT'].read('performance')['rows'])
    require(result == read('validation-result'), 'five-tier HTTP decision')
    print('retrieval and five-tier response check', result['misses'])
    return result['misses'], record['finished']['monotonic']


def verify():
    scope(HERE, list(RAW), expected_records())
    end, ids = pilots()
    previous = diagnostics(end)
    misses, _ = validation(previous, ids)
    require(misses == [[204800, 'first total'], [45056, '44K prefix save']], 'stop reason changed')
    print('NO_GO', misses)


if __name__ == '__main__':
    verify()
