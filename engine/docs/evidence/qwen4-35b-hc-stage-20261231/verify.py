"""Replay two strict-path timing samples and the ordinary HC staging pilot."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import mean
import subprocess

HERE = Path(__file__).resolve().parent
STORAGE = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-store-20261231/verify.py'))
CHECK, TILES, B, Q = (STORAGE[k] for k in ('CHECK', 'TILES', 'B', 'Q'))
require = CHECK.require
BASE = 'd9b60282fa57826d2cff79be6b8ae063ff63bcd8'
CANDIDATE = ('eab7ef2cde0f64d57aeca36efc4ffe6327c3e3a2',
             'b84fa01284095ef5be7484ef9e3d17e324610c37',
             'c346fe07c74c15c8da1c809f5e1a81e8a4dc26be632a06544c83e8bd7c982327')
SOURCE = 'src/model/ordered_projection.cu'
PROFILE = 'profile-strict-current'
EXPECTED = [['decode'], ['uncached first token', 'decode', 'median total']]
PINS = {
    'pilot-hcstage-lease.json': '76d5c10caf91faf0eeaac1f76eedf5023864bccdc1263120268dfd08f60bcd45',
    'pilot-hcstage-modes.json': '6efb43d540f22049d441e42abccd4d746d7ba0864e19ad91673138dc665c560d',
    'pilot-hcstage-queries.jsonl': 'f1409164e6e6bbac0eb8bf8ef2888ce40c500c0a5edb63e4d5dc3296efffe343',
    'pilot-hcstage-result.json': '609d37ba007493b06f2bbe9f1bcf968246eae67fc214a4de82206d734c260df6',
    'pilot-hcstage-window.json': 'd53b045a1ea1599c536a5f541a40c9da0dd88367c56ad069fe6af7b1a09a762b',
    'pilot-hcstage.json': '0bfba4247e083ef1b571cc99fb74ed15a7cdbc93a5b9c3e11885b73680d71e1f',
    'profile-strict-current-queries.jsonl': 'bbe3405bcc03870d92f8da9812003eee88216e971293e95f97553ea7983390ee',
    'profile-strict-current-timing.txt': '74d201673604f6e50c8ae8839a9381995edb796315852192a6ec580d2c9ddaaf',
    'profile-strict-current-window.json': 'e5972555c852f8806d8afa9199754cbc8f2c5af9f32e33ad960b8d05d096ca14',
    'profile-strict-current.json': '18261bf27db13561e2cc0e048bf96c9db2cfe4b651f3b0a0a982d229d6a93956',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    ref = CANDIDATE[0]
    require(git('rev-parse', ref + '^').decode().strip() == BASE, 'parent')
    changed = git('diff', '--name-only', BASE, ref).decode().splitlines()
    require(changed == ['docs/STATUS.md', 'docs/log/2026-12-31.md', SOURCE], 'source set')
    require(sha256(git('show', ref + ':' + SOURCE)).hexdigest() ==
            '555b4dccfb305a239e1afef68b72af8198aa31f50593854fbdbe357daceedcb9', SOURCE)
    print('ordered HC research source matches')


def ring(distance=3, wait=3, blocks=65):
    """Simulate per-warp copy groups including the last three empty commits."""
    slots = [None] * 4
    groups = []
    read_packs = []

    def commit(index):
        groups.append(index)
        if index < 32:
            require(slots[index % 4] is None, 'overwrite before read')
            slots[index % 4] = index

    for i in range(distance):
        commit(i)
    for i in range(32):
        commit(i + distance)
        require(len(groups) > wait and groups[-wait - 1] == i and
                slots[i % 4] == i, 'copy not ready')
        read_packs.extend(range(32 * i, 32 * i + 32))
        slots[i % 4] = None
    require(read_packs == list(range(1024)) and slots == [None] * 4 and
            groups == list(range(35)), 'drain')
    outputs = [('inject' if b == 64 else 'down', (0 if b == 64 else b * 4) + lane)
               for b in range(blocks) for lane in range(4)]
    require(outputs == [('down', i) for i in range(256)] +
            [('inject', i) for i in range(4)], 'output ownership')
    return len(read_packs), len(outputs)


def resources(programs):
    for stage, identity, shared in [('burst', Q['PROGRAMS']['burst'][2], 6304),
                                    ('hcstage', CANDIDATE[2], 11584)]:
        path = programs / (stage + '-program') / 'q4t'
        require(sha256(path.read_bytes()).hexdigest() == identity, stage)
        listing = subprocess.check_output(['cuobjdump', '--dump-resource-usage', path], text=True)
        pattern = r' Function \w+ProjectHcRowILi256ELb1\w+:\n  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)'
        require(re.findall(pattern, listing) == [('34', '0', str(shared), '0')], 'kernel footprint')
    print('paired HC kernel shared bytes 6304 -> 11584')


def timings(lines, rows):
    """A final one-token prefill chunk belongs to prefill, even at T=1."""
    for group in ('layer-timing', 'sub-timing', 'hc-mix-subtiming',
                  'qsa-subtiming', 'moe-subtiming'):
        vals = [dict((k, float(v)) for k, v in re.findall(r'(\w+)=([0-9.]+)', line))
                for line in lines if line.startswith('[' + group + '] ')]
        require(vals and all(set(x) == set(vals[0]) and
                all(math.isfinite(v) and v >= 0 for v in x.values()) for x in vals),
                'invalid timing row')
        for record in rows:
            chunks = [n for n in record['chunks'] if group != 'moe-subtiming'
                      and (group != 'qsa-subtiming' or n != 1)]
            parts, vals = vals[:len(chunks)], vals[len(chunks):]
            require([x['T'] for x in parts] == chunks and
                    parts == record['prefill_ms'].get(group, []), 'prefill chunks')
            if group == 'qsa-subtiming':
                require(all(x['valid'] == 1 and x['layers'] == 10 for x in parts), 'QSA')
                continue
            steps, vals = vals[:255], vals[255:]
            require(len(steps) == 255 and all(x['T'] == 1 for x in steps), 'decode count')
            averages = {k: round(mean(x[k] for x in steps), 5) for k in steps[0]}
            require(averages == record['decode_mean_ms'][group], 'step mean')
        require(not vals, 'extra timing samples')


def projections(row):
    groups = [('layer-timing', 'total', 'layer'), ('sub-timing', 'lin_inproj', 'gdn_input'),
              ('sub-timing', 'lin_outproj', 'gdn_output'), ('sub-timing', 'full_qkv', 'full_qkv'),
              ('sub-timing', 'full_oproj', 'full_output'), ('hc-mix-subtiming', 'down_gemm', 'hc_down'),
              ('hc-mix-subtiming', 'up_gemm', 'hc_up')]
    values = []
    for label, key, target in groups:
        val = round(sum(x[key] for x in row['prefill_ms'][label]), 3)
        require(val == row['component_ms'][target] and val > 0, 'projection accounting')
        values.append(val)
    require(sum(values[1:]) <= values[0], 'projection overlap')
    return round(100 * sum(values[1:]) / values[0], 2)

def strict_profile():
    profile = read(PROFILE)
    server = profile['server']
    raw = (Q['CONTROL'] / 'natural.json').read_bytes()
    ref = (HERE.parent / 'qwen4-35b-staging-20261230/plain.json').read_bytes()
    require(sha256(raw).hexdigest() == '5d3f048b60405a8341efade4bc1b4f079461a1cf00db2b537c3baadb6410e4de'
            and sha256(ref).hexdigest() == 'ae5ffe624040d6d5aa60242552742f5661828d22e9ba219827a1234b90a86620',
            'strict and vLLM inputs')
    ctrl, plain = json.loads(raw), json.loads(ref)
    require((profile['source'], profile['workspace'], server['binary']) == Q['PROGRAMS']['burst']
            and all(server[k] == ctrl['server'][k] for k in ('binary', 'options', 'tool'))
            and '--no-mtp' in server['options'] and server['exit'] == 0
            and server['reservation'][-1]['freed'] == 1289 and not server['quota']['poisoned']
            and all(server['quota'][k] == 0 for k in ('charged_bytes', 'live_bytes', 'pending_bytes',
                                                       'unknown_bytes', 'contract_failures'))
            and [(e['event'], e['prefix'], e['error']) for e in server['cache']] ==
            [('restore', '0', 'none'), ('save', '16383', 'none')], 'profile configuration')
    rec, window = profile['lease'], read(PROFILE + '-window')
    sample_bytes = (HERE / (PROFILE + '-queries.jsonl')).read_bytes()
    samples = [json.loads(line) for line in sample_bytes.splitlines()]
    require(rec['status'] == 'COMPLETED' and rec['compute_backend'] == 'nvml'
            and rec['retained_samples_sha256'] == sha256(sample_bytes).hexdigest()
            and rec['retained_samples'] == len(samples) and rec['poll_interval_seconds'] == 1.
            and rec['external_lease'] is False and rec['performance_acceptance'] is False
            and rec['child_returncode'] == 0 and rec['lock_path'] == 'gpu-exclusive.lock',
            'strict profile lease')
    CHECK.GDN['monitor_session'](rec, samples)
    CHECK.GDN['ordered_pids'](samples, window[0]['monotonic'], window[1]['monotonic'], [91983])
    B['JOINT']['check_window'](window, rec, 420, [])
    port = rec['command'][-1]
    require(port.isdecimal() and 0 < int(port) < 65536, 'profile port')
    root = TILES['ROOT']
    home = f'{root}/burst/.q4t-work/{PROFILE}/isolated-home'
    command = ['env', 'HOME=' + home, 'XDG_CACHE_HOME=' + home + '/.cache',
               'XDG_STATE_HOME=' + home + '/.local/state', 'Q4T_EXEC_DIAGNOSTIC=1',
               'Q4T_LAYER_TIMING=1', 'Q4T_LAYER_SUBTIMING=1', 'Q4T_QSA_SUBTIMING=1',
               '$ENGINE/tools/evalscope/.venv/bin/python', '-IB', f'{root}/{PROFILE}.py', '--port', port]
    require(profile['lease']['command'] == command, 'profile flags')
    rows = profile['rows']
    lines = (HERE / (PROFILE + '-timing.txt')).read_text().splitlines()
    timings(lines, rows)
    for chunks, row, req in zip(([1024], [4096] * 3 + [4095, 1]), rows,
                                server['requests'], strict=True):
        def sample(d):
            match, = [r for r in d['rows'] if r['length'] == sum(chunks) and r['index'] == 2]
            return match

        a, b = sample(ctrl), sample(plain)
        stream = row['q4t']
        require(row['chunks'] == chunks and all(a[k] == b[k] == row[k] for k in
                ('length', 'kind', 'index', 'source_sha256', 'input_sha256'))
                and stream['input_sha256'] == row['input_sha256']
                and stream['output_sha256'] == a['q4t']['output_sha256']
                and stream['prompt_tokens'] == row['length'] and stream['finish'] == 'length'
                and stream['completion_tokens'] == stream['chunks'] == 256
                and req['id'] == stream['request_id'] and req['outcome'] == 'success'
                and req['released'] == '1', 'strict input, stream or release')
        print(row['length'], 'diagnostic prefill projection share (%)', projections(row))
    return window[-1]['monotonic']


def verify():
    stage, tag = 'hcstage', 'pilot-hcstage'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], hcstage=CANDIDATE)
    CHECK.scope(HERE, [tag], [x for x in PINS if x.startswith(PROFILE)])
    for name, digest in PINS.items():
        folder = control if name.startswith('pilot-burst') else HERE
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    parent = json.loads((control / 'pilot-burst.json').read_bytes())
    meta = json.loads((control / 'pilot-burst-modes.json').read_bytes())
    data, modes = read(tag), read(tag + '-modes')
    require('gdn_storage' not in meta, 'control storage')
    require('gdn_storage' not in modes, 'candidate storage')
    after = strict_profile()
    seen = set()
    for key, report, log in [('burst', parent, meta), (stage, data, modes)]:
        CHECK.ordinary(key, report, log)
        require(not log['layer_save'], 'unexpected layer writes')
        Q['cache_window'](report['rows'])
        TILES['check_streams'](report['rows'])
        CHECK.RUN.OLD['cleanup'](report)
        Q['PRIOR']['STORE']['record_ids'](report['rows'], seen, 6)
    TILES['check_plan'](data, parent, False)
    require(B['ARENA']['peak'](parent, data) <= 0 and
            data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rows = data['rows']
    rec, port = CHECK.exclusive(tag, 520, [(modes['server_pid'], rows)], after)
    expected = TILES['pilot_command'](tag)
    expected[-2] = TILES['ROOT'] + '/burst/.q4t-work/pilot-burst/http/results.json'
    argv = parent['server']['argv'].copy()
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(parent['server'], argv=argv), 'ordinary command')
    result = STORAGE['decide'](parent['rows'], rows, [1024, 4096])
    misses = [v['misses'] for v in result.values()]
    require(result == read(tag + '-result') and misses == EXPECTED, 'HTTP decision')
    print('ordinary HC pilot misses', misses, 'packs and outputs', ring())


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        resources(args.programs)
