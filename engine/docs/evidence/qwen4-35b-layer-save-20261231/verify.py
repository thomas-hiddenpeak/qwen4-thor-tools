"""Replay the ordinary 35B prefix-save pilot with the original HTTP controls."""

import json
from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
STORE = runpy.run_path(str(HERE.parent / 'qwen4-35b-projection-store-20261231/verify.py'))
CHECK = STORE['CHECK']
CHECK.HERE = HERE
TILES = CHECK.TILES
ROOT = TILES['ROOT']
judge = STORE['judge']
paired_ids = STORE['paired_ids']
read, require = CHECK.read, CHECK.require
CANDIDATE = ('b44e19f92d60574ca99e730f0267a32d1eb3743e',
             '7757afce312a3efd26dd5406df5f9ef720ca4d42',
             '24a2d0ccdbd67ecc5751973320be5227017f0b7b08bfd0d7637aba76d2938f98')
CHECK.PROGRAMS['layersave'] = CANDIDATE
SHORT = 'pilot-layersave'
LONG = 'cold-layersave'
SAVE_LIMIT = 1911.2056
RAW = {
    SHORT: (
        'e916e993cfc823b8d4c5d5388dcb205d1de47c27561dd608e743fbb5957f6035',
        '2970345c6fadc6bb533e21c8b04396b6bc0c0259ba1c58ba66686eeada576041'),
    LONG: (
        '08a3a80fe91a45abed8c9718f7ad226ad3707a662c88d97119d750ebedf85576',
        '41b7e89107de5387e6b7014fa968fca92f9c3d6a6614e8837b86be19b99ea6ee'),
}


def layer_write(row, line):
    """Count logical bytes before the final readback, excluding alignment."""
    saved, = (item for item in row['cache'] if item['event'] == 'save')
    n = saved['prefix']
    require(saved['error'] == 'none' and saved['source'] == 'shared'
            and saved['layout'] == 'target' and n == row['actual_input'] - 1
            and 0 < saved['ms'] < row['ttft'] * 1000, 'incomplete target save')
    # 24 recurrent, 8 attention and one PLE state. RoPE is always in the tail.
    early = (24 * (32 * 128 * 128 * 4 + 8192 * 3 * 2) + 8192 * 3 * 3 * 2 +
             8 * (n * (2048 + 256) + (n // 4) * 256))
    stamp = (f"[layer-save] request={row['response_id']} prefix={n} layers=32 "
             f"ranges=73 bytes={early} committed=1 tail_wait_ms=")
    require(line.startswith(stamp) and re.fullmatch(r'[0-9]+\.[0-9]{3}', line[len(stamp):])
            and 0 <= float(line[len(stamp):]) <= saved['ms'], 'layer save boundary')
    return saved['ms']


def layer_writes(rows, lines):
    writes = [row for row in rows if any(item['event'] == 'save' for item in row['cache'])]
    return [layer_write(row, line) for row, line in zip(writes, lines, strict=True)]


def additional_gate(misses, row, saved, previous_ttft):
    n = row['length']
    if n == 4096:
        if row['ttft'] >= previous_ttft:
            misses.append([n, 'previous candidate TTFT'])
    elif n == 45056:
        if saved > SAVE_LIMIT:
            misses.append([n, 'save duration'])
    else:
        raise ValueError('unexpected pilot length')


def outpack_ttft():
    filename = HERE.parent / 'qwen4-35b-projection-store-20261231/pilot-outpack.json'
    content = filename.read_bytes()
    require(sha256(content).hexdigest() == '997aa58a2154d04b4b4af578df8925b3ab8fee11249ee604fc814dd34099bc64', 'prior candidate short run')
    return json.loads(content)['rows'][3]['ttft']


def pilot(tag, template, previous, ids):
    data, info = read(tag), read(tag + '-modes')
    cold = tag == LONG
    rows = data['rows']
    CHECK.ordinary('layersave', data, info)
    require((data['results_sha256'], data['server_log_sha256']) == RAW[tag], 'raw run')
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
    row = rows[0 if cold else 3]
    saved, = layer_writes(rows, info['layer_save'])
    additional_gate(result['misses'], row, saved, outpack_ttft())
    require(result == read(tag + '-result'), 'pilot decision')
    print(tag, result['misses'] or 'pass')
    return result['misses'], lease['finished']['monotonic']


def pilots(extra=()):
    require(list(RAW) in ([SHORT], [SHORT, LONG]), 'pilot order')
    CHECK.scope(HERE, RAW, extra)
    template = CHECK.control()
    ids, previous, misses = set(), 0, []
    for tag in RAW:
        require(not misses, 'continued after stop')
        misses, previous = pilot(tag, template, previous, ids)
    return misses, previous, ids


NUMERIC = 'numeric-layersave'
NUMERIC_FILES = {
    'fence-first.txt', 'fence-first.cpp.in', 'fence.cpp.in', 'fence.txt',
    'contracts.txt', 'row-mix.cu.in',
} | {
    NUMERIC + end for end in ('.json', '-lease.json', '-window.json', '-queries.jsonl')
}
HASHES = {
    'binary': '820a1d5ea1ffcfa07155aa7de0c117670951ca051c045c6c1f975640deb4ea2b',
    'expanded': '73d1ae65857d5cb71ba83e1ff3729fb1dccdff907dbcc8e2180788ecde28c498',
    'contracts': '44f00abd7d07f44fd81357bfead745ca0cab335e8365b03d2fe1c6c167c0472b',
    'mix_source': 'bdbbf01ec3a1a8533519e73e1c459b72656dcb05f638d29b736412c011084d6a',
    'scan_source': '82ebd7c387ecec505d63acab03e0ba742d03580d9b07df56e08f6e8bf96ef058',
    'scan_program': '9ce2e23bddc225885ed0d068238b5d7d004eaf4fd23dd58e9e2ef4a84c2ebe6f',
    'capture_source': 'ac04bd9cc135c362be9ac86531c6976c85866d9496f60bd7b497cd191c1ec7ff',
    'driver': '8f6cd6b20a990ebfe59ca359ccc8ab328482e5da5a07a76bd5356c4fdeca26cc',
    'reference_script': '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
}


def stage_command(tag, record, port):
    home = f'{ROOT}/layersave/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-layersave', 'layer-validation': 'full-layersave',
              'layer-natural': 'natural-layersave'}[tag]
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
    for name, digest in [
        ('fence-first.cpp.in', '5cd0aab7aeded6bfc9d6eb2c182f0f273e1c431972581c9ff19c64707a34782e'),
        ('fence-first.txt', 'd7b3855a495a39ccf67f986fbca8c0368f404d41ea2ac0f2e3fd46482a4eb766'),
        ('fence.cpp.in', '21ff0b258bb03dde3b18e36e0231993d4053a19103def12c5d98f5edbd7e3e26'),
        ('fence.txt', '3e6e60b4ce15d37c23e782fa94fe959b1b8ab8172f31e63ede2dc772aade8e43'),
    ]:
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, 'host fence evidence')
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
    print('GDN, projection and capture probe sources match')

STAGING = CHECK.BASE['STAGING']
RUN = CHECK.RUN
PROGRAM = STAGING['HC']['rules']()
PROGRAM.HERE = HERE
PROGRAM.OLD['RUNNER'] = RUN.OLD['RUNNER']
PROGRAM.PROGRAM['layersave'] = CANDIDATE[2]
PROGRAM.WORKSPACE['layersave'] = CANDIDATE[1]
RAW_FULL = {
    'small': (
        'de957edeebfbba0221d9f08abe8f3c771233a4b473559f5dcaa47e0a4e9e81ba',
        '672f31cdd33ad229666d92ea2aa1043cf96e6f644318caee371bea32ea87e208'),
    'long': (
        '15e7f4edcfb7476122e67c4843c14bf7438039ecb447387e6d93738a2f283130',
        '82fd41c519580484dd148bc4d4ee74d51cb2f8ce30fadf590f822c16066675e9'),
    'performance': (
        'e32b31985869eddcf5bddb863636c25ff168780c889ad1512aebccf49d8751cd',
        'e7771838e6758560638632276884c16e2453f4182334a3937a0131b88fca8c47'),
}
FULL_FILES = {tag + suffix for tag in ('small', 'long', 'performance')
              for suffix in ('.json', '-modes.json')} | {
    'layer-validation' + end for end in ('-result.json', '-lease.json', '-queries.jsonl', '-window.json')
}


def validation(previous, ids):
    manifest = RUN.OLD['read']('quality')
    servers = []
    for tag, tasks in [('small', manifest[:9]), ('long', manifest[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = RUN.read(tag)
        CHECK.ordinary('layersave', data, info)
        require((data['results_sha256'], data['server_log_sha256']) == RAW_FULL[tag],
                'validation identity')
        require(CHECK.BASE['ARENA']['peak'](parent, data) <= 0 and all(
            parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity', 'runner',
                                           'evalscope')) and data['server_log_sha256'] !=
            parent['server_log_sha256'] and data['results_sha256'] != parent['results_sha256'],
            'validation conditions')
        before = RUN.http(tag, 'balance')
        after = PROGRAM.http(tag, 'layersave')
        paired_ids(before, after, ids, 15 if tasks is None else len(tasks))
        require([r['output_sha256'] for r in before] == [r['output_sha256'] for r in after],
                'validation outputs')
        if tasks is not None:
            require(RUN.OLD['quality'](before, tasks) == RUN.OLD['quality'](after, tasks)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        layer_writes(after, info['layer_save'])
        servers.append((info['server_pid'], after))
    lease, port = CHECK.exclusive('layer-validation', 4800, servers, previous)
    stage_command('layer-validation', lease, port)
    require(read('small')['server']['argv'][5] == port and len({p for p, _ in servers}) == 3,
            'three validation servers')
    result = STORE['five'](before, after, CHECK.BASE['PARENT'].read('performance')['rows'])
    require(result == read('layer-validation-result'), 'five-tier HTTP decision')
    # Descriptive partition of identical cold prompts in two launches.
    # Always apply the gates above to the complete HTTP observations.
    for tag, n, expected in [
        (SHORT, 4096, (0.819, 0.251, 0.568)),
        (LONG, 45056, (2265.173, 2337.748, -72.575)),
    ]:
        delta = STORE['save_delta'](read(tag)['rows'], after, n)
        require(delta == expected, 'pilot and full request partition')
        print(n, 'full minus pilot in ms (TTFT, save, remainder)', delta)
    print('11 retrievals and 15 performance streams verified', result['misses'])
    return result['misses'], lease['finished']['monotonic']


def verify():
    misses, previous, ids = pilots(NUMERIC_FILES | FULL_FILES)
    require(not misses and len(RAW) == 2, 'HTTP pilot decision')
    misses, _ = validation(diagnostics(previous), ids)
    require(misses == [[45056,"uncached first token"],[45056,"44K prefix save"]], 'final decision')
    print('NO_GO' if misses else 'five tiers passed', misses)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT',
                        help='also compare probe source hashes using the measured Git revisions')
    options = parser.parse_args()
    verify()
    if options.check_sources is not None:
        check_sources(options.check_sources)
