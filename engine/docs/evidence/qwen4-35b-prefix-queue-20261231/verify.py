"""Check ordinary 35B row-grouped correction coverage and both HTTP outcomes."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(HERE.parent / 'qwen4-35b-prefix-peak-20261231/verify.py'))
CONTROL, ROUND, RUN, BASE, TILES = (PRIOR[k] for k in ('CONTROL', 'ROUND', 'RUN', 'BASE', 'TILES'))
require = RUN.require
PARENT = '208f9cf84149ec12c07f6eca25a38b713c3d7d7d'
BEFORE = 'pilot-peakqueue'
AFTER = 'pilot-peakfixed'
PROBE = 'probe-peakfixed'
SOURCE = 'src/model/projection_peak.cuh'
FLAG = PRIOR['FLAG']
MARKER = PRIOR['MARKER'] + ' group=4'
FAIL = 'RuntimeError: performance output/prompt differs from reference'
VERSIONS = {
    BEFORE: ('40274f9752c133a5b1f9e347c86b42d56b0fa5d4',
             '162dd821de92d76c7fc7c60c148a97c6a40cae2e',
             'b6ec55f5e4849ae8f31411f3f4fbdce889acd767a4289370bbb5d33e7c451ac6',
             'cde5f576f83fb54163e579c245b0490aa0c42e0cc2587e30224d069c7939210e'),
    AFTER: ('c7dafbc191af88731f196c9b1301e4d994356e31',
            '940251de98a066691f8d2d235110b7f236d8d2e2',
            '7b242b9ba6c3af5f7bc40b38a0642be253511ff25678c229b56591bfb7c194a9',
            'b2832e8ecd87a72ded7f607f53a7fe0b1a4f35cb613d03756ad434a200642954'),
}
PROBE_BINARY = 'adae52e71c5acd88ab64f49221d701f41764b7f75c28b3776fa01693f5e0f0a5'
PINS = {
    'host.cpp.in': 'd3354a0de5ad01dba89767614d2d4453a21ce9a69ac5dd1b9193eeb1cd1b9464',
    'host.json': '6d1ddf3c6c53aaa7ee861e3118e93f99a3d7f5cdcb35a1bc570525f3e6117596',
    'pilot-peakfixed-lease.json': 'babffc4d0d2b77654d7708c75c66a03f9353d65efd75baa6ce56c6e07b7db93a',
    'pilot-peakfixed-modes.json': 'c45cdecbef7405d3c80b93a37121d14970b5dcea3683076c95ce3f5b802632f6',
    'pilot-peakfixed-queries.jsonl': '68761e11cd7e4fabfaba4638e57a6fb57beb829b5f8a6180a1eaa85a69fb7673',
    'pilot-peakfixed-window.json': '80461c7bdeaf2a4d7d789069b7f365f95cf65db4a9aa7e1d2c8f4850d708dc7f',
    'pilot-peakfixed.json': '7a3ee1e6a033c57d3801bf4658b77e6d3970f21bfe8ea8fd5610d9c6dc1fc3f1',
    'pilot-peakqueue-lease.json': '48fc6926577e722fe38017ff6008395cf4129c3061c832382260b57178d59bfe',
    'pilot-peakqueue-modes.json': '0ee243c88e888454c119301ed5ed255a4cb2e2e974ce0a9e8894b8da50415a70',
    'pilot-peakqueue-queries.jsonl': '8a798c960e0dd85fc4ff4c724468a2283e9634d7fa5325267e9afae11f01b50a',
    'pilot-peakqueue-window.json': '3c5fbfbb21dc9f9762b545e6911281accd7333a7e70cf4ea799b390d9f794717',
    'pilot-peakqueue.json': 'b4db84d36ea34926ecb26508bdf88ea4ed43ede05bf9ee3ec052fcf92df38476',
    'probe-peakfixed-lease.json': 'be5cc5620d8e48917d235e333584837867154db5dff16ac1b676214659bce2f7',
    'probe-peakfixed-queries.jsonl': '5568982a1325cb4c44d12b785bb4deb0e4e22ee21c62a9663d04e2eb6ce3ca34',
    'probe-peakfixed-window.json': 'de1f5999a862baf50bbdafe4647a6d143371c14ad92db2d0fbd5059fcd413dbe',
    'probe-peakfixed.json': '6bf3be7680efb2fcacd84bc781a8e01a71f3a8347e76931404181010ac70e628',
    'probe.cu.in': 'b9ed33d29d9cfaf2443f27cf5104be16485bde8a48a4f3ec1f0797b8e6dc7e0f',
}


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args])

    prior = PARENT
    for tag, key in ((BEFORE, 'old'), (AFTER, 'fix')):
        commit, _, _, digest = VERSIONS[tag]
        require(git('rev-parse', commit + '^').decode().strip() == prior, 'research parent')
        changes = set(git('diff', '--name-only', prior, commit).decode().splitlines())
        expected = {SOURCE} if tag == AFTER else set(PRIOR['FILES'])
        require(changes == expected | {'docs/STATUS.md', 'docs/log/2026-12-31.md'}, 'scope')
        for path, pin in PRIOR['FILES'].items():
            data = git('show', commit + ':' + path)
            require(sha256(data).hexdigest() == (digest if path == SOURCE else pin), path)
        code = git('show', commit + ':' + SOURCE)
        start = code.index(b'__device__ __forceinline__ void AppendRow')
        helper = code[start:code.index(b'\n}\n', start) + 3]
        require(sha256(helper).hexdigest() == read('host')[key]['source'], 'extracted function')
        prior = commit


def check_programs(root):
    for tag, (_, _, program, _) in VERSIONS.items():
        path = root / (tag.removeprefix('pilot-') + '-program') / 'q4t'
        require(sha256(path.read_bytes()).hexdigest() == program, tag)
    require(sha256((root / 'peakfixed-program/probe').read_bytes()).hexdigest()
            == PROBE_BINARY, 'operator probe')


def expected(tag, port):
    old = PRIOR['PILOT']
    folder = tag.split('-')[1]
    args = [s.replace(old, tag).replace('/peakguard/', f'/{folder}/')
            for s in PRIOR['expected'](old, port)]
    if tag == PROBE:
        path = ROUND['ROOT'] + '/peakfixed-program/probe'
        return [*args[:5], path, '--port', port]
    return args


def lease(tag, previous, pid, rows):
    record = read(tag + '-lease')
    start, stop = read(tag + '-window')
    raw = (HERE / f'{tag}-queries.jsonl').read_bytes()
    samples = [json.loads(line) for line in raw.splitlines()]
    lo, hi = start['monotonic'], stop['monotonic']
    finished = record['finished']
    port = record['command'][-1]
    code = int(tag == BEFORE)
    seconds = 150 if tag == PROBE else 520
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == finished['pid'] > 0
            and previous < lo < hi <= finished['monotonic'] <= lo + seconds
            and type(record['child_returncode']) is int and record['child_returncode'] == code
            and stop['status'] == record['status'] == ('COMMAND_FAILED' if code else 'COMPLETED')
            and record['retained_samples_sha256'] == sha256(raw).hexdigest()
            and record['poll_interval_seconds'] == 1
            and port.isdecimal() and 0 < int(port) < 65536
            and record['command'] == expected(tag, port), 'stage, order or outcome')
    ROUND['monitor'](record, samples, lo, hi, len(samples))
    gdn = TILES['GDN']
    if code == 0:
        gdn['monitor_session'](record, samples)
    if tag != PROBE:
        gdn['ordered_pids'](samples, lo, hi, [pid])
        gdn['check_coverage'](samples, [(pid, rows)])
        require(lo <= rows[0]['timing']['start_monotonic_seconds']
                and rows[-1]['timing']['end_monotonic_seconds'] <= hi, 'request outside lease')
    else:
        child = read(PROBE)['child']
        require(child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] < hi and type(pid) is int and pid > 0
                and all(s['pids'] in ([], [pid]) for s in samples), 'probe process')
    return finished['monotonic'], port


def check_outputs(tag, rows, parent):
    require(len(rows) == (3 if tag == BEFORE else 6), 'number of requests')
    for a, b in zip(rows, parent[:len(rows)], strict=True):
        require(a['length'] == b['length'] and a['prompt_sha256'] == b['prompt_sha256']
                and (a['output_sha256'] == b['output_sha256']) == (tag == AFTER),
                'HTTP output history')


def http(tag, run, base, previous):
    meta = read(tag + '-modes')
    src, workspace, program, _ = VERSIONS[tag]
    rows = run['rows']
    end, port = lease(tag, previous, meta['pid'], rows)
    args = list(base['server']['argv'])
    args[5] = port
    require(meta['source'] == src and meta['workspace'] == run['workspace'] == workspace
            and run['binary'] == program and run['server_log_sha256'] == meta['server_log_sha256']
            and meta['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and meta['study'] == [MARKER] and '--no-mtp' in args
            and sorted(meta['projections']) == sorted(BASE['ARENA']['PROJECTIONS'])
            and run['server'] == dict(base['server'], argv=args, effective_q4t_environment={FLAG: '1'}),
            'ordinary mode or source')
    status = base['exit']
    if tag == BEFORE:
        status = dict(status, completed=1, http_output_checks_passed=False, failure=FAIL)
    TILES['check_plan'](run, dict(base, exit=status), False)
    RUN.OLD['cleanup'](run)
    RUN.OLD['performance'](rows, [1024] if tag == BEFORE else [1024, 4096], 3)
    RUN.OLD['cache_paths'](rows, quality=False)
    BASE['STAGING']['HC']['single_stream'](rows)
    TILES['check_streams'](rows)
    peak = -100721664 if tag == BEFORE else 0
    require(BASE['ARENA']['peak'](base, run) == peak
            and run['reservation'][-1]['plan_sha256'] == base['reservation'][-1]['plan_sha256'],
            'CUDA accounting')
    check_outputs(tag, rows, base['rows'])
    return end


def unpack_row(row, mask):
    """Recreate the four-column entries for one 64-column row."""
    require(type(row) is int and 0 <= row < 64 and type(mask) is int and
            0 <= mask < 1 << 64, 'invalid row mask')
    columns = [c for c in range(64) if mask & (1 << c)]
    result = []
    for start in range(0, len(columns), 4):
        group = columns[start:start + 4]
        entry = (row << 24) | ((len(group) - 1) << 30)
        for i, c in enumerate(group):
            entry |= c << (6 * i)
        decoded = [(entry >> (6 * i)) & 63 for i in range((entry >> 30) + 1)]
        require(entry < 1 << 32 and (entry >> 24) & 63 == row and decoded == group,
                'queue entry')
        result.extend(decoded)
    return result


def mask_coverage():
    owners = set()
    for tid in range(256):
        lane = tid % 32
        for j in range(4):
            for i in range(4):
                r = (tid // 64) * 16 + lane // 4 + (i // 2) * 8
                c = (tid // 32 % 2) * 32 + j * 8 + 2 * (lane % 4) + i % 2
                owners.add((r, c))
    require(owners == {(r, c) for r in range(64) for c in range(64)}, 'mask ownership')
    for r in range(64):
        for count in range(65):
            # Sweep all tail lengths, wrapping across the two 32-bit halves.
            cols = {(r + i) % 64 for i in range(count)}
            low = sum(1 << c for c in cols if c < 32)
            high = sum(1 << (c - 32) for c in cols if c >= 32)
            require(unpack_row(r, low | (high << 32)) == sorted(cols), 'missing column')


def schedule(case):
    m, n, tiles = case['m'], case['n'], case['tiles']
    require(m > 0 and n > 0 and n % 64 == 0 and
            len(tiles) == ((m + 63) // 64) * (n // 64), 'tile count')
    selected = groups = old = new = 0
    for i, (count, entries) in enumerate(tiles):
        rows = min(64, m - 64 * (i // (n // 64)))
        require(type(count) is int and type(entries) is int and 0 <= count <= 64 * rows
                and (count + 3) // 4 <= entries <= min(count, 16 * rows, (count + 3 * rows) // 4),
                'impossible entry count')
        selected += count
        groups += entries
        old += (count + 511) // 512
        new += (entries + 255) // 256
    require(selected == case['redo'], 'missing corrections')
    return groups, old, new


def operators(data):
    simpler = [{k: v for k, v in c.items() if k != 'tiles'} for c in data['cases']]
    PRIOR['check_cases'](simpler)
    PRIOR['check_ties'](16)
    mask_coverage()
    for case in data['cases']:
        print(case['label'], 'groups, old and new logical passes', schedule(case))


def verify():
    evidence = set(PINS)
    meta = {'README.md', 'SHA256SUMS', 'change-validation.json', 'verify.py', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == evidence, 'unexpected scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    parent = json.loads((CONTROL / 'pilot-burst.json').read_bytes())
    control = json.loads((CONTROL / 'pilot-burst-modes.json').read_bytes())
    for name in ('pilot-burst.json', 'pilot-burst-modes.json'):
        require(sha256((CONTROL / name).read_bytes()).hexdigest() == PRIOR['PINS'][name], name)
    require(control['lines'] == read(AFTER + '-modes')['lines'] and
            control['workspace'] == parent['workspace'] and
            not parent['server']['effective_q4t_environment'], 'strict baseline')
    failed, fixed = read(BEFORE), read(AFTER)
    first = http(BEFORE, failed, parent, 0)
    last = http(AFTER, fixed, parent, first)
    require(len({r['response_id'] for data in (parent, failed, fixed)
                 for r in data['rows']}) == 15, 'duplicate requests')
    probe = read(PROBE)
    require(probe['program'] == PROBE_BINARY and probe['workspace'] == VERSIONS[AFTER][1]
            and probe['study'] == [MARKER], 'operator provenance')
    lease(PROBE, last, probe['child']['child_pid'], [])
    operators(probe)
    host = read('host')
    require(host['old']['log'] == ['first_row=0 mask=000000000000001f seen=0000000000000011',
                                   'cases=4198464 failed=4037056']
            and host['fix']['log'] == ['cases=4198464 failed=0'], 'host control')
    missed = ROUND['decisions'](parent['rows'], fixed['rows'])
    for tier in (1024, 4096):
        a, b = (ROUND['metrics'](rows, tier) for rows in (parent['rows'], fixed['rows']))
        if b['decode'] < a['decode']:
            missed.append((tier, 'decode'))
    require(missed == [(1024, 'TTFT'), (1024, 'first'), (4096, 'TTFT'),
                       (4096, 'first'), (4096, 'total'), (4096, 'decode')], 'pilot decision')
    print('NO_GO', missed, 'first identity failed 1K output, corrected probe passed')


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
        check_programs(args.programs)
