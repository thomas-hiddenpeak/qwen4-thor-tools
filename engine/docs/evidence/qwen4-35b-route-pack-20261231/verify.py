"""Reconstruct the ordinary 35B routing and activation packing trial."""

from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
Q = runpy.run_path(str(HERE.parent / 'qwen4-35b-quadstage-20261231/verify.py'))
CHECK, TILES, B = Q['CHECK'], Q['TILES'], Q['B']
require = CHECK.require
BASE = '8d0c9151637d91ed939622cf23ca9123cc203b0a'
CANDIDATE = ('7445329774d1485084c82d2becf260147571978b',
             'deef77e79be046dc167f80f4b773aeba1d7d6989',
             'dbf64dd7d3c6fa1cae98bdf53a3fea03c94e91ac0623b1a5c0e70ba08f9b05a1')
FILES = {
    'src/model/moe.cu': (
        '360c80acd0f8ea1138f9cdcad38acdf7c35f9401d517db6a88ea23113efb6381',
        '2f1c57ec8bd219aede6f8b8aa8f9e6a5a63454daa4750b3a42af79b6a903e716'),
    'src/quant/moe_decode.cu': (
        'f5d1c917b06cfc0641976afaedd20c54d0868cd389dc413057c848dc24208a7e',
        '851169857b993f4ca8c53e75dcb49edbad79409c41762bfecf755dc30d80f960'),
}
PINS = {
    'pilot-routepack-lease.json': '99f3cba59615a94b2f574c98c35790d7b8d1803dae08200f30e3ad914b738257',
    'pilot-routepack-modes.json': 'af1180cc6eb35ce4632d05609a0a8b3ba00fde23a28614c95fdb834e7037ebba',
    'pilot-routepack-queries.jsonl': '9549b5e7b18bc3f18fc6b0509f8edf4b025108a6675a075c643f68278c0e7043',
    'pilot-routepack-window.json': '8c421a823cfc2b40d7608f7924d1eec6bc1499db0fd989e3566df5824242a77f',
    'pilot-routepack.json': 'c6750faa3a57f00fdc6c3db2cf7084df73a94f06faf78a22eb8502cc4672a78e',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['decode', 'first total'], ['decode']]



def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])
    domain = ['src', 'include', 'tools/verify', 'CMakeLists.txt', 'cmake']
    paths = git('diff', '--name-only', BASE, CANDIDATE[0], '--', *domain)
    require(paths.decode().splitlines() == sorted(FILES), 'unexpected runtime changes')
    for name, hashes in FILES.items():
        for ref, expected in zip((BASE, CANDIDATE[0]), hashes, strict=True):
            require(sha256(git('show', ref + ':' + name)).hexdigest() == expected, name)
    print('routing and packing sources match')


def verdict(n, control, actual):
    """First token uses a no-cache median only for the uncached 1K tier."""
    require(len(control) == len(actual) == 3, 'incomplete tier')
    for series in (control, actual):
        for x in series:
            require(x['length'] == n and all(
                type(x[key]) in (int, float) and math.isfinite(x[key]) and x[key] > 0
                for key in ('latency', 'ttft', 'decode_tps')), 'invalid timing')
    def first(seq):
        return median(x['ttft'] for x in seq) if n == 1024 else seq[0]['ttft']
    def center(seq, key):
        return median(x[key] for x in seq)
    require(n in (1024, 4096), 'unexpected pilot tier')
    misses = []
    if first(actual) > first(control):
        misses.append('uncached first token')
    if center(actual, 'decode_tps') < 1.02 * center(control, 'decode_tps'):
        misses.append('decode')
    if actual[0]['latency'] >= control[0]['latency']:
        misses.append('first total')
    if center(actual, 'latency') >= center(control, 'latency'):
        misses.append('median total')
    def delta(key):
        return [1000 * (b[key] - a[key]) for a, b in zip(control, actual, strict=True)]
    return dict(first_reduction=1 - first(actual) / first(control),
                decode_gain=center(actual, 'decode_tps') / center(control, 'decode_tps') - 1,
                median_reduction=1 - center(actual, 'latency') / center(control, 'latency'),
                first_ms=delta('ttft'), total_ms=delta('latency'), misses=misses)


def decide(before, after, tiers):
    gains = B['JOINT']['QUAD']['pairs'](before, after, tiers)
    result = {}
    for n in tiers:
        control, actual = ([r for r in rows if r['length'] == n] for rows in (before, after))
        entry = verdict(n, control, actual)
        require(abs(gains[n] - entry['decode_gain']) < 1e-10, 'inconsistent decode')
        result[str(n)] = entry
    return result


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def verify():
    stage, tag = 'routepack', 'pilot-routepack'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], routepack=CANDIDATE)
    CHECK.scope(HERE, [tag])
    for name, digest in PINS.items():
        folder = control if name.startswith('pilot-burst') else HERE
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    parent = json.loads((control / 'pilot-burst.json').read_bytes())
    meta = json.loads((control / 'pilot-burst-modes.json').read_bytes())
    data, modes = read(tag), read(tag + '-modes')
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
    rec, port = CHECK.exclusive(tag, 520, [(modes['server_pid'], rows)], 0)
    expected = TILES['pilot_command'](tag)
    expected[-2] = TILES['ROOT'] + '/burst/.q4t-work/pilot-burst/http/results.json'
    argv = parent['server']['argv'].copy()
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(parent['server'], argv=argv), 'ordinary command')
    result = decide(parent['rows'], rows, [1024, 4096])
    misses = [v['misses'] for v in result.values()]
    require(result == read(tag + '-result') and misses == EXPECTED, 'HTTP decision')
    print('ordinary expert pilot', misses)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
