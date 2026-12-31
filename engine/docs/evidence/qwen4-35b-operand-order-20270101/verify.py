"""Replay the ordinary ordered-prefill operand study. A successful replay means stop."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
V = runpy.run_path(str(HERE.parent / 'qwen4-35b-ordered-prefix-20270101/verify.py'))
require, pinned = V['require'], V['pinned']
PARENT = '2195e7bb393c41fe0d48ac09af125b6feb9ad06a'
SOURCE = '294e97e798a19cb20268269b3c3965a5a5a19d4c'
WORKSPACE = '74c0dab81ce9a898b392366867192e3d953b5705'
PROGRAM = '16c6aea12059e6b3e0e2128ee3e80b4227268b07b0e91c1139c530ff2a9f72b4'
PILOT = 'pilot-op35'
MANIFEST = 'afb065c36fcdb94941acb6b61ca3ba22635857a1f040c8cc64662f871512e8f5'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_sources(root):
    V['check_sources'](root)

    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args], text=True).strip()

    targets = ['src', 'include', 'cmake', 'tools/verify', 'CMakeLists.txt']
    path = 'src/model/ordered_projection.cu'
    require(git('rev-parse', SOURCE + '^') == PARENT and
            not git('diff', '--name-only', V['CORRECTED'], PARENT, '--', *targets)
            and git('diff', '--name-only', PARENT, SOURCE, '--', *targets) == path
            and git('rev-parse', SOURCE + ':' + path) ==
            '3af65721a78d6e287995143cdcb8843a2148a50a', 'ordered projection scope')


def summarize(body):
    """Record static FFMA operand hints, not dynamic register traffic."""
    lines = re.findall(r'/\*[0-9a-f]{4,}\*/\s+(\S[^\n]*?)\s*;', body)
    ops = Counter(line.split()[0] for line in lines)
    flags = []
    for line in lines:
        if line.split()[0] == 'FFMA':
            match = re.fullmatch(r'FFMA R\d+, R\d+(\.reuse)?, R\d+(\.reuse)?, R\d+', line)
            require(match, 'unexpected FFMA')
            flags.append(bool(match[1]) + 2 * bool(match[2]))
    require(len(flags) == 32 * 8 * 8, 'FFMA issue count')
    return dict(instructions=ops, reuse=[flags.count(i) for i in range(4)],
                schedule=sha256('\n'.join(lines).encode()).hexdigest())


def compiled(program):
    usage = subprocess.check_output(['cuobjdump', '-res-usage', program], text=True)
    symbols = re.findall(r' Function (\w+ProjectTileILb([01])E\w+):\n *REG:(\d+) '
                         r'STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', usage)
    require(sorted(x[1] for x in symbols) == ['0', '1'], 'both store variants')
    names = [x[0] for x in symbols]
    result = subprocess.run(['cuobjdump', '-sass', '-fun', ','.join(names), program],
                            check=True, capture_output=True, text=True)
    # cuobjdump also searches unrelated fatbins in this multi-object executable.
    require(all(any(line == f"cuobjdump warning : Function listed in --function '{name}' "
                    "not found" for name in names) for line in result.stderr.splitlines()),
            'disassembler diagnostic')
    parts = re.split(r'Function : (\w+)\n', result.stdout)
    require(len(parts) == 5 and sorted(parts[1::2]) == sorted(names)
            and 'code for sm_110a' in parts[0], 'missing or duplicate tile')
    bodies = dict(zip(parts[1::2], parts[2::2], strict=True))
    return {mode: dict(summarize(bodies[name]), registers=int(reg), stack=int(stack),
                       shared=int(shared), local=int(local))
            for name, mode, reg, stack, shared, local in symbols}


def programs(root):
    V['programs'](root)
    for key, value in {
            'op35-program/q4t': PROGRAM,
            'op35-program/q4t_text_capture':
            'f6556c0c95af1694c5774637396028aedaddcc12c20b921bd443a8b4b6842625',
            'op35-pair.sh': '74797469466604defed03afb853f2ad85eff1428f032813cfc0190f7d38e5c90',
            'op35-collect.py': '74540145ca51926483b3b7af5b48fb7bac2c9136c1fba4d07adadd49e9d92388',
            'op35-stream.py': 'db2dbd6004beef724d2726976111e89e5ba566601dbb638c47f5913da2364644',
            'op35-pilot.sh': '15e20d85fad7770e44054cde9976be2bf2edb1f01169f593d112502f428e8749'
    }.items():
        pinned(root / key, value)
    for name, record in read('compiled').items():
        require(compiled(root / (name + '-program') / 'q4t') == record, 'binary schedule')


def schedules(data):
    require(set(data) == {'ordered35', 'op35'}, 'measured programs')
    for name, variants in data.items():
        require(set(variants) == {'0', '1'}, 'tile variants')
        for mode, entry in variants.items():
            ops = entry['instructions']
            hints = entry['reuse']
            require(ops['FFMA'] == sum(hints) == 2048 and len(hints) == 4
                    and all(type(i) is int and i >= 0 for i in hints)
                    and (ops['LDS.128'], ops['STS'], ops['LDGSTS.E.BYPASS.128']) == (132, 32, 8)
                    and entry['local'] == entry['stack'] == 0 and entry['shared'] == 50176
                    and entry['registers'] == (126 if (name, mode) == ('op35', '0') else 128),
                    'FFMA hints or resource use')
    for mode in ('0', '1'):
        a, b = (data[key][mode] for key in ('ordered35', 'op35'))
        require(a['schedule'] != b['schedule'] and a['reuse'][3] < b['reuse'][3],
                'no schedule or paired reuse change')


def decide(control, candidate):
    failed = []
    for group in (control, candidate):
        require([r['length'] for r in group] == [1024] * 3 + [4096] * 3 and
                all(isfinite(r[k]) and r[k] > 0 for r in group
                    for k in ('latency', 'ttft', 'decode_tps')), 'sample coverage')
    for i in (0, 3):
        a, b = control[i:i + 3], candidate[i:i + 3]
        n = a[0]['length']

        def middle(rows, key):
            return median(row[key] for row in rows)

        def cold(rows):
            return middle(rows, 'ttft') if n == 1024 else rows[0]['ttft']

        if cold(b) > cold(a) * .95:
            failed.append((n, 'cold TTFT'))
        if middle(b, 'decode_tps') < middle(a, 'decode_tps'):
            failed.append((n, 'decode'))
        if b[0]['latency'] >= a[0]['latency']:
            failed.append((n, 'first total'))
        if middle(b, 'latency') >= middle(a, 'latency'):
            failed.append((n, 'median total'))
    return failed


def lease(meta, rows, port):
    log = read(PILOT + '-lease')
    window = read(PILOT + '-window')
    start, stop = window
    lo, hi = start['monotonic'], stop['monotonic']
    finish = log['finished']
    after = V['read'](V['NATURAL'] + '-lease')['finished']['monotonic']
    command = [a.replace('ordered35', 'op35').replace('viewbase', 'ordered35')
               for a in V['expected_command'](V['PILOT'], port)]
    raw = pinned(HERE / (PILOT + '-queries.jsonl'), log['retained_samples_sha256'])
    samples = [json.loads(line) for line in raw.splitlines()]
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == finish['pid'] > 0
            and after < lo < hi <= finish['monotonic'] <= lo + 520
            and log['status'] == stop['status'] == 'COMPLETED'
            and type(log['child_returncode']) is int and log['child_returncode'] == 0
            and log['compute_backend'] == 'nvml' and log['lock_path'] == 'gpu-exclusive.lock'
            and log['external_lease'] is False and log['performance_acceptance'] is False
            and log['poll_interval_seconds'] == 1 and log['retained_samples'] == len(samples) > 0
            and log['command'] == command, 'lease or command')
    V['GDN']['monitor_session'](log, samples)
    V['BASE']['JOINT']['check_window'](window, log, 520, rows)
    V['BASE']['STAGING']['HC']['single_stream'](rows)
    V['GDN']['ordered_pids'](samples, lo, hi, [meta['pid']])
    V['GDN']['check_coverage'](samples, [(meta['pid'], rows)])
    print(PILOT, round(hi - lo, 3), 's, samples', len(samples))


def pilot():
    _, seen, failed = V['pilot']()
    require(not failed, 'measured control')
    before = V['read'](V['PILOT'])
    control = V['read'](V['PILOT'] + '-modes')
    data, meta = read(PILOT), read(PILOT + '-modes')
    V['strict'](meta, data['server']['effective_q4t_environment'])
    V['HC']['ordinary'](meta['lines'], data['server']['argv'])
    require(meta['source'] == SOURCE and meta['workspace'] == data['workspace'] == WORKSPACE
            and data['binary'] == PROGRAM and meta['server_log_sha256'] == data['server_log_sha256']
            and all(control[k] == meta[k] for k in ('storage', 'views', 'lines', 'packed'))
            and sorted(meta['projections']) == sorted(control['projections'])
            and not meta['early'], 'candidate identity and serving mode')
    V['COMPACT']['capacity'](data)
    require(all(before[k] == data[k] for k in ('runner', 'build_cache', 'evalscope', 'plan',
                                              'exit', 'reservation', 'capacity'))
            and V['BASE']['ARENA']['peak'](before, data) <= 0, 'schedule or capacity')
    args = before['server']['argv'][:]
    port = args[5] = data['server']['argv'][5]
    require(data['server'] == dict(before['server'], argv=args)
            and port.isdecimal() and 0 < int(port) < 65536, 'ordinary server')
    old, rows = before['rows'], data['rows']
    V['TILES']['check_streams'](rows)
    V['READ']['STORE']['record_ids'](rows, seen, 6)
    V['RUN'].OLD['performance'](rows, [1024, 4096], 3)
    V['RUN'].OLD['cache_paths'](rows, quality=False)
    for x, y in zip(old, rows, strict=True):
        require(all(x[k] == y[k] for k in ('length', 'actual_input', 'actual_output',
                                           'finish', 'prompt_sha256', 'output_sha256')),
                'content or prompt mismatch')
    require(len(seen) == 18 and V['records'](meta, rows) == V['records'](control, old)
            == {4074: 140513280}, 'request ids or prefix bytes')
    lines = (HERE / 'fragments.txt').read_text().splitlines()
    require(lines[:4] == (V['HERE'] / 'fragments.txt').read_text().splitlines()[:4],
            'tokenizer files')
    V['STORE']['PREVIOUS']['check_fragments'](lines[4:], [(V['PILOT'], old), (PILOT, rows)])
    lease(meta, rows, port)
    failed = decide(old, rows)
    require(failed == [(1024, 'cold TTFT'), (1024, 'decode'), (4096, 'cold TTFT'),
                       (4096, 'first total'), (4096, 'median total')], 'pilot decision')
    print('stop', failed)


def verify():
    for folder, digest in ((V['HERE'], V['MANIFEST']), (HERE, MANIFEST)):
        names = V['HC']['PREV']['manifest'](folder, digest)
        other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
        require({f.name for f in folder.iterdir()} - other == names.keys(), 'receipt scope')
        for name, checksum in names.items():
            pinned(folder / name, checksum)
    schedules(read('compiled'))
    pilot()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        programs(args.programs)
