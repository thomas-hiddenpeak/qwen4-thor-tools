"""Replay a non-speculative HTTP pilot and the sparse ordered repair schedule."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-read-overlap-20261231'
SPLIT = HERE.parent / 'qwen4-35b-split-mask-20261231'
OLD = runpy.run_path(str(SPLIT / 'verify.py'))
AREA, BASE, RUN, TILES, GDN, require = (
    OLD[k] for k in ('AREA', 'BASE', 'RUN', 'TILES', 'GDN', 'require'))
PARENT = 'ae7f5e4cde23dba3f945e8f5d0269f69ec7de57a'
SOURCE = 'b7ec210498e6da7334c86090401c12adab0c2140'
WORKSPACE = '71b1869fd1448decb32e595d2d144a271d1827ce'
STRICT = 'f7f6b6272cf8d2a98e7932456bce6905ab49fa04'
PROGRAMS = {
    'readpipe-program/q4t': '13ccfdfd315e607a1d47706196eca702421fd2aaf464ec79e9de721263216774',
    'widerepair-program/q4t': '9a53c4bfc4b9374920c3cdb04cf7db5df51ba13d6afd637fb00c668d6532cc06',
    'widerepair-program/probe': '3977f7dc1d6900269248f6ea200bbad465e83ac3f7683221f34fa2d6bb29ba0c',
}
REPAIR = ['[repair] rows=128 cols=128 groups=512 slice=32']
PILOT = 'pilot-widerepair'
PROBE = 'probe-widerepair'


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def pinned(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, str(path))
    return data


def expected_command(tag, port):
    require(tag in (PILOT, PROBE), 'unexpected phase')
    command = OLD['expect_command'](tag, port)
    return [arg.replace('rowpair/.q4t-work/pilot-rowpair/http',
                        'readpipe/.q4t-work/readpipe-validation/performance') for arg in command]


def lease(tag, pid, after, rows=(), child=None):
    log = read(tag + '-lease')
    window = read(tag + '-window')
    start, stop = window
    lo, hi = start['monotonic'], stop['monotonic']
    deadline = 520 if tag == PILOT else 150
    finish = log['finished']
    port = log['command'][-1]
    raw = pinned(HERE / (tag + '-queries.jsonl'), log['retained_samples_sha256'])
    samples = [json.loads(line) for line in raw.splitlines()]
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == finish['pid'] > 0
            and after < lo < hi <= finish['monotonic'] <= lo + deadline
            and log['status'] == stop['status'] == 'COMPLETED'
            and type(log['child_returncode']) is int and log['child_returncode'] == 0
            and log['compute_backend'] == 'nvml' and log['lock_path'] == 'gpu-exclusive.lock'
            and log['external_lease'] is False and log['performance_acceptance'] is False
            and log['poll_interval_seconds'] == 1 and log['retained_samples'] == len(samples) > 0
            and port.isdecimal() and 0 < int(port) < 65536
            and log['command'] == expected_command(tag, port), 'lease or command')
    GDN['monitor_session'](log, samples)
    GDN['ordered_pids'](samples, lo, hi, [pid])
    if tag == PILOT:
        GDN['check_coverage'](samples, [(pid, rows)])
        BASE['JOINT']['check_window'](window, log, deadline, rows)
    else:
        first = min(s['monotonic'] for s in samples if s['pids'])
        require(child['event'] == 'child_started' and child['pid'] == start['pid']
                and lo < child['monotonic'] <= first and pid == child['child_pid'], 'probe owner')
    print(tag, round(hi - lo, 3), 's, samples', len(samples))
    return finish['monotonic'], port


def modes(info, data, control=False):
    source = STRICT if control else SOURCE
    exe = 'readpipe-program/q4t' if control else 'widerepair-program/q4t'
    require(data['binary'] == PROGRAMS[exe] and info['source'] == source
            and info['workspace'] == data['workspace']
            and info['server_log_sha256'] == data['server_log_sha256']
            and info['lines'] == OLD['MODES'] and '--no-mtp' in data['server']['argv']
            and sorted(info['projections']) == sorted(BASE['ARENA']['PROJECTIONS']),
            'program, mode or grouped projections')
    if control:
        require(data['server']['effective_q4t_environment'] == {}, 'control overrides')
    else:
        require(data['workspace'] == WORKSPACE and info['repair'] == REPAIR
                and info['study'] == [OLD['MARKERS'][1]]
                and data['server']['effective_q4t_environment'] == {OLD['FLAG']: '1'},
                'unexpected projection width or mode')


def client_timing(rows):
    for row in rows:
        require(0 < row['ttft'] < row['latency'] < math.inf and row['actual_output'] == 256
                and math.isclose(row['decode_tps'], 255 / (row['latency'] - row['ttft']),
                                 rel_tol=1e-12), 'ordinary decode interval')


def pilot():
    before = json.loads(pinned(CONTROL / 'performance.json',
        'af2cc9f750fc262887e5abafb1915e7d185b43c0f5fae3affae3f92e52efdebd'))
    origin = json.loads(pinned(CONTROL / 'performance-modes.json',
        '3802081d8e45850b4a059358821567b8e7c64089e501acea01c51343fe1aebdc'))
    template = json.loads(pinned(SPLIT / 'pilot-inputmask.json',
        '08c57ffc80b7353b9c3d2faf265bfbc5fcfd3f27b46556e388910fc55e61a8ea'))
    data, info = read(PILOT), read(PILOT + '-modes')
    modes(origin, before, True)
    modes(info, data)
    finish, port = lease(PILOT, info['pid'], 0, data['rows'])
    args = list(before['server']['argv'])
    args[5] = port
    require(data['server'] == dict(before['server'], argv=args,
                                   effective_q4t_environment={OLD['FLAG']: '1'})
            and all(data[k] == before[k] for k in ('build_cache', 'evalscope', 'runner', 'capacity'))
            and before['plan']['client_protocol'] == 'one_evalscope_process_per_tier'
            and data['plan']['client_protocol'] == 'one_evalscope_process_per_request'
            and before['plan']['requests'][:2] == data['plan']['requests'], 'pilot identity')
    # Only the selected-tier plan and expected exit are inherited from the
    # earlier pilot. All timing, server and text comparisons use #1800.
    TILES['check_plan'](data, template, False)
    for run in (before, data):
        RUN.OLD['cleanup'](run)
        RUN.OLD['performance'](run['rows'], run['plan']['lengths'], 3)
        rows = run['rows'][:6]
        RUN.OLD['cache_paths'](rows, quality=False)
        BASE['STAGING']['HC']['single_stream'](rows)
        TILES['check_streams'](rows)
        client_timing(rows)
    require(BASE['ARENA']['peak'](before, data) <= 0 and data['reservation'][-1]['freed'] == 1289
            and before['reservation'][-1]['plan_sha256'] == data['reservation'][-1]['plan_sha256'],
            'reservation or CUDA peak')
    for ref, row in zip(before['rows'][:6], data['rows'], strict=True):
        require(all(row[k] == ref[k] for k in ('length', 'actual_input', 'actual_output',
               'prompt_sha256', 'output_sha256', 'finish')), 'prompt, output or termination')
    misses = AREA['decide'](before['rows'][:6], data['rows'])
    require(misses == [(4096, 'TTFT'), (4096, 'first'), (4096, 'total'),
                       (1024, 'decode'), (4096, 'decode')], 'pilot decision')
    print('4K save ms', [run['rows'][3]['cache'][1]['ms'] for run in (before, data)])
    return finish


def batches(case):
    """Count full operand sweeps, including overfull queues and padded tails."""
    m, n = case['m'], case['n']
    counts = bytes.fromhex(case['population'])
    require(case['k'] == 2048 and m > 0 and n > 0 and n % 128 == 0
            and len(counts) == m * (n // 64) and max(counts) <= 64
            and sum(counts) == case['redo'], 'word population')
    earlier = []
    for start in range(0, m, 64):
        for col in range(n // 64):
            bits = counts[col * m + start:col * m + min(start + 64, m)]
            earlier.append([sum(bits), sum((v + 3) // 4 for v in bits)])
    require(earlier == case['tiles'], 'original 64 by 64 layout')
    old = sum((groups + 255) // 256 for _, groups in earlier)
    crossed = 0
    sweeps = []
    for start in range(0, m, 128):
        for col in range(0, n // 64, 2):
            groups = 0
            for row in range(start, min(m, start + 128)):
                low, high = counts[col * m + row], counts[(col + 1) * m + row]
                groups += (low + high + 3) // 4
                crossed += int(low % 4 != 0 and high > 0)
            sweeps.append((groups + 511) // 512)
    # An old sweep reads (64+64) * 2048 BF16s. A paired one reads twice that.
    return old, sweeps, crossed


def probe(after):
    data = read(PROBE)
    child = data['child']
    lease(PROBE, child['child_pid'], after, child=child)
    require(data['program'] == PROGRAMS['widerepair-program/probe']
            and data['workspace'] == WORKSPACE and data['repair'] == REPAIR
            and sorted(data['study']) == sorted(OLD['MARKERS']), 'probe identity')
    original = json.loads(pinned(SPLIT / 'probe-splitmask.json',
        'ac492e8425915011126e8ed39bc5616d845b88ee286ea320b445f0bdf24b3c3f'))
    plain = [{k: v for k, v in case.items() if k != 'population'} for case in data['cases']]
    require(plain == original['cases'], 'old probe observations')
    AREA['check_cases'](plain)
    results = {}
    for case in data['cases']:
        if case['k'] == 2048:
            results[case['label']] = batches(case)
        else:
            require('population' not in case, 'unchanged control widths')
    old, sweeps, crossed = results['tile']
    require(old == 1024 and len(sweeps) == 256 and sweeps.count(2) == 108
            and sum(sweeps) == 364 and crossed == 24682
            and results['shifted'][1] == [8] * 8, 'split or dense repair coverage')
    random = [results[k] for k in ('short', 'tail', 'tile', 'narrow')]
    for name, cases in [('random', random), ('all 2048', results.values())]:
        print(name, 'logical operand MiB', sum(o for o, _, _ in cases) / 2,
              '->', sum(sum(s) for _, s, _ in cases), 'crossings', sum(c for _, _, c in cases))


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    changed = {
        'include/q4t/model/linear.h': 'f14be6f7de8d75bd156448858613b3fa821ca52a89fbd9e70231e3eb2ae99803',
        'src/model/ordered_projection.cu': '38bde899657b87a7795cb7233cb0728c334622d6d586ec24e2c87a4c4141813c',
        'src/model/projection_area.cuh': '2273447698ccd9a2b1292b45b9b1407580ee19e913438cadcfc7a28fdd7782b9',
    }
    require(git('rev-parse', SOURCE + '^').decode().strip() == PARENT, 'parent')
    runtime = ('CMakeLists.txt', 'src', 'include', 'cmake', 'tools/verify')
    require(set(git('diff', '--name-only', STRICT, PARENT, '--', *runtime).decode().splitlines())
            == {'src/server/cache_io.cpp', 'CMakeLists.txt'}, 'control delta')
    require(set(git('diff', '--name-only', PARENT, SOURCE).decode().splitlines())
            == changed.keys() | {'docs/STATUS.md', 'docs/log/2026-12-31.md'}, 'study scope')
    for name, digest in changed.items():
        require(sha256(git('show', SOURCE + ':' + name)).hexdigest() == digest, name)
    print('Research branch and parent verified')


def check_programs(root):
    for name, digest in PROGRAMS.items():
        pinned(root / name, digest)
    rebuilt = read('strict-rebuild')
    for folder, name in [('readcause', 'q4t'), ('readpipe-program', 'q4t_text_capture')]:
        details = OLD['compare_elf']((root / folder / name).read_bytes(),
                                     (root / 'widerepair-strict' / name).read_bytes())
        require(rebuilt[name] == details, 'strict ELF')
    print('Retained programs and strict rebuild verified')


def verify():
    raw = pinned(HERE / 'SHA256SUMS',
                 '765020f631907685cd7ab3a0646ebd3723dd1bb7843fb0a3336a9e3dff00d7fd')
    names = {n: h for h, n in (line.split('  ') for line in raw.decode().splitlines())}
    other = {'README.md', 'SHA256SUMS', 'verify.py', 'change-validation.json', '__pycache__'}
    require({f.name for f in HERE.iterdir()} - other == names.keys(), 'receipt scope')
    for name, digest in names.items():
        pinned(HERE / name, digest)
    probe(pilot())
    print('Reproduced the 2048-channel prefill stop. No performance acceptance.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    if args.programs:
        check_programs(args.programs)
