"""Recompute ordinary 35B combined-path decisions from HTTP and device records."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
ARENA = runpy.run_path(str(HERE.parent / 'qwen4-35b-arena-20261231/verify.py'))
PARENT = ARENA['PARENT']
JOINT = ARENA['JOINT']
STAGING = JOINT['STAGING']
SOURCE = '9652fd923ab999eb4c7e3b0246b976e797c2d79f'
WORKSPACE = '07826806bcacb4fc5f9f2c0f199f60d8c2a670f6'
PROGRAM = '48b3271a1906667aa12a8c5569ef7deaa2573d8b253fd1d9eec823917f886231'
CAPTURE = 'ec4f0f36339ccc7fb19d302d5439f76dd5405effed04c630dd258abd2b9a6b9e'
CACHE = '628e106234f4eac8c2183d066ff8045420739be77d850e99a670177fc1872a04'
PILOT = 'pilot-balance'
NUMERIC = 'numeric-balance'
# Keep the parent and earlier prefill experiment bound to their actual binaries.
RUN = STAGING['HC']['rules']()
RUN.HERE = HERE
RUN.PROGRAM.update(balance=PROGRAM, expert=PROGRAM)
RUN.WORKSPACE['balance'] = WORKSPACE
RUN.OLD['RUNNER'] = PARENT.OLD['RUNNER']
require = RUN.require


def mode(data, log):
    require((log['source'], log['workspace'], data['binary']) == (SOURCE, WORKSPACE, PROGRAM)
            and data['workspace'] == WORKSPACE
            and log['server_log_sha256'] == data['server_log_sha256']
            and re.fullmatch('[a-f0-9]{64}', data['server_log_sha256'])
            and log['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ] and sorted(log['projections']) == sorted(ARENA['PROJECTIONS']),
            'measured source, ordinary generation or grouped projections')


def measure(before, after, *, pilot):
    """Apply both prior end-to-end targets to each tier with the original cache paths."""
    changes, misses = ARENA['measure'](before, after, pilot=pilot)
    for tier, row in changes.items():
        if row['decode_gain'] < .05:
            misses.append((tier, 'decode'))
        if row['median_total_delta_ms'] >= 0 and (not pilot or tier != 1024):
            misses.append((tier, 'median total'))
        if tier != 1024:
            a, b = (next(r for r in series if r['length'] == tier) for series in (before, after))
            old, new = (s['cache'][-1]['ms'] for s in (a, b))
            require(0 < old < a['ttft'] * 1000 and 0 < new < b['ttft'] * 1000,
                    'shared prefix save duration')
            row['save_gain'] = 1 - new / old
            if tier == 45056 and new > .8 * old:
                misses.append((tier, '44K prefix save'))
    return {'changes': {str(k): v for k, v in changes.items()},
            'misses': [list(x) for x in misses]}


def compare(tag, before, after):
    report = measure(before, after, pilot=tag == PILOT)
    require(RUN.read(tag + '-result') == report, 'reported changes or stop point')
    print(tag, 'NO_GO' if report['misses'] else 'advance', report)
    return report['misses']


def lease(tag, receipt):
    if tag == PILOT:
        return ARENA['PREVIOUS']['lease'](tag, receipt)
    script = {NUMERIC: 'check', 'validation': 'full', 'natural': 'natural'}[tag]
    root = ARENA['ROOT']
    home = f'{root}/balance/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
            f'{root}/{script}-balance.py']
    if tag != 'natural':
        args.append(PROGRAM)
    cmd = receipt['command']
    n = receipt['nvml_session']
    end = n['shutdown']
    require(cmd[:-1] == [*args, '--port'] and cmd[-1].isdecimal() and 0 < int(cmd[-1]) < 65536
            and receipt['status'] == 'COMPLETED' and receipt['child_returncode'] == 0
            and receipt['performance_acceptance'] is False and receipt['compute_backend'] == 'nvml'
            and receipt['external_lease'] is False and receipt['lock_path'] == 'gpu-exclusive.lock'
            and receipt['nvml_worker_lifetime'] == end['worker_lifetime'] == 'lease'
            and n['worker_pid'] == end['worker_pid'] > 0 and n['worker_reaped'] is True
            and n['worker_returncode'] == 0 and n['status'] == end['status'] == 'OK'
            and end['operation'] == 'shutdown' and end['api_calls'] == ['shutdown']
            and n['completed_queries'] == n['queries'] == receipt['retained_samples'] > 0
            and re.fullmatch('[a-f0-9]{64}', receipt['retained_samples_sha256']), 'device lease')
    return cmd[-1]


def natural_window(rows, events):
    # The legacy natural client records durations but no absolute timestamps.
    # Warmups also ran serially inside the exclusive lease.
    elapsed = [r['q4t']['elapsed_s'] for r in rows]
    require(len(elapsed) == 15 and all(0 < v < math.inf for v in elapsed)
            and math.fsum(elapsed) <= events[1]['monotonic'] - events[0]['monotonic'],
            'natural requests exceed lease window')


def schedule(stages):
    previous = 0
    for tag, seconds, rows in stages:
        receipt = RUN.read(tag + '-lease')
        window = RUN.read(tag + '-window')
        port = lease(tag, receipt)
        if tag in (PILOT, 'validation'):
            server = RUN.read(PILOT if tag == PILOT else 'small')['server']
            require(server['argv'][5] == port, 'first server port')
        JOINT['check_window'](window, receipt, seconds, rows)
        if tag == 'natural':
            natural_window(RUN.read('natural')['rows'], window)
        require(previous < window[0]['monotonic'], 'overlapping stages')
        previous = receipt['finished']['monotonic']


def pilot(log):
    JOINT['pilot']()
    base = PARENT.read('pilot-joint')
    data = RUN.read(PILOT)
    mode(data, log)
    args = list(base['server']['argv'])
    args[5] = lease(PILOT, RUN.read(PILOT + '-lease'))
    require('--no-mtp' in args and data['server'] == dict(base['server'], argv=args)
            and all(data[k] == base[k] for k in
                    ('runner', 'build_cache', 'capacity', 'evalscope', 'plan', 'exit')),
            'pilot HTTP contract')
    RUN.OLD['cleanup'](data)
    rows = data['rows']
    require(ARENA['peak'](base, data) <= 0 and len({r['response_id'] for r in rows}) == 6,
            'pilot peak or responses')
    for r in rows:
        t = r['timing']
        require(r['success'] == r['released'] == 1 and r['outcome'] == 'success'
                and r['request_stream'] is True and r['response_id_valid'] is True
                and r['response_id'].startswith('chatcmpl-') and r['model'] == 'qwen4-35b-a3b'
                and t['within_client_boundaries'] is True and 0 < r['ttft'] < r['latency'] < math.inf
                and math.isclose(t['end_monotonic_seconds'] - t['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0,
                'pilot stream, timing or cleanup')
    require(not compare(PILOT, base['rows'], rows), 'pilot promotion')
    return rows


def numeric(data, earlier):
    require(data['binary'] == CAPTURE and earlier['binary'] == ARENA['CAPTURE']
            and earlier['capture'][0] == 'ordered_projection=pass cases=26'
            and data['capture'] == ['ordered_projection=pass cases=27', *earlier['capture'][1:]]
            and len(data['captures']) == 45 and data['captures'] == earlier['captures']
            and data['comparison'] == earlier['comparison']
            and all(0 <= data['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'single-row projection, expert or CPU comparison')


def short_writes(lines):
    count = 'worker_short_count requested=8388608 returned=4194304 file_size=4194304'
    require(lines == [count, '[PASS] prefix_real_short_count_does_not_return_digest',
                      count, '[PASS] prefix_real_short_count_does_not_publish_snapshot',
                      '2 tests, 2 passed, 0 failed, 0 skipped'], 'short write counts or handling')


def contracts():
    ARENA['contracts']()
    for filename in ('contracts.txt', 'direct.txt'):
        require((HERE / filename).read_bytes() == (ARENA['HERE'] / filename).read_bytes(),
                'host or vectorized operator result')
    numeric(RUN.read(NUMERIC), ARENA['RUN'].read('numeric-arena'))
    cache = (HERE / 'cache-contracts.txt').read_bytes()
    require(hashlib.sha256(cache).hexdigest() == CACHE, 'cache fault and recovery contracts')
    # The earlier FailNextWriteForTesting hook fails before the write call.
    # A separately linked worker returns a real positive partial byte count.
    short_writes((HERE / 'short-write.txt').read_text().splitlines())


def validation(logs):
    manifest = RUN.OLD['read']('quality')
    rows = []
    for tag, items in [('small', manifest[:9]), ('long', manifest[9:])]:
        a, b = PARENT.http(tag, 'joint'), RUN.http(tag, 'balance')
        require(RUN.OLD['quality'](a, items) == RUN.OLD['quality'](b, items)
                and [r['id'] for r in a] == [r['id'] for r in b], 'retrieval')
        rows.extend(b)
    for tag in ('small', 'long', 'performance'):
        data = RUN.read(tag)
        mode(data, logs[tag])
        require(ARENA['peak'](PARENT.read(tag), data) <= 0, 'validation peak')
    a, b = PARENT.http('performance', 'joint'), RUN.http('performance', 'balance')
    require(RUN.read('performance')['plan'] == PARENT.read('performance')['plan'],
            'five-tier protocol')
    return rows + b, compare('validation', a, b)


def natural_result(before, after, plain):
    changes, misses = {}, []
    for tier in ('1024', '4096', '16384'):
        a, b, ref = before['q4t'][tier], after['q4t'][tier], plain['plain'][tier]
        if b['first_s'] > .95 * a['first_s']:
            misses.append([tier, 'first token'])
        if b['decode_tps'] < 1.05 * a['decode_tps']:
            misses.append([tier, 'decode'])
        if b['elapsed_s'] >= a['elapsed_s']:
            misses.append([tier, 'total'])
        changes[tier] = dict(cold_gain=1 - b['first_s'] / a['first_s'],
                             total_gain=1 - b['elapsed_s'] / a['elapsed_s'],
                             decode_gain=b['decode_tps'] / a['decode_tps'] - 1,
                             relative_to_vllm={k: b[k] / ref[k]
                                               for k in ('first_s', 'elapsed_s', 'decode_tps')})
    return dict(changes=changes, misses=misses)


def natural(log):
    a, b = PARENT.read('natural'), RUN.read('natural')
    # Validate the original transcript for prompt identity. Its embedded
    # speculative reference must never enter a speed comparison.
    PARENT.reference_report(a)
    RUN.reference_report(b)
    STAGING['HC']['same_responses'](a['rows'], b['rows'])
    STAGING['plain']()
    plain = STAGING['RUN'].read('plain')
    matched = STAGING['plain_summary'](plain, b)
    server = b['server']
    require(ARENA['peak'](a['server'], server) <= 0, 'natural peak')
    mode(dict(binary=server['binary'], workspace=log['workspace'],
              server_log_sha256=server['server_log']), log)
    report = natural_result(a, b, plain)
    require(RUN.read('natural-result') == report, 'natural report')
    print('Natural medians relative to parent and plain vLLM', report, 'matched', matched)
    return report['misses']


def check_scope(folder, logs, misses):
    expected = {PILOT, 'small', 'long', 'performance'}
    if misses:
        require(not any(folder.glob('natural*')), 'natural run past stop')
    else:
        expected.add('natural')
        require({p.name for p in folder.glob('natural*')} ==
                {f'natural{suffix}.json' for suffix in ('', '-result', '-lease', '-window')},
                'missing natural evidence')
    require(set(logs) == expected
            and len({x['server_log_sha256'] for x in logs.values()}) == len(expected),
            'HTTP startup logs')


def verify():
    logs = RUN.read('capabilities')
    stages = [(PILOT, 520, pilot(logs[PILOT]))]
    contracts()
    stages.append((NUMERIC, 600, []))
    rows, misses = validation(logs)
    stages.append(('validation', 4800, rows))
    check_scope(HERE, logs, misses)
    if not misses:
        misses = natural(logs['natural'])
        stages.append(('natural', 1200, []))
    schedule(stages)
    print('Combined ordinary path', 'NO_GO' if misses else 'candidate targets passed', misses)


def probe_sources(engine):
    """Reconstruct the measured diagnostics without loading any model."""
    def source(path):
        return subprocess.check_output(
            ['git', '-C', engine, 'show', f'{SOURCE}:{path}'], text=True)

    def cut(text, start, end):
        pos = text.index(start)
        return text[pos:text.index(end, pos)]

    linear = source('src/model/linear_attention.cu')
    hc = source('src/model/hyperconnection.cu')
    scalar = '__device__ __forceinline__ float Bf16ToFloat'
    convert = cut(linear, scalar, '__device__ __forceinline__ float Silu')
    start = '// 35B prefill. Sixteen'
    old = cut(linear, 'template <int ROWS>\n__global__ void GatedDeltaNetRegKernel', start)
    new = cut(linear, start, '// ---- Chunked tensor-core Gated')
    mix = (cut(hc, scalar, '// GroupedGemmaRMSNorm')
           + cut(hc, '__global__ void MixGateKernel', '// Two adjacent BF16')
           + cut(hc, '__global__ void CombineWithGateKernel', 'Status CheckGemm'))
    cuda = (ARENA['HERE'] / 'operators.cu.in').read_text()
    cuda = (cuda.replace('@ORIGINAL@', convert + old)
            .replace('@CANDIDATE@', convert + new).replace('@HC@', mix))

    cpp = '#include "q4t/model/decoder_workspace.h"\n' + source('tools/verify/text_capture.cpp')
    pos = cpp.index('void Capture(const std::string& root, const Path& output) {')
    cpp = cpp[:pos] + (ARENA['HERE'] / 'experts.cpp.in').read_text() + '\n' + cpp[pos:]
    cpp = cpp.replace('  CheckExperts(model);', """  CheckArenaLayout();
  CheckExperts(model);
  CheckPrefillExperts(model, 0, 256, 0);
  CheckPrefillExperts(model, 19, 257, 0);
  CheckPrefillExperts(model, 39, 1006, 1);
  CheckPrefillExperts(model, 0, 4096, 1);
  CheckPrefillExperts(model, 19, 8192, 2);""")
    cpp = cpp.replace('  CheckProjection(128, 256, 2048);', """  CheckProjection(128, 256, 32);
  CheckProjection(255, 384, 96);
  CheckProjection(129, 256, 8192);
  CheckProjection(128, 256, 2048);""")
    cpp = cpp.replace('ordered_projection=pass cases=24', 'ordered_projection=pass cases=27')
    files = {'compare.cu': cuda.encode(), 'with-prefill.cpp': cpp.encode()}
    files['cache-main.cpp'] = (HERE / 'cache-main.cpp.in').read_bytes()
    files['short-write.cpp'] = (HERE / 'short-write.cpp.in').read_bytes()
    for test, fragment in [('server_cache_io_test.cpp', 'cache-io.cpp.in'),
                           ('server_session_isolation_test.cpp', 'session.cpp.in')]:
        files[test] = source('tests/' + test).encode() + (HERE / fragment).read_bytes()
    require({name: hashlib.sha256(data).hexdigest() for name, data in files.items()} == {
        'cache-main.cpp': 'f51b273149ea9dbef368c75ad329f7c2a0511ac59dd044aaaf109b529c74cbb0',
        'short-write.cpp': '2ca8f2126779de8eb209ea1a050cb21131b02fe14b46d8f205729077159abfa6',
        'server_cache_io_test.cpp':
            '853298e0691f8241e2f3bcf1fae55d6eaa12c762facd0270255d72ec33c25c8f',
        'server_session_isolation_test.cpp':
            '8b5012a52f33258c5bfff2e0430d83ea250bf138c3c4c4ad6497aa1dd7e3c425',
        'compare.cu': '0dcb6e2589c273a582f0e50677d4e6640f54532c4ac40338f5c0056ae95f06a1',
        'with-prefill.cpp': '65f28a24ab3e7337240c2cbdf3b392c16189734336f716ad8642dd03077e74e5',
    }, 'diagnostic source identity')
    return files


def emit(engine):
    files = probe_sources(engine)
    folder = engine / '.q4t-work' / 'balance-probes'
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (folder / name).open('xb') as output:
            output.write(data)
    print('Wrote verified diagnostic sources to', folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--emit-probes', type=Path, metavar='ENGINE_ROOT',
                        help='rebuild diagnostic sources from the measured Git revision')
    options = parser.parse_args()
    if options.emit_probes:
        emit(options.emit_probes)
    else:
        verify()
