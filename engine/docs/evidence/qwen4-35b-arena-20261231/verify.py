"""Replay the 35B ordinary-prefill pilots, resource correction and promotion."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
PREVIOUS = runpy.run_path(str(HERE.parent / 'qwen4-35b-writecheck-20261231/verify.py'))
JOINT = PREVIOUS['JOINT']
PARENT = JOINT['RUN']
TIERS = JOINT['TIERS']
ROOT = JOINT['ROOT']
RUN = JOINT['STAGING']['HC']['rules']()
RUN.HERE = HERE
RUN.OLD['RUNNER'] = PARENT.OLD['RUNNER']
require = RUN.require
IDENTITIES = {
    'scan': ('98b64806d732846c7af14f3bf60a620bc13c9171',
             'dec037f9e418a90e3af1d8d2a45cbd5506bf8888',
             '075242b756a7689f38329a9406b6e3ec339c4a9edddfbda3442299505540b58e'),
    'grouped': ('1b90f74c96b0df24578558121a222fab354954c9',
                '3334cab92b4546a3ad85edf1b1824b720ca58df9',
                '9d7739dad5e2406662117f0b6c148a62de328c70998b9dfe3e4a1ea0a494835d'),
    'arena': ('b9b111b7013aca8a98cc1972e9bd5b092c8ba688',
              '0e258f66764d717d92ecc3e5ce34e719446d5353',
              'a3d3549f468ac1261204f6b35ff6cf184c0c8a1455fcfa38517632815f53278c'),
}
SOURCE, WORKSPACE, PROGRAM = IDENTITIES['arena']
RUN.PROGRAM.update(arena=PROGRAM, expert=PROGRAM)
RUN.WORKSPACE['arena'] = WORKSPACE
CAPTURE = '5a4ab55337b459d59e67746ecf6002a3329203ef95a0f4092b237f7ae3af6273'
PROJECTIONS = [
    f'[q4t] MoE device {mode} grouped NVFP4 enabled: groups={groups} N={n} K={k} '
    f'mode={layout} cuBLASLt=130501'
    for mode, groups, layout in [('prefill', 256, 'expert-grouped'), ('decode', 8, 'per-row')]
    for n, k in [(1024, 2048), (2048, 512)]
]


def mode(name, data, log):
    require((log['source'], data['workspace'], data['binary']) == IDENTITIES[name]
            and log['workspace'] == data['workspace']
            and log['server_log_sha256'] == data['server_log_sha256']
            and re.fullmatch('[a-f0-9]{64}', data['server_log_sha256'])
            and log['lines'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
            ], 'identity or ordinary generation')
    expected = PROJECTIONS[2:] if name == 'scan' else PROJECTIONS
    require(sorted(log['projections']) == sorted(expected), 'expert dispatch')


def peak(parent, data):
    a, b = (x['quota'] for x in (parent, data))
    for q, item in ((a, parent), (b, data)):
        reservation = item['reservation']
        require([r['event'] for r in reservation] ==
                ['prepared', 'startup_complete', 'finalized']
                and all(0 < r['device_bytes'] <= q['peak_bytes'] for r in reservation),
                'reservation exceeds reported peak')
        require(q['enabled'] is True and q['scope'] == 'process_requested_cuda_bytes'
                and q['physical_ram_limit'] is False
                and 0 < q['peak_bytes'] <= q['limit_bytes']
                and q['byte_rejections'] == q['entry_rejections'] == q['stream_rejections'] == 0,
                'quota boundary')
    require(a['limit_bytes'] == b['limit_bytes'], 'quota changed')
    return b['peak_bytes'] - a['peak_bytes']


def measure(before, after, *, pilot):
    """Keep the 1K median separate from the two prefix hits at every longer tier."""
    tiers = TIERS[:2] if pilot else TIERS
    decode = JOINT['QUAD']['pairs'](before, after, tiers)
    changes, misses = {}, []
    for n in tiers:
        a, b = ([r for r in series if r['length'] == n] for series in (before, after))
        cold_a, cold_b = (median(r['ttft'] for r in seq) if n == 1024 else seq[0]['ttft']
                          for seq in (a, b))
        first = [(y['ttft'] - x['ttft']) * 1000 for x, y in zip(a, b, strict=True)]
        total = [(y['latency'] - x['latency']) * 1000 for x, y in zip(a, b, strict=True)]
        med_a, med_b = (median(r['latency'] for r in seq) for seq in (a, b))
        if cold_b > .95 * cold_a:
            misses.append((n, 'cold first token'))
        if total[0] >= 0:
            misses.append((n, 'first total'))
        if pilot and n == 1024 and med_b >= med_a:
            misses.append((n, 'median total'))
        changes[n] = dict(cold_gain=1 - cold_b / cold_a, decode_gain=decode[n],
                          ttft_delta_ms=first, total_delta_ms=total,
                          median_total_delta_ms=(med_b - med_a) * 1000)
    return changes, misses


def pilot(name, baseline, log):
    tag = 'pilot-' + name
    data = RUN.read(tag)
    mode(name, data, log)
    lease = RUN.read(tag + '-lease')
    args = list(baseline['server']['argv'])
    args[5] = PREVIOUS['lease'](tag, lease)
    require('--no-mtp' in args and data['server'] == dict(baseline['server'], argv=args)
            and all(data[k] == baseline[k] for k in
                    ('runner', 'build_cache', 'capacity', 'evalscope', 'plan', 'exit')),
            'server or pilot contract')
    RUN.OLD['cleanup'](data)
    rows = data['rows']
    require(len({r['response_id'] for r in rows}) == len(rows), 'repeated response')
    for r in rows:
        t = r['timing']
        require(r['success'] == r['released'] == 1 and r['outcome'] == 'success'
                and r['request_stream'] is True and r['response_id_valid'] is True
                and r['response_id'].startswith('chatcmpl-') and r['model'] == 'qwen4-35b-a3b'
                and t['within_client_boundaries'] is True and 0 < r['ttft'] < r['latency'] < math.inf
                and math.isclose(t['end_monotonic_seconds'] - t['start_monotonic_seconds'],
                                 r['latency'], abs_tol=1e-6)
                and 0 <= r['scheduler_ms'] <= r['elapsed_ms'] and r['mem_available_gb'] > 0,
                'stream, timing or cleanup')
    report, misses = measure(baseline['rows'], rows, pilot=True)
    delta = peak(baseline, data)
    if delta > 0:
        misses.append(('quota', 'peak'))
    require(misses == {
        'scan': [(1024, 'cold first token'), (1024, 'first total'), (1024, 'median total'),
                 (4096, 'cold first token')],
        'grouped': [(4096, 'cold first token'), ('quota', 'peak')],
        'arena': [],
    }[name], 'pilot outcome')
    print(tag, 'NO_GO' if misses else 'advance', misses, 'peak delta', delta, report)
    return tag, 520, rows


def numeric(data, parent, direct):
    cases = [(0, 256, 0), (19, 257, 0), (39, 1006, 1), (0, 4096, 1), (19, 8192, 2)]
    require(data['binary'] == CAPTURE and parent['binary'] == JOINT['CAPTURE']
            and data['capture'] == [
                'ordered_projection=pass cases=26', 'layout=pass cases=22',
                'expert_decode=pass layers=3 lanes=6144',
                *(f'expert_prefill=pass layer={layer} tokens={t} mode={kind} lanes={t * 2048}'
                  for layer, t, kind in cases),
                'layers=40 slots=2 first=11751 second=13 decode_equal=1']
            and len(data['captures']) == 45 and data['captures'] == parent['captures']
            and data['comparison'] == parent['comparison']
            and all(0 <= data['comparison'][k] <= .15 for k in ('logits_l2', 'decode_l2')),
            'workspace, expert or full-model comparison')
    require(len(direct) == 2 and direct[0] == 'hc_comparison=pass lanes=54876160'
            and json.loads(direct[1]) == dict(cases=36, output_values=339345408,
                                              state_values=18874368, mismatches=0, nonfinite=0),
            'HC output or GDN state')


def contracts():
    lines = (PARENT.HERE / 'contracts.txt').read_text().splitlines()
    require((HERE / 'contracts.txt').read_text().splitlines() == lines
            and len(set(lines[:-1])) == 61
            and lines[-1] == '61 tests, 61 passed, 0 failed, 0 skipped', 'host contracts')
    numeric(RUN.read('numeric-arena'), PARENT.read('numeric-joint'),
            (HERE / 'direct.txt').read_text().splitlines())


def driver(tag, record):
    name = {'numeric-arena': 'check', 'validation': 'full', 'natural': 'natural'}[tag]
    home = f'{ROOT}/arena/.q4t-work/{tag}/isolated-home'
    args = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
            f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
            f'{ROOT}/{name}-arena.py']
    if tag != 'natural':
        args.append(PROGRAM)
    cmd = record['command']
    n = record['nvml_session']
    end = n['shutdown']
    require(cmd[:-1] == [*args, '--port'] and cmd[-1].isdecimal() and 0 < int(cmd[-1]) < 65536
            and record['status'] == 'COMPLETED' and record['child_returncode'] == 0
            and record['performance_acceptance'] is False and record['compute_backend'] == 'nvml'
            and record['external_lease'] is False and record['lock_path'] == 'gpu-exclusive.lock'
            and record['nvml_worker_lifetime'] == end['worker_lifetime'] == 'lease'
            and n['worker_pid'] == end['worker_pid'] > 0 and n['worker_reaped'] is True
            and n['worker_returncode'] == 0 and n['status'] == end['status'] == 'OK'
            and end['operation'] == 'shutdown' and end['api_calls'] == ['shutdown']
            and n['completed_queries'] == n['queries'] == record['retained_samples'] > 0
            and re.fullmatch('[a-f0-9]{64}', record['retained_samples_sha256']), 'stage lease')


def schedule(stages):
    previous = 0
    for tag, seconds, rows in stages:
        record, window = RUN.read(tag + '-lease'), RUN.read(tag + '-window')
        if not tag.startswith('pilot-'):
            driver(tag, record)
        JOINT['check_window'](window, record, seconds, rows)
        require(window[0]['monotonic'] > previous, 'overlapping stages')
        previous = record['finished']['monotonic']


def validation(logs):
    manifest = RUN.OLD['read']('quality')
    require(RUN.read('small')['server']['argv'][5] == RUN.read('validation-lease')['command'][-1],
            'first server port')
    ordered = []
    for tag, items in [('small', manifest[:9]), ('long', manifest[9:])]:
        a, b = PARENT.http(tag, 'joint'), RUN.http(tag, 'arena')
        require(RUN.OLD['quality'](a, items) == RUN.OLD['quality'](b, items)
                and [r['id'] for r in a] == [r['id'] for r in b], 'retrieval')
        ordered.extend(b)
    for tag in ('small', 'long', 'performance'):
        data = RUN.read(tag)
        mode('arena', data, logs[tag])
        require(peak(PARENT.read(tag), data) <= 0, 'validation peak')
    before, after = PARENT.http('performance', 'joint'), RUN.http('performance', 'arena')
    require(RUN.read('performance')['plan'] == PARENT.read('performance')['plan'],
            'full performance plan')
    report, misses = measure(before, after, pilot=False)
    require(RUN.read('five-tier') == dict(
        misses=[list(x) for x in misses], changes={str(k): v for k, v in report.items()}),
        'published full-tier result')
    print('Five tiers', report, 'misses', misses)
    return ordered + after, misses


def natural_result(before, after, plain):
    results = {}
    for n in ('1024', '4096', '16384'):
        a, b, ref = before['q4t'][n], after['q4t'][n], plain['plain'][n]
        require(b['first_s'] <= .95 * a['first_s'] and b['elapsed_s'] < a['elapsed_s'],
                f'natural prompt target at {n}')
        results[n] = dict(cold_gain=1 - b['first_s'] / a['first_s'],
                          total_gain=1 - b['elapsed_s'] / a['elapsed_s'],
                          decode_gain=b['decode_tps'] / a['decode_tps'] - 1,
                          relative_to_vllm={k: b[k] / ref[k]
                                            for k in ('first_s', 'elapsed_s', 'decode_tps')})
    return results


def natural(log):
    a, b = PARENT.read('natural'), RUN.read('natural')
    # These historical transcripts pin the prompts and the ordinary q4t
    # responses. Their embedded reference used speculation. Only the separate
    # plain capture and its validated launch and counters supply vLLM timings.
    PARENT.reference_report(a)
    RUN.reference_report(b)
    staging = JOINT['STAGING']
    staging['plain']()
    plain = staging['RUN'].read('plain')
    matched = staging['plain_summary'](plain, b)
    JOINT['STAGING']['HC']['same_responses'](a['rows'], b['rows'])
    server = b['server']
    require(peak(a['server'], server) <= 0, 'natural peak')
    mode('arena', dict(binary=server['binary'], workspace=log['workspace'],
                       server_log_sha256=server['server_log']), log)
    print('Natural prompt medians', natural_result(a, b, plain), 'matched plain vLLM', matched)


def pilots(logs):
    JOINT['pilot']()
    baseline = PARENT.read('pilot-joint')
    stages = [pilot(name, baseline, logs['pilot-' + name]) for name in IDENTITIES]
    contracts()
    stages.append(('numeric-arena', 600, []))
    return stages


def probe_sources(engine):
    """Reconstruct the two diagnostic translation units without loading any model."""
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
    cuda = (HERE / 'operators.cu.in').read_text()
    cuda = (cuda.replace('@ORIGINAL@', convert + old)
            .replace('@CANDIDATE@', convert + new).replace('@HC@', mix))

    cpp = '#include "q4t/model/decoder_workspace.h"\n' + source('tools/verify/text_capture.cpp')
    pos = cpp.index('void Capture(const std::string& root, const Path& output) {')
    cpp = cpp[:pos] + (HERE / 'experts.cpp.in').read_text() + '\n' + cpp[pos:]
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
    cpp = cpp.replace('ordered_projection=pass cases=23', 'ordered_projection=pass cases=26')
    files = {'compare.cu': cuda.encode(), 'with-prefill.cpp': cpp.encode()}
    require({name: hashlib.sha256(data).hexdigest() for name, data in files.items()} == {
        'compare.cu': '0dcb6e2589c273a582f0e50677d4e6640f54532c4ac40338f5c0056ae95f06a1',
        'with-prefill.cpp': '6ee6e0d753b9e4a71b0405e500b4d534216a02e4d6ce4c7789ea1159bb6a6003',
    }, 'diagnostic source identity')
    return files


def emit(engine):
    files = probe_sources(engine)
    folder = engine / '.q4t-work' / 'arena-probes'
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (folder / name).open('xb') as output:
            output.write(data)
    print('Wrote verified diagnostic sources to', folder)


def instruction_coverage(data):
    same, different, added = (data[k] for k in ('matching', 'changed', 'candidate_only'))
    require(data['builds'] == dict(joint=JOINT['PROGRAM'], arena=PROGRAM)
            and len(same) == 73 and not data['parent_only'] and len(added) == 7
            and len(different) == 2
            and all(any(s in row['parent'] and s in row['candidate'] for row in different)
                    for s in ('ProjectTile', 'GatedDeltaNetRegKernelILi4'))
            and all(row['old_sha256'] != row['new_sha256'] for row in different)
            and all(row['instructions'] > 0 and re.fullmatch('[a-f0-9]{64}', row['sha256'])
                    for row in same)
            and len({r['parent'] for r in same + different}) == 75
            and len({r['candidate'] for r in same + different} | set(added)) == 82
            and sum('full_attention_cu_' in row['candidate'] for row in same) == 22
            and sum('moe_decode_cu_' in row['candidate'] for row in same) == 12,
            'host disassembly coverage')


def check_scope(folder, logs, misses):
    expected = {'pilot-' + name for name in IDENTITIES} | {'small', 'long', 'performance'}
    if not misses:
        expected.add('natural')
    require(set(logs) == expected
            and len({item['server_log_sha256'] for item in logs.values()}) == len(logs),
            'distinct program logs or stop point')
    for name in ('scan', 'grouped'):
        tag = 'pilot-' + name
        require({p.name for p in folder.glob(f'*{name}*.json')} == {
            f'{tag}.json', f'{tag}-lease.json', f'{tag}-window.json'
        }, 'additional evidence for a stopped candidate')
    if misses:
        require(not any(folder.glob('*natural*')), 'natural run past stop')


def verify():
    logs = RUN.read('capabilities')
    stages = pilots(logs)
    instruction_coverage(RUN.read('instructions'))
    rows, misses = validation(logs)
    stages.append(('validation', 4800, rows))
    check_scope(HERE, logs, misses)
    if not misses:
        natural(logs['natural'])
        stages.append(('natural', 1200, []))
    schedule(stages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--emit-probes', type=Path, metavar='ENGINE_ROOT',
                        help='rebuild diagnostic sources from the measured Git revision')
    options = parser.parse_args()
    if options.emit_probes:
        emit(options.emit_probes)
    else:
        verify()
