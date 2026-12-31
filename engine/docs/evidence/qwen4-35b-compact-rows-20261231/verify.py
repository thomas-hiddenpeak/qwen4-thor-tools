"""Offline checks for the compact, non-speculative 35B prefill study."""

import argparse
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(HERE.parent / 'qwen4-35b-view-capacity-20261231/verify.py'))
require = PRIOR['require']
BLOCK = 8 << 20
PARENT = '32a809e5a82cc5478761d0c0dfc58a230a601eb1'
SOURCE = 'f1d9ad54de801bd115a51f3a7007dc693e3ec714'
WORKSPACE = '752913eb443093f7903b0f690f18defe38c191d5'
BINARY = '27538f6f115dc385a8c35079e5a5f66880e91cac24d6d0ca259834c934bdf763'
RUNNER = '4e568b98e581e27da51afe3d332c4e3c374839336363467ca781088757c348e7'
RAW = ('requested_max_len=208896 requested_max_seq=1 requested_max_prefill=4096 '
       'effective_max_len=208896 effective_max_seq=1 effective_max_prefill=4096 '
       'budget_enabled=1 budget_feasible=true')


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def tile(rows=104, threads=208):
    """Enumerate the logical tile, including the 96-lane third weight copy."""
    for height in (rows, 128):
        slots = [lane + i * threads for lane in range(threads)
                 for i in range((height * 4 + threads - 1) // threads)
                 if lane + i * threads < 4 * height]
        require(sorted(slots) == list(range(height * 4)), 'packed input ownership')
        stores = {(slot % 4 * 8 + k, (slot // 16) ^ (slot % 4 * 2), slot // 4 % 4)
                  for slot in slots for k in range(8)}
        require(len(stores) == height * 32 and all(q < 32 for _, q, _ in stores),
                'swizzled shared stores')
        for p in range(32):
            for q in range(height // 4):
                require(all((p, q ^ (p // 8 * 2), i) in stores for i in range(4)),
                        'missing shared read')
    outputs = [(lane // 16 * 4 + i % 4 + i // 4 * (rows // 2),
                lane % 16 * 4 + k % 4 + k // 4 * 64)
               for lane in range(threads) for i in range(8) for k in range(8)]
    require(len(outputs) == len(set(outputs)) == rows * 128
            and all(0 <= r < rows and 0 <= c < 128 for r, c in outputs),
            'output ownership')
    return len(outputs)


def staged(prefix, ready):
    """Reconstruct whole blocks before the final shared snapshot reaches disk."""
    require(0 < ready < prefix and ready % 4096 == 0 and prefix * 20480 >= 2 << 30,
            'committed prefix')
    parts = [10 * (ready * stride // BLOCK) for stride in (2048, 256)]
    require(ready == (prefix - 1) // 4096 * 4096, 'last committed chunk')
    return (*parts, sum(parts) * BLOCK)


def capacity(data):
    PRIOR['check_capacity'](data)
    require(data['capacity'].get('raw_lines') == [RAW], 'raw capacity report')


def decision(before, after):
    gains, misses = PRIOR['decide'](before, after, [1024, 4096])
    for n in (1024, 4096):
        x, y = ([r['latency'] for r in rows if r['length'] == n]
                for rows in (before, after))
        if any(b >= a for a, b in zip(x[1:], y[1:], strict=True)):
            misses.append((n, 'subsequent total'))
    return gains, misses


def pilot():
    seen = set()
    before, old_server, old_port = PRIOR['http']('pilot-viewbase', 'viewbase', seen)
    finish, port = PRIOR['lease']('pilot-viewbase', 0, 520, [old_server])
    require(port == old_port, 'control endpoint')
    tag = 'pilot-strow'
    after, meta = read(tag), read(tag + '-modes')
    require(meta['source'] == SOURCE and meta['workspace'] == after['workspace'] == WORKSPACE
            and after['binary'] == BINARY and after['runner'] == RUNNER
            and meta['server_log_sha256'] == after['server_log_sha256']
            and meta['lines'] == PRIOR['OLD']['MODES'] and not meta['study']
            and sorted(meta['projections']) == sorted(PRIOR['BASE']['ARENA']['PROJECTIONS'])
            and meta['views'] == [PRIOR['marker']('viewall')] * 6
            and meta['storage'] == PRIOR['read']('pilot-viewbase-modes')['storage'],
            'candidate identity or serving mode')
    capacity(before)
    capacity(after)
    require(all(before[k] == after[k] for k in ('build_cache', 'evalscope', 'plan', 'exit'))
            and PRIOR['BASE']['ARENA']['peak'](before, after) <= 0, 'schedule or capacity')
    args = before['server']['argv'][:]
    port = args[5] = after['server']['argv'][5]
    require(after['server'] == dict(before['server'], argv=args) and '--no-mtp' in args
            and port.isdecimal() and 0 < int(port) < 65536, 'ordinary server')
    rows = after['rows']
    PRIOR['TILES']['check_streams'](rows)
    PRIOR['READ']['STORE']['record_ids'](rows, seen, 6)
    PRIOR['RUN'].OLD['performance'](rows, [1024, 4096], 3)
    PRIOR['RUN'].OLD['cache_paths'](rows, quality=False)
    for x, y in zip(before['rows'], rows, strict=True):
        require(all(x[k] == y[k] for k in ('length', 'actual_input', 'actual_output',
                                           'finish', 'prompt_sha256', 'output_sha256')),
                'content or prompt mismatch')

    log = read(tag + '-lease')
    window = read(tag + '-window')
    start, stop = window
    end = log['finished']
    lo, hi = start['monotonic'], stop['monotonic']
    cmd = [arg.replace('viewall', 'strow')
           for arg in PRIOR['expected_command']('pilot-viewall', port)]
    raw = PRIOR['pinned'](HERE / (tag + '-queries.jsonl'), log['retained_samples_sha256'])
    samples = [json.loads(line) for line in raw.splitlines()]
    require(start['event'] == 'lease_acquired' and stop['event'] == 'lease_released'
            and start['pid'] == stop['pid'] == end['pid'] > 0
            and finish < lo < hi <= end['monotonic'] <= lo + 520
            and log['status'] == stop['status'] == 'COMPLETED'
            and type(log['child_returncode']) is int and log['child_returncode'] == 0
            and log['compute_backend'] == 'nvml' and log['lock_path'] == 'gpu-exclusive.lock'
            and log['external_lease'] is False and log['performance_acceptance'] is False
            and log['poll_interval_seconds'] == 1 and log['retained_samples'] == len(samples) > 0
            and log['command'] == cmd, 'pilot lease or command')
    PRIOR['GDN']['monitor_session'](log, samples)
    PRIOR['BASE']['JOINT']['check_window'](window, log, 520, rows)
    PRIOR['BASE']['STAGING']['HC']['single_stream'](rows)
    PRIOR['GDN']['ordered_pids'](samples, lo, hi, [meta['pid']])
    PRIOR['GDN']['check_coverage'](samples, [(meta['pid'], rows)])
    gains, failed = decision(before['rows'], rows)
    print(tag, round(hi - lo, 3), 's', len(samples), 'samples', gains, failed)
    require(len(seen) == 12, 'pilot response count')
    return failed


def sources(engine):
    def rev(ref):
        return subprocess.check_output(['git', '-C', engine, 'rev-parse', '--verify', ref],
                                       text=True).strip()
    require(rev(SOURCE + '^') == PARENT, 'research parent')
    for name, expected in [('src', '3e7fcba7150751e45a302f74fbf198fe757f4c2e'),
                           ('include', 'b960d88825aa94e2a7173e468afcc043cee5a00d')]:
        require(rev(SOURCE + ':' + name) == expected, 'research sources')
    for item in ('src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify'):
        require(rev(PARENT + ':' + item) == rev(PRIOR['CAPS']['viewbase'][0] + ':' + item),
                'control source ' + item)


def verify():
    manifest = PRIOR['pinned'](HERE / 'SHA256SUMS',
                               '2b8940cbca16b9cb33c9d0d92d1e54e3632a65faa5adae7e192b4e139cf20c53')
    for line in manifest.decode().splitlines():
        digest, name = line.split('  ')
        PRIOR['pinned'](HERE / name, digest)
    old = PRIOR['HERE']
    manifest = PRIOR['pinned'](old / 'SHA256SUMS', PRIOR['MANIFEST'])
    for line in manifest.decode().splitlines():
        digest, name = line.split('  ')
        if name.startswith('pilot-viewbase') or name == 'admission.json':
            PRIOR['pinned'](old / name, digest)
    require(pilot() == [(1024, 'uncached first token')], 'pilot stop')
    require(tile() == 13312, 'compact tile')
    require(staged(204788, 200704) == (490, 60, 4613734400), 'planned staging')
    print('Stopped at 1K cold first token. Tile and 200K extents are offline calculations only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path)
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        sources(args.check_sources)
    if args.programs:
        PRIOR['pinned'](args.programs / 'strow-program/q4t', BINARY)
        PRIOR['pinned'](args.programs / 'viewbase-program/q4t', PRIOR['CAPS']['viewbase'][2])
