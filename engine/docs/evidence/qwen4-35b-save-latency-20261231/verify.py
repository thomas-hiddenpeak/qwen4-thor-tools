"""Rebuild the 35B shared-prefix worker windows from the ordinary HTTP run."""

from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
ORIGINAL = runpy.run_path(str(HERE.parent / 'qwen4-35b-kv-stride-20261231/verify.py'))
BURST = runpy.run_path(str(HERE.parent / 'qwen4-35b-prefix-burst-20261231/verify.py'))
CHECK = BURST['CHECK']
CHECK.HERE = HERE
require = CHECK.require
ROOT = BURST['ROOT']
SOURCE = '043471f42279e7757f597b2fd0f51bd185ae006b'
WORKSPACE = '04d24ac73a08b3e62d7cf5076b2edcb2e30f27ba'
DRIVER = '5471266767b6b3a78b5d023a91d2255cc7673467a7a72e152e8f45f2df0f9fab'
LENGTHS = [1024, 4096, 8192, 45056]
PINS = {
    'saveobs-trace-lease.json':
        '45531219b4b602cdb1d0abb0534ead010c760ebff1aab739bea4071d25050cb2',
    'saveobs-trace-queries.jsonl':
        'a1dbc8b3904ca71fcb4ccdba9b765058646ab856a86fd321a66d32b7e8ac4120',
    'saveobs-trace-window.json':
        '39b943a0c8143872eb18954543aabb95ee70cf1fd08139e72f1a81c73b409109',
    'sequence-worker.json':
        '1cb54dccc716d5c783b877cf1fd1a61d82d8c6adbed472a1865689eafc3e21a3',
    'sequence-worker.txt':
        '3e9f8b64d374e3908d46b666e7ddab5e6a09a75f496eac5bc39b5bfd70d317cd',
    'sequence.json':
        '143e1d6485a67c595c5095da50fa43f9dd61c3f02adfb7c50fdf6e140264669a',
    'qwen4-35b-kv-stride-20261231/performance.json':
        'b7defa48e9e3b14a60e5e6317dcdef94b0e0f646e6ca5e534bfa07e11e6d362e',
    'qwen4-35b-kv-stride-20261231/pilot-kvstride.json':
        'c6b1af3f4fa04964dac0cf57f0201e6df2f0f0b80ba95d0db9e66d21309dce9f',
}


def endpoints(line, duration, span):
    """Compare left- and right-endpoint estimates, both clipped to the save."""
    times, _, bins = BURST['sample'](line, duration, span)
    polls = [(int(re.match(r'-?\d+', item)[0]), 'W' in item) for item in line.split()]
    right = 0
    gap = 0
    for (lo, _), (hi, write) in zip(polls, polls[1:]):
        gap = max(gap, hi - lo)
        if write:
            right += min(hi, duration) - max(lo, 0)
    return times['pwrite'], right, gap, sum(v for k, v in bins.items() if k >= 12)


def classify(duration, left, right):
    require(0 <= left <= duration and 0 <= right <= duration and duration > 0,
            'invalid write estimate')
    if duration <= BURST['SAVE_LIMIT'] * 1000:
        return 'within save limit'
    if 2 * min(left, right) > duration:
        return 'slow save with majority pwrite at both endpoints'
    return 'slow save without consistent majority pwrite'


def accounting(save):
    # The hash is nested in dispatch. The worker runs in a separate process.
    stages = ('model_lock', 'ranges', 'cache_lock', 'metadata', 'open', 'copy_api',
              'padding', 'sha256', 'pwrite', 'publish', 'cleanup', 'residual')
    for kind, total in [('_ms', 'wall_ms'), ('_cpu_ms', 'cpu_ms')]:
        require(abs(sum(save[s + kind] for s in stages) - save[total]) < .01
                and 0 <= save['in_write_sha256' + kind] <= save['pwrite' + kind] + .001,
                'nested timing or stage total')
    require((save['max_write_ms'] > 50) == (save['slow_writes'] > 0),
            'inconsistent slow write count')


def verify():
    for name, digest in PINS.items():
        path = (HERE / name) if '/' not in name else (HERE.parent / name)
        require(sha256(path.read_bytes()).hexdigest() == digest, f'changed: {name}')
    base = ORIGINAL['read']('performance')
    pilot = ORIGINAL['read']('pilot-kvstride')
    obs = CHECK.read('sequence')
    info = CHECK.read('sequence-worker')
    rows = obs['rows']
    lease, port = CHECK.exclusive('saveobs-trace', 420, [(info['pid'], rows)], 0)
    home = ROOT + '/saveobs/.q4t-work/saveobs-trace/isolated-home'
    require(lease['command'] == [
        'env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
        f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
        f'{ROOT}/saveobs-driver.py', '--port', port], 'unexpected launcher')
    require(info['source'] == SOURCE and info['workspace'] == obs['workspace'] == WORKSPACE
            and base['binary'] == info['binary'] == obs['binary'] == ORIGINAL['CANDIDATE'][2]
            and info['driver'] == DRIVER and info['server_log_sha256'] == obs['server_log_sha256'],
            'program or server identity')
    argv = base['server']['argv'].copy()
    argv[0], argv[5] = ROOT + '/kvstride-program/q4t', port
    require(info['capabilities'] == [
        '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
        '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        and '--no-mtp' in argv and obs['server'] == dict(base['server'], argv=argv,
            effective_q4t_environment={'Q4T_SESSION_SAVE_TIMING': '1'}), 'ordinary inference')
    requests = [dict(input_tokens=n, max_tokens=256, total_tokens=n + 256, repeats=3)
                for n in LENGTHS]
    require(obs['plan'] == dict(pilot['plan'], lengths=LENGTHS, requests=requests)
            and obs['exit'] == dict(pilot['exit'], completed=len(LENGTHS))
            and all(obs[k] == base[k] for k in ('runner', 'capacity', 'build_cache', 'evalscope'))
            and BURST['BASE']['ARENA']['peak'](base, obs) <= 0, 'partial plan or peak')
    CHECK.RUN.OLD['cleanup'](obs)
    CHECK.TILES['check_streams'](rows)
    control = base['rows'][:12]
    ORIGINAL['STORE']['paired_ids'](control, rows, set(), 12)
    BURST['BASE']['JOINT']['QUAD']['pairs'](control, rows, LENGTHS)
    windows = info['windows']
    lines = (HERE / 'sequence-worker.txt').read_text().splitlines()
    duration, write, _ = BURST['intervals'](rows[3:], windows, lines)
    for window in windows[::3]:
        accounting(window['save'])
    left, right, gap, tail = endpoints(lines[-3], duration, windows[-3]['save']['file_span'])
    require(write == left, 'worker interval disagreement')
    print('44K save, left/right pwrite, max gap, left pwrite from 768 MiB (µs):',
          duration, left, right, gap, tail)
    print(classify(duration, left, right))


if __name__ == '__main__':
    verify()
