"""Replay the one-token workspace pilot with the ordinary kv-stride control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / 'qwen4-35b-kv-stride-20261231'
PREV = runpy.run_path(str(CONTROL / 'verify.py'))
CHECK, Q, B, TILES, STORE, SHADOW, ROOT = (
    PREV[k] for k in ('CHECK', 'Q', 'B', 'TILES', 'STORE', 'SHADOW', 'ROOT'))
require = CHECK.require
BASE = '2291389ba5d257bb3f63cc5d6c43a45fa46885c9'
CANDIDATE = ('c76153e0b01d20ad863e52aa41b6b446c2e2eb3b',
             'f854a1f4c47b3e5780109d9412945ccb47d23643',
             '885cac4580a8155c474ef5dfc43b2eb5b3cfc835028b54dfc70c0e4b3ce117dc')
FAILED = ('1149f008d411103afe154f4f1a8fd530af4edd5b',
          'cb123f88d00e9591b2de09b0d3e96031dd5720b2',
          'bf493105a750267286553c36d86ac32c39459fc4536c245cf2c10c287282c3b0')
EXPERT = 'src/quant/moe_decode.cu'
COMBO = ('3b7e3e3627331d25ca5c9796bc323bfac8b802b7',
         'ec61e60f9dbfb17eabb47fe8c38296e9c94094c5',
         '84ae128b40a2632d0510f1a82a5c11c522b4cea3dbe630920617ffc217460f8e')
CHECK.HERE = HERE
CHECK.PROGRAMS['rowunroll'] = COMBO
CHECK.PROGRAMS['rowowned'] = CANDIDATE
CHANGES = {
    'include/q4t/model/decoder_workspace.h': '956414c5147e95fa62d3999afa39a6c174737b624701d975081b2912f8dbb817',
    'include/q4t/model/linear_attention.h': '08ec0bb0c97ab52cec37254e3a473259aa9e758f805f863396871f85f14a0335',
    'include/q4t/model/moe.h': '21bc90d0e204a62045b3cea0f246b0a8451e641a453bf00d392b22350e03e193',
    'include/q4t/quant/moe_decode.h': '955cf695a12c3b0c1355613f3dba91b8d9b3861ab29b3f0d8fbb3b6c9ab17c91',
    'include/q4t/quant/moe_gemm.h': 'f1be3b64049392b9f1632268cd48ea05b60042d2716154df91c48e319b8f5cab',
    'src/model/decoder_layer.cu': '4e8d3eefac43a3c8fc0afdfb158dc1ac2d01bebb534f4f96feef803a352e0998',
    'src/model/linear_attention.cu': '2ef604d81044060a910abcae18b2faf9c231c602b63241276c12f59a1b2463c8',
    'src/model/model_head.cu': '593a31c86b9bd277ba5c26d1ea27d7784664c0660c5222eba52dc331c1aca236',
    'src/model/moe.cu': '8a8640249c78ce602aa9b2998eca1826dec21c391a182dadc3f707a1bb0a5de8',
    'src/quant/moe_decode.cu': '8a24887be1c51f513d397b0cfe91806574dd8b131347a9b2d6ae35b1313de059',
    'src/quant/moe_gemm.cu': '0a2213e1f7376c0709ab05cac1c449e4b71720accdf85d718fbd0b7860636582',
}
PINS = {
    'cold-rowunroll-lease.json': 'e399ed5be25ca95220351e5e6f29513667372cbd118d9647da4815dd25f8bb37',
    'cold-rowunroll-modes.json': '85af3a15de58d767d4338d95a7721c331c17380e20ae5160bb865e600b89be22',
    'cold-rowunroll-queries.jsonl': 'd75859354bad706030b6194d342c937b866cf97129de3c58bccfa861cb7bf208',
    'cold-rowunroll-result.json': '7c32e0fe6993e280acac0a294bbb417c646a88dd41e4aa5f0a4aff7a3f3ee85e',
    'cold-rowunroll-window.json': '38697c8fbcaee92477f0403e830a8fb1662097b2a90c5ecdcc5264e58ec6e3b4',
    'cold-rowunroll.json': '0b677e2afa433025c58738e5072cf9b53afe61caba39ecdb8dc7f9580653a632',
    'failed-queries.jsonl': 'de1a94152c433c6bc753879896ee3446d9f685958ca8dbe5c3e5a50d9ee1a0c4',
    'failed.json': 'ad86dffd76d1a51e017d2e23e86fa1c744a088bc7769d4d2855f2cf7564a2fe3',
    'ownership.cpp.in': '21833ac88418df739ffcc7ed302de9c168b25bb2ee944d41dbdb5b8259fbd140',
    'ownership.txt': 'a7ed745e1edda95f5f2bad98dde1e56ab8a5e1c37a902f0fb9f620a6330a856f',
    'pilot-rowowned-lease.json': '44424c77b0b9adf573a4490b1e5e844c260b53bc0bd1c4e8e6ade2b2ec5d440d',
    'pilot-rowowned-modes.json': '3f6247e15a06bc1fbbf42ddabda2c5972e0f0de9af639829e2ae29daf2a7fe8b',
    'pilot-rowowned-queries.jsonl': '612e6fb96337457627aefd6c10d6b8a60e81b1e7533a1b47bdc38674ce26a41c',
    'pilot-rowowned-result.json': '4af824d03802ef5c2f51eea268078437c2d8450086a7224e675e1a066b683bd8',
    'pilot-rowowned-window.json': 'a4e735a361859d0abd69331c722074447a4459811c979b35e26554292f0b4a63',
    'pilot-rowowned.json': '22726cfc625307e4cccd46a5152c0c52af4f27d25821cfeee0a281b82a94a77d',
    'pilot-rowunroll-lease.json': '46244ecddab514f95105e22e5fe51b01db9e02078474a15cc18ea40e74d8abe4',
    'pilot-rowunroll-modes.json': '53e9eb960579b3333cf19068c0066fb96d615e87048f5b3ea81c503ac9de83ef',
    'pilot-rowunroll-queries.jsonl': 'f086b8b17e31ed97f048f6f9a0fcb304ec34cd432aed0062eebad9194cf3c8ad',
    'pilot-rowunroll-result.json': '14bc7f2f83a46b0a79b0124df45f0e50f5ba464e3b2fb0a9426619e15ae3eb03',
    'pilot-rowunroll-window.json': '2ff2a202cd743e81e51a146132817ebfe8ec7b0d22d7cbf469e8746ba9e7b428',
    'pilot-rowunroll.json': '455718e5f3e44d12f0248839353f19e305d9d0feb137613bafe9f8c6e583fbe7',
}


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])
    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', CANDIDATE[0] + '^').decode().strip() == FAILED[0]
            and git('rev-parse', FAILED[0] + '^').decode().strip() == BASE, 'candidate parent')
    require(git('diff', '--name-only', FAILED[0], CANDIDATE[0], *domain).decode().splitlines()
            == [EXPERT], 'repair scope')
    require(sha256(git('show', FAILED[0] + ':' + EXPERT)).hexdigest()
            == '4ec58f7c6aec7bdbc7940fea513d71f4f8ad0ac6478ce36a7454769ff6297c49', 'failed source')
    prior = git('diff', '--name-only', PREV['CANDIDATE'][0], BASE, *domain)
    require(prior.decode().splitlines() == [
        'cmake/ChatProtocolIdentity.cmake', 'src/server/chat_generation.cpp',
        'src/server/prefix_readback.h'], 'unexpected control differences')
    files = git('diff', '--name-only', BASE, CANDIDATE[0], *domain)
    require(files.decode().splitlines() == sorted(CHANGES), 'unexpected runtime change')
    for path, digest in CHANGES.items():
        require(sha256(git('show', CANDIDATE[0] + ':' + path)).hexdigest() == digest, path)
    projection = 'src/model/ordered_projection.cu'
    require(git('rev-parse', COMBO[0] + '^').decode().strip() == CANDIDATE[0]
            and git('diff', '--name-only', CANDIDATE[0], COMBO[0], *domain).decode().splitlines()
            == [projection] and sha256(git('show', COMBO[0] + ':' + projection)).hexdigest()
            == '71864c1b1a0e2bab1244d124e3a215ce57e2013aa69c9bd0177969a659ee9a77',
            'combined source')
    print('control and experimental sources verified')


def pilot(variant, ids, previous, cold=False):
    prefix = 'cold-' if cold else 'pilot-'
    tag = prefix + variant
    tiers = [45056] if cold else [1024, 4096]
    count = 3 * len(tiers)
    raw = (CONTROL / (prefix + 'kvstride.json')).read_bytes()
    require(sha256(raw).hexdigest() == PREV['PINS'][prefix + 'kvstride.json'],
            'control HTTP record')
    base = json.loads(raw)
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary(variant, data, info)
    require(not info['early'] and not info['layer_save'] and 'gdn_storage' not in info,
            'unexpected storage path')
    before, after = base['rows'], data['rows']
    STORE['paired_ids'](before, after, set(), count)
    STORE['record_ids'](after, ids, count)
    SHADOW['check_views'](info['views'], count)
    Q['cache_window'](after)
    TILES['check_streams'](after)
    TILES['check_plan'](data, base, cold)
    CHECK.RUN.OLD['cleanup'](data)
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'] == base['reservation'] and
            data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    if not previous:
        previous = check_failure(read('failed'), base, (HERE / 'failed-queries.jsonl').read_bytes())
    rec, port = CHECK.exclusive(tag, 320 if cold else 520, [(info['server_pid'], after)], previous)
    expected = TILES['pilot_command'](tag)
    expected[-2] = f'{ROOT}/kvstride/.q4t-work/{prefix}kvstride/http/results.json'
    argv = list(base['server']['argv'])
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'HTTP invocation')
    # Apply the same short HTTP gates as the prior ordinary decode decision.
    result = PREV['decide'](before, after, tiers)
    require(result == read(tag + '-result'), 'pilot arithmetic')
    return misses(result, variant == 'rowunroll' and not cold), rec['finished']['monotonic']


def misses(result, combined):
    decisions = {n: list(x['misses']) for n, x in result.items()}
    if combined:
        for n, entry in result.items():
            if any(v >= 0 for v in entry['total_ms']):
                decisions[n].append('individual total')
    return decisions


def check_failure(failed, base, raw):
    """A monitored process failure is never an HTTP performance sample."""
    require(tuple(failed[k] for k in ('source', 'workspace', 'binary')) == FAILED
            and failed['last'] == '[q4t][cleanup-fatal] api=cudaFreeAsync phase=unscoped error=1'
            and failed['modes'] == [
                '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'],
            'unexpected first version')
    exit_info, row = failed['exit'], failed['response']
    require(exit_info['completed'] == 0 and exit_info['server'] == 1
            and exit_info['http_output_checks_passed'] is False
            and exit_info['performance_acceptance'] is False
            and 'context-1024:run1' in exit_info['failure'] and row['success'] == 0
            and row['actual_output'] is None and row['request_stream'] is True
            and row['prompt_sha256'] == base['rows'][0]['prompt_sha256'],
            'failed request counted as successful')
    record, (first, last) = failed['lease'], failed['window']
    require(record['status'] == last['status'] == 'COMMAND_FAILED'
            and record['child_returncode'] == 1 and record['compute_backend'] == 'nvml'
            and record['nvml_worker_lifetime'] == 'lease'
            and record['nvml_session']['status'] == 'OK'
            and record['nvml_session']['worker_reaped'] is True
            and record['nvml_session']['shutdown']['status'] == 'OK'
            and record['nvml_session']['completed_queries'] == failed['polls'] == 24
            and first['event'] == 'lease_acquired' and last['event'] == 'lease_released'
            and first['pid'] == last['pid'] == record['finished']['pid']
            and 0 < last['monotonic'] - first['monotonic'] <= 520
            and sha256(raw).hexdigest() == record['retained_samples_sha256'],
            'failed lease')
    samples = [json.loads(x) for x in raw.splitlines()]
    require(len(samples) == 24 and all(s['status'] == 'OK' for s in samples), 'failed samples')
    CHECK.GDN['ordered_pids'](samples, first['monotonic'], last['monotonic'], [failed['pid']])
    return last['monotonic']


def ownership(engine, folder):
    """Compile only the audited ownership slices with a mock CUDA runtime."""
    require(folder.resolve().is_relative_to(engine.resolve() / '.q4t-work'),
            'use a fresh engine .q4t-work subdirectory')
    folder.mkdir(parents=True, exist_ok=False)
    lines = []
    for label, ref, expected in [('failed', FAILED[0], 2), ('fixed', CANDIDATE[0], 0)]:
        source = subprocess.check_output(
            ['git', '-C', engine, 'show', ref + ':' + EXPERT], text=True)
        body = source.split('Status MoEDecodePerRow(', 1)[1].split('// Expert-grouped path:', 1)[0]
        acquire = body[body.index('  const auto address ='):body.index('  auto* batch =')]
        release = body.split('  if (st) MoESubTiming::Instance().Stop(4, stream);\n', 1)[1]
        release = release.rsplit('\n}', 1)[0]
        template = (HERE / 'ownership.cpp.in').read_text()
        test = folder / (label + '.cpp')
        test.write_text(template.replace('  // BEGIN_ACQUIRE', acquire)
                        .replace('  // END_RELEASE', release))
        binary = folder / label
        subprocess.run(['g++-14', '-std=c++23', '-Wall', '-Wextra', '-Werror', '-O2',
                        test, '-o', binary], check=True)
        run = subprocess.run([binary.resolve()], capture_output=True, text=True)
        require(run.returncode == expected, 'unexpected ownership result')
        lines.append(f'{label} {expected} {run.stdout.strip()}')
    require(lines == (HERE / 'ownership.txt').read_text().splitlines(), 'ownership check')
    print(*lines, sep='\n')


def verify():
    meta = {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}
    require({p.name for p in HERE.iterdir()} - meta == set(PINS), 'evidence scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    ids = set()
    repair, end = pilot('rowowned', ids, 0)
    require(repair == {'1024': [], '4096': ['uncached first token']}, 'repair decision')
    short, end = pilot('rowunroll', ids, end)
    require(short == {'1024': [], '4096': []}, 'combined pilot')
    cold, _ = pilot('rowunroll', ids, end, cold=True)
    require(cold == {'45056': ['uncached first token', 'first total', 'save']},
            'cold decision')
    print('35B one-token reuse, repair stopped at 4K, combined stopped at 44K', cold)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--ownership', type=Path, metavar='NEW_DIRECTORY',
                        help='compile trusted ownership slices under ENGINE_ROOT/.q4t-work')
    args = parser.parse_args()
    if args.ownership and not args.check_sources:
        parser.error('--ownership requires --check-sources')
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
        if args.ownership:
            ownership(args.check_sources, args.ownership)
