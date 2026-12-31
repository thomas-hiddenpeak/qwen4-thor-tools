"""Replay shared KV transfers, cached restores and ordinary 35B HTTP."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
SHADOW = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-shadow-20261231/verify.py'))
CHECK, TILES, B, Q, STORE, RUN, ROOT = (
    SHADOW[k] for k in ('CHECK', 'TILES', 'B', 'Q', 'STORE', 'RUN', 'ROOT'))
CONTROL = SHADOW['CONTROL']
require = CHECK.require
BASE = '09cacd34595909fbf15cab2132d40b750cbf69d1'
CANDIDATE = ('c28b7c890cb05165d68af79f376fa8be10b3450f',
             '9a8bc55415f7993db083fb53d0ff6e45d406b520',
             '4feab92d9e0a14b13e51b9d74e1708c77fe04cf53dd8c9df2540d4dd2713d960')
CHECK.HERE = HERE
CHECK.PROGRAMS['kvstride'] = CANDIDATE
PROGRAM = SHADOW['PROGRAM']
PROGRAM.HERE = HERE
PROGRAM.PROGRAM['kvstride'] = CANDIDATE[2]
PROGRAM.WORKSPACE['kvstride'] = CANDIDATE[1]
NUMERIC = 'numeric-kvstride'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


RECOVERY = ('2b53a561781d30fe4abf2934cf4722c7f190f009',
            'fb342590a22cfa289e1882ec66b491004ad37abe',
            '96af1ed9b83f3b8e88b85d14edbbb3f064accacb6bd5ad99671fd997eba63b23')
CHECK.PROGRAMS['kvstream'] = RECOVERY
PROGRAM.PROGRAM['kvstream'] = RECOVERY[2]
PROGRAM.WORKSPACE['kvstream'] = RECOVERY[1]
READBACK = {
    'src/server/chat_generation.cpp':
        'd3b4f6b7b3862ceb533a02a0b7112b18745770cf67cf892a5580c1a09f5dbf07',
    'src/server/prefix_readback.h':
        '8ab05607fd134cfcbdbf2289ccdc593f05f4869af8d4fa2194db495da747a662',
}


def check_readback(paths, read_source, report):
    require(paths == sorted(READBACK), 'readback fix scope')
    for name, digest in READBACK.items():
        require(sha256(read_source(name)).hexdigest() == digest, name)
    require(report == 'PASS 16 cases: 2 optional refusals, 13 fatal, 1 normal\n',
            'stream fault cases')


FILES = {
    'include/q4t/model/decoder_layer.h':
        '2f42b44002b2eaab146b0c9f69637fe597c8f14697fe79436c158135108552eb',
    'include/q4t/model/linear_attention.h':
        'd48390aa29ca97f9bd3f6601a48e34a44a4d29fcd49dd197689d2240fcfc3890',
    'include/q4t/model/model.h':
        '3c7793daebbeb50724a1904da609a335fc653f4f99f611388ca4f215af71f57a',
    'include/q4t/server/session_cache.h':
        '354bb7552601ad57d7f03e8bd15969bba568d0af651072114850fef4c82c70ac',
    'src/model/decoder_layer.cu':
        'b8d452f01c53ff36427fa5758064f9bc858d7dc819ecd766f3e99ad5965ba75b',
    'src/model/gdn_storage.cuh':
        '065ff9514f36e2aaab07c1ad246b58034deb703dbd47e8beef53d5ca9bad8341',
    'src/model/gdn_storage_impl.cuh':
        'abe3d61829bddafb0b0246e41030d019652b0ce24f3ce6e0f4e3a1da11805e9e',
    'src/model/linear_attention.cu':
        'e9ebc3a4fbb1226ed993a1d779eee7bff655a970e4610988a8df1039aef909ef',
    'src/model/model.cu':
        'e7b9f71b24f382e71dde79672e64095f08c784b862a204e848aca63ba5811442',
    'src/model/ordered_projection.cu':
        '152b03864b54de0872e769126c260fc0cf919323521c5463308a85a515dc9efb',
    'src/model/vocab_bits.cuh':
        '55c3782ed66ef9e48afa53547e43ef1819e635f50b7b42df9aaa1fd8295d85a7',
    'src/server/chat_embeddings.cpp':
        'be73b75e6cafe5561ca7c01b5daa0e9b2e1ca3acc68aa8752d3e1e5eb118043d',
    'src/server/chat_generation.cpp':
        '7cdacf261f803d243768abefd4d6743ba50bac1a80bb3a045949b0beb8e4959d',
    'src/server/chat_scheduler.cpp':
        'fa100a1c6bd745aa7dec9bd1780b8124b2b341fed25f72e96acb4cc4b0d6840a',
    'src/server/session_cache.cpp':
        '48d234fafde5ed0892c6a6f4c17331d91f9da2f11f20fa831f63200c129e6b30',
    'src/server/session_state.cpp':
        '3530a6daf83fe23f976e3d9136c14f9774d7b83dfc01139d591a44a3c431a52c',
    'tools/verify/text_capture.cpp':
        'b4872a66ff5f876ed67cefcf354ef328e25b70ee426e19ca189643f425d886eb',
}


PINS = {
    'deep-kvstream-lease.json': 'a9e20c4a6f212ef897e0f08bf4bb6de2f636918ec12fab2eea476e4d86406ce7',
    'deep-kvstream-modes.json': '3f92433552ffe12673dbf48e2288b06d9498fc0d18906eabff32258b220e969c',
    'deep-kvstream-queries.jsonl': '6b26b02d678329d788ffc25b29ee617b2da0d366126ade284e44de9a8dd95d3b',
    'deep-kvstream-result.json': 'acf82824d0d9db063eed94105418174ec4baee1f2e7bd3cc289b3b2dd9aec0b3',
    'deep-kvstream-window.json': '8054f496c08c88b94930f913966df20b754395f43e96bbfdee91a07696399a13',
    'deep-kvstream.json': '962314a8f9f6fc37e1a67db79f0c44d028327f68c1de3e995eb467576bf3ed33',
    'stream-host.cpp.in': '4d1f90ca9f0a69982dd5bdc3766a7afedc427b6589bc9edba4fd594b8de4bcc8',
    'stream-host.txt': '702c29dc7503b40eec9dd1795698c9d7bfe487358d70a6b1f6fc3aca3a2c13cb',
    'cold-kvstride-lease.json': '1cea0c61b5d847e0a041cb0d63dceae62499ee1f6f173a4c331c71ab9b164637',
    'cold-kvstride-modes.json': '6e39184aea2ba50bbe875d7f7facd982b950693de863616bd29adfb2703bdb75',
    'cold-kvstride-queries.jsonl': '02c3154749fc91c7d53d1ceda330574856eb0aa3409e41bf35d9d30fc14b271a',
    'cold-kvstride-result.json': '6ec3150e77cd09afe868f4c2c684710890e8d06224a6153698735cdcc045b9a8',
    'cold-kvstride-window.json': '12e546d675616e68a59d0514f6826dc11243abc535f991bcc36fd67db421c5fd',
    'cold-kvstride.json': 'c4d9855bf18903d135863d84480cb7d9217dd9fe09d8f80f6ba8991931daaa39',
    'contracts.txt': '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04',
    'deep-kvstride-lease.json': '1b0845da24df6976fb40bb3c505e247f07185c49abba12f7393d2cf0194f9b40',
    'deep-kvstride-modes.json': '62b764fac4a0b25a0c271fbd9b903901e6bc548cf9625e0607718db6bf34fa09',
    'deep-kvstride-queries.jsonl': 'b501b6534a7d0e35ee8a5a80310d9f1836b602b4b757b743066c098aaf4069e7',
    'deep-kvstride-result.json': '9b40a3c341ffa0309fffc35b7d6c83211cae55d305f78718fce314cce19a8aa0',
    'deep-kvstride-window.json': '864be4feaaea45f1ec3bfbf4b8ca3692d76151d7f474a533e2e9d0437ea979d6',
    'deep-kvstride.json': '8a269fb8ee4e63bff9058436cecad8a811f8c9a19060e1b8224350a2b64fa6fb',
    'kvstride-natural-lease.json': '8659a77eb576d8121a5e0ca193801382abb8170c7f76e13115fbb2239f7a403b',
    'kvstride-natural-queries.jsonl': 'f016998781159711afa4df39e20e5e841d14f12c28549c45ed6af43239ba3853',
    'kvstride-natural-window.json': '1f9f590bea79736c91b48921bf411ca0eb30df0cb6118f4379da2080e5e1a0d7',
    'kvstride-validation-lease.json': '61663e64e0a5f0c85a27cfb50db5803bc34ab8543df317ded9c49a684af588f2',
    'kvstride-validation-queries.jsonl': '19913e86da2662183bb2bad55e871d596f506b5b8c5b93564f76e681f811aec8',
    'kvstride-validation-result.json': 'b1d05c7359e794a5b09f998bd957e9c4a95b68f52942beb56087b36073a580d0',
    'kvstride-validation-window.json': '5f4337deb8d05472668f03c926a248574c1ca9affe51ab324b4c4cde8170525f',
    'long-modes.json': 'a1aa55ca6fdca5f906521da017df959c91d1ac149a0210cbd7bc93095dc38409',
    'long.json': 'dca3366c8b7617c6ea163ed95ce055107d5ddc0c67685b8f9cf157e65d1f4924',
    'natural-modes.json': 'a89cff6a988be7a56a3d5559bacdd048f148b52963dbe9bd67a0e847f492ad01',
    'natural.json': 'b0571da0e5e4d936928c5e1d9834b408066f2a10990b64ac40145d2dd5e352ed',
    'numeric-kvstride-lease.json': '35008e6b8764bd4e1984b126a07b38c6d296cd6630a83897b3200ac2d4658d54',
    'numeric-kvstride-queries.jsonl': '28d0a1cbd5a31fe668dc9646df6534766e46f6b3b486ed367e006130278224e6',
    'numeric-kvstride-window.json': '09d37b19e32a8b54ee005fe7d897e9eb35416cead2763478318bc9a341aed568',
    'numeric-kvstride.json': 'c804ce2ea8217b997a59e948b7345fef972a6b5512bbb69496646af830d11c41',
    'performance-modes.json': 'b2c7b43f24afefcbc2e830decfe6d634d8df327161818c71f97fda1abf824267',
    'performance.json': 'b7defa48e9e3b14a60e5e6317dcdef94b0e0f646e6ca5e534bfa07e11e6d362e',
    'pilot-kvstride-lease.json': 'b418716e0cea36c0346c9181cd9b345f7ff15ab60c1358ef5161067aed1c2395',
    'pilot-kvstride-modes.json': 'c3d2f17b7016140cdcf227ec974d1a9b8b7f0d6f5e40eb192122fd1039ced4a2',
    'pilot-kvstride-queries.jsonl': '8f0bca937df96fced65256d4d513903d49078b3c7a5be732f64ab72878db1f16',
    'pilot-kvstride-result.json': '8a8fb539df940fc125578a1805ce20013bbd43ad9a654206ee50be607f726b69',
    'pilot-kvstride-window.json': 'ce2a717df5cd6f5c413f7727a8bf3a4e9d143209eb4d56d3f34e866b45c915d0',
    'pilot-kvstride.json': 'c6b1af3f4fa04964dac0cf57f0201e6df2f0f0b80ba95d0db9e66d21309dce9f',
    'small-modes.json': 'd4f947721b72b5b9816d70cb31ba1c4ab5a9a4bea3d72ffff70992ce3f7ae41e',
    'small.json': '1c76f42e25bd546b013cf733b8192a0faac85ef582066e3b74c6c01b533f202b',
    'staging.cpp.in': '28ac7397fbd6c3a596949e67d313f41f717b5c17a93c511f8ef1a46a4c761ae3',
    'staging.txt': '2ed6807b6ced041f49a77dd58674e152533f4d3291b5d031be47eba2261b0762',
    'target.txt': '681777e1c111523b9c4bcd48ec613a04fa52915781412f5f0f99020a0cea593b',
}


def early_transfer(row, line, *, total=4916412416):
    text = re.fullmatch(
        r'\[prefix-kv\] request=(\S+) prefix=(\d+) ready=(\d+) blocks=(\d+) '
        r'early_bytes=(\d+) tail_bytes=(\d+) early_ms=(\d+\.\d{3}) '
        r'tail_ms=(\d+\.\d{3}) saved=1', line)
    require(text and text[1] == row['response_id'], 'stage and request identity')
    length, ready, blocks, early, tail = (int(text[i]) for i in range(2, 7))
    work, final = map(float, (text[7], text[8]))
    size = 8 << 20
    last = (length - 1) // 8192 * 8192
    require(length == row['actual_input'] - 1 and length in (204788, 204799)
            and last == ready and 0 < ready < length and length * 20480 >= 2 << 30,
            'uncommitted rows')
    require(early == blocks * size == (ready * 2048 // size) * 10 * size
            and 0 < tail < total == early + tail, 'staged extent coverage')
    save = row['cache'][-1]
    require(save['event'] == 'save' and save['prefix'] == length
            and save['layout'] == 'target' and save['source'] == 'shared'
            and save['disk_bytes'] >= total and save['error'] == 'none'
            and min(work, final) > 0 and abs(save['ms'] - work - final) < .0011,
            'transfer and pool accounting')
    return early, tail, work, final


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
    require(n in (1024, 4096, 45056, 204800), 'unexpected pilot tier')
    misses = []
    if first(actual) > first(control) or (n == 204800 and first(actual) == first(control)):
        misses.append('uncached first token')
    if center(actual, 'decode_tps') < 1.02 * center(control, 'decode_tps'):
        misses.append('decode')
    if actual[0]['latency'] >= control[0]['latency']:
        misses.append('first total')
    if center(actual, 'latency') >= center(control, 'latency'):
        misses.append('median total')
    if n == 45056 and actual[0]['cache'][-1]['ms'] > 1911.2056:
        misses.append('save')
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
def pilot(kind, previous, seen, variant='kvstride'):
    require(variant == 'kvstride' or (variant, kind) == ('kvstream', 'deep'),
            'unexpected program or scope')
    tag = kind + '-' + variant
    deep = kind == 'deep'
    tiers, seconds = {'deep': ([204800], 600), 'pilot': ([1024, 4096], 520),
                      'cold': ([45056], 320)}[kind]
    base = RUN.read('performance' if deep else kind + '-burst')
    data, info = read(tag), read(tag + '-modes')
    CHECK.ordinary(variant, data, info)
    require(not info['layer_save'] and 'gdn_storage' not in info, 'stored weights')
    Q['cache_window'](data['rows'])
    TILES['check_streams'](data['rows'])
    CHECK.RUN.OLD['cleanup'](data)
    SHADOW['check_views'](info['views'], 3 * len(tiers))
    before = base['rows'][-3:] if deep else base['rows']
    # Five-tier validation later reuses exactly this prior 200K control.
    STORE['paired_ids'](before, data['rows'], set(), 3 * len(tiers))
    STORE['record_ids'](data['rows'], seen, 3 * len(tiers))
    expected = TILES['pilot_command']('pilot-' + variant if deep else tag)
    if deep:
        template = RUN.read('pilot-burst')
        plan = dict(template['plan'], lengths=tiers, requests=[
            dict(input_tokens=204800, max_tokens=256, total_tokens=205056, repeats=3)])
        TILES['check_plan'](data, dict(template, plan=plan, exit=dict(template['exit'], completed=1)),
                            False)
        expected = [s.replace('pilot-' + variant, tag) for s in expected]
        expected[expected.index('--perf-lengths') + 1] = '204800'
        expected[-2] = f'{ROOT}/burst/.q4t-work/burst-validation/performance/results.json'
        check_writes(info['early'], data['rows'], 'performance')
        print('200K staged write and two shared restores verified')
    else:
        TILES['check_plan'](data, base, kind == 'cold')
        expected[-2] = f'{ROOT}/burst/.q4t-work/{kind}-burst/http/results.json'
        require(not info['early'], 'unexpected early save')
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'] == base['reservation'] and
            data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rec, port = CHECK.exclusive(tag, seconds, [(info['server_pid'], data['rows'])], previous)
    argv = base['server']['argv'].copy()
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'ordinary command')
    result = decide(before, data['rows'], tiers)
    require(result == read(tag + '-result'), 'pilot numbers')
    misses = [(n, x) for n, values in result.items() for x in values['misses']]
    print(tag, 'ordinary 35B', misses or 'pass')
    return rec['finished']['monotonic'], misses


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])
    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', CANDIDATE[0] + '^^').decode().strip() == BASE,
            'unexpected parent')
    paths = git('diff', '--name-only', BASE, CANDIDATE[0], *domain)
    require(paths.decode().splitlines() == sorted(FILES), 'changed runtime files')
    for path, digest in FILES.items():
        require(sha256(git('show', CANDIDATE[0] + ':' + path)).hexdigest() == digest, path)
    changed = git('diff', '--name-only', CANDIDATE[0], RECOVERY[0], *domain)
    check_readback(changed.decode().splitlines(),
                   lambda path: git('show', RECOVERY[0] + ':' + path),
                   (HERE / 'stream-host.txt').read_text())
    # The main model file also carries the independent diagnostic fix.
    for path, digest in SHADOW['FILES'].items():
        if path != 'src/model/model.cu':
            require(FILES[path] == digest, 'GDN change outside the model owner')
    print('Production source identity and GDN kernels verified')


    def body(revision):
        data = git('show', revision + ':src/model/linear_attention.cu').decode()
        start = data.index('// 35B prefill. Sixteen')
        return data[start:data.index('// ---- Chunked tensor-core Gated', start)].strip()

    reference = B['probe_sources'](engine)['compare.cu'].decode()
    old, new = body(B['SOURCE']), body(CANDIDATE[0])
    require(reference.count(old) == 1 and new != old, 'prefill source boundary')
    require(sha256(reference.replace(old, new).encode()).hexdigest() ==
            HASHES['scan_source'], 'GDN state comparison source')
    source = git('show', CANDIDATE[0] + ':tools/verify/text_capture.cpp').decode()
    vocab = (HERE.parent / 'qwen4-35b-prefix-reserve-20261231/capture-test.cpp.in').read_text()
    views = (SHADOW['HERE'] / 'view-test.cpp.in').read_text()
    for old, new in [
        ('#include "q4t/model/model_owner.h"',
         '#include "q4t/model/model_owner.h"\n#include "src/model/vocab_storage.cuh"'),
        ('void Capture(', vocab + '\n' + views + '\nvoid Capture('),
        ('cfg.max_prefill = 512;', 'cfg.max_prefill = 4096;'),
        ('  CheckExperts(model);',
         '  ::CheckOrderedMix();\n  CheckVocab(model);\n'
         '  if (model.token_ws_bytes) throw std::runtime_error("multi-slot view enabled");\n'
         '  CheckExperts(model);'),
        ('    Capture(argv[1], argv[2]);',
         '    Capture(argv[1], argv[2]);\n    CheckGdnViews(argv[1]);'),
    ]:
        require(source.count(old) == 1, 'capture insertion point')
        source = source.replace(old, new)
    source = ('#include <cstring>\n#include "src/model/gdn_storage.cuh"\n'
              '#include "src/model/vocab_bits.cuh"\nvoid CheckOrderedMix();\n' + source)
    require(sha256(source.encode()).hexdigest() == HASHES['capture_source'],
            'expanded capture source')
    print('35B GDN view source, ordered dot products and prefill verified')


HASHES = {
    'binary': '201af3396fb90ad9601c9c014eb8d0a4b824d1543d4153d3f742a38d999d743e',
    'expanded': '98d9824bd1ff3d3feee8263f031f3031f6067ce1a6c8959e5976450456e34a91',
    'contracts': '63b90fb7fec4d9cb9676aa4327a456a9772d0ad7eb856ab52d314e6276c65185',
    'mix_source': 'bdbbf01ec3a1a8533519e73e1c459b72656dcb05f638d29b736412c011084d6a',
    'scan_source': 'f178bfd02acc665d09034df80be03da2b370c2cf5750aa97997f056fbd1c1bd7',
    'scan_program': 'b44f74a5eae9e0b56e4e1b345f55688d49cf929524dcfe9637d656bfd02a7c40',
    'reference_script': '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
    'driver': '9c0f0de2f0dfc0da115e646d9733de441704615f765e1be50efac0795a049958',
    'capture_source': '077942a58ba6230603111227e4d0c22206b27d42dd410a885a240f25edd491be',
}


def stage_command(tag, record, port):
    home = f'{ROOT}/kvstride/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-kvstride', 'kvstride-validation': 'full-kvstride',
              'kvstride-natural': 'natural-kvstride'}[tag]
    require(record['command'] == ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                                  f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                                  f'{ROOT}/{driver}.py', CANDIDATE[2], '--port', port],
            'stage driver or binary')


def diagnostics(previous):
    lease, port = CHECK.exclusive(NUMERIC, 900, [], previous)
    stage_command(NUMERIC, lease, port)
    samples = [json.loads(line) for line in
               (HERE / (NUMERIC + '-queries.jsonl')).read_bytes().splitlines()]
    obs = read(NUMERIC)
    STORE['numeric_processes'](read(NUMERIC + '-window'), samples, obs['processes'])
    require({k: obs[k] for k in HASHES} == HASHES, 'probe identities')
    base = RUN.read('numeric-burst')
    require(obs['mix_source'] == sha256((CONTROL / 'row-mix.cu.in').read_bytes()).hexdigest()
            and obs['hc'] == 'hc_comparison=pass lanes=54876160'
            and obs['gdn'] == dict(cases=36, output_values=339345408, state_values=18874368,
                                   mismatches=0, nonfinite=0), 'ordered tile or GDN')
    require(obs['storage'] == base['storage'] + base['storage'][:1]
            and obs['views'] == ['[35b] gdn_decode_views layers=16 front=134435072 '
                                 'slot=50725120 workspace=958726144']
            and obs['capture'] == base['capture'] + [
                'views=pass layers=30 words=754974720 raw=68565 projected=370560 '
                'capacity=16 logit_rows=24 vocab=248320'], 'device coverage')
    require((HERE / 'staging.txt').read_text().splitlines() == [
        'PASS canonical offsets, split checks, mutable tail, exact restore',
        'PASS 10 unpublished, mismatched, cancelled and failed writes'],
        'staged storage publication and restoration')
    require((HERE / 'target.txt').read_text().splitlines()[-1] ==
            '4 tests, 4 passed, 0 failed, 0 skipped', 'target storage cases')
    lines = obs['capture'][:-1]
    require(lines.pop(1) == 'projection=pass cases=24 outputs=7307776 offsets=4 guards=16',
            'aligned, scalar and tail outputs')
    CHECK.accuracy(dict(obs, capture=lines, storage=obs['storage'][:2]), base)
    require((HERE / 'contracts.txt').read_bytes() ==
            (CONTROL / 'contracts.txt').read_bytes(), '61 text cases')
    print('GDN views and state, split workspace, 45 captures, CPU and text pass')
    return lease['finished']['monotonic']


RULES = SHADOW['RULES']
check_views = SHADOW['check_views']


def check_writes(markers, rows, tag):
    targets = [r for r in rows if r['length'] == 204800]
    if tag == 'small':
        require(not markers and not targets, 'unexpected small write')
        return
    # The retrieval prompt has 11 more prefix rows. Each of ten layers
    # adds six aligned KV pages. No other range crosses a page boundary.
    prefix, delta = (204799, 10 * 6 * 4096) if tag == 'long' else (204788, 0)
    require(len(markers) == 1 and targets and
            targets[0]['actual_input'] == prefix + 1, 'validation write scope')
    early_transfer(targets[0], markers[0], total=4916412416 + delta)
    if tag == 'performance':
        require(len(targets) == 3 and all(
            row['cache'][-1]['event'] == 'restore' and
            row['cache'][-1]['source'] == 'shared' and
            row['cache'][-1]['prefix'] == prefix and
            row['cache'][-1]['error'] == 'none' for row in targets[1:]),
            'missing staged restore')


def five(before, after):
    from statistics import median
    tiers = [1024, 4096, 8192, 45056, 204800]
    result = RULES['decode_decision'](before, after, tiers)
    for n in tiers:
        def first(rows):
            sequence = [r['ttft'] for r in rows if r['length'] == n]
            return median(sequence) if n == 1024 else sequence[0]
        a, b = first(before), first(after)
        result['changes'][n]['first_reduction'] = 1 - b / a
        if b > a or (n == 204800 and b == a):
            result['misses'].append((n, 'uncached first token'))
    def save(rows):
        record = next(r['cache'][-1] for r in rows if r['length'] == 45056)
        require(record['event'] == 'save' and record['prefix'] == 45049,
                '44K prefix save')
        return record['ms']
    result['save_ms'] = [save(before), save(after)]
    if result['save_ms'][1] > 1911.2056:
        result['misses'].append((45056, '44K prefix save'))
    return json.loads(json.dumps(result, allow_nan=False))


def validation(previous, ids):
    manifest = RUN.OLD['read']('quality')
    servers = []
    for tag, tasks in [('small', manifest[:9]), ('long', manifest[9:]), ('performance', None)]:
        info, data = read(tag + '-modes'), read(tag)
        parent = RUN.read(tag)
        CHECK.ordinary('kvstride', data, info)
        check_views(info['views'], 15 if tasks is None else 0)
        require(CHECK.BASE['ARENA']['peak'](parent, data) <= 0 and all(
            parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity', 'runner',
                                           'evalscope')) and data['server_log_sha256'] !=
            parent['server_log_sha256'] and data['results_sha256'] != parent['results_sha256'],
            'validation conditions')
        before = RUN.http(tag, 'prefix-burst')
        after = PROGRAM.http(tag, 'kvstride')
        STORE['paired_ids'](before, after, ids, 15 if tasks is None else len(tasks))
        require([r['output_sha256'] for r in before] == [r['output_sha256'] for r in after],
                'validation outputs')
        if tasks is not None:
            require(RUN.OLD['quality'](before, tasks) == RUN.OLD['quality'](after, tasks)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        require(not info['layer_save'], 'unexpected layer writes')
        check_writes(info['early'], after, tag)
        servers.append((info['server_pid'], after))
    lease, port = CHECK.exclusive('kvstride-validation', 4800, servers, previous)
    stage_command('kvstride-validation', lease, port)
    require(read('small')['server']['argv'][5] == port and len({p for p, _ in servers}) == 3,
            'three validation servers')
    result = five(before, after)
    require(result == read('kvstride-validation-result'), 'five-tier HTTP decision')
    print('11 retrievals and 15 performance streams verified', result['misses'])
    cold_a, cold_b = (next(r for r in series if r['length'] == 204800)
                      for series in (before, after))
    saved = []
    for row in (cold_a, cold_b):
        event = row['cache'][-1]
        require(event['event'] == 'save' and event['prefix'] == 204788
                and event['disk_bytes'] == 6467239936, '200K cold save identity')
        saved.append(event['ms'])
    print('200K total save work ms (includes concurrent work)', saved)
    return result['misses'], lease['finished']['monotonic']


REFERENCE_PINS = {
    'qwen4-35b-prefix-burst-20261231/natural.json':
        '5d3f048b60405a8341efade4bc1b4f079461a1cf00db2b537c3baadb6410e4de',
    'qwen4-35b-staging-20261230/plain-server.json':
        'ec4f5a4271e17f3b9a38c8d7f4ef52ecdd31cd0ee110aa8ea90cc5589a5f7de2',
    'qwen4-35b-staging-20261230/plain-lease.json':
        '62f0ba05c33a751bbe77c1df35b80239434bc42079a6c72a32166ce59ddbbcb0',
    'qwen4-35b-staging-20261230/plain.json':
        'ae5ffe624040d6d5aa60242552742f5661828d22e9ba219827a1234b90a86620',
    'qwen4-35b-quad-20261230/natural.json':
        'cff1ddf1aad6f25ccc0934f48c31c523ebdcc323230ace6b0484a2b8d4ff849e',
    'qwen4-35b-perf-20261229/quality.json':
        '78a3cd59aac97156b4a7e538322573c165c4bde76f86d18859476c693705e555',
}


def check_references(read_bytes):
    for name, digest in REFERENCE_PINS.items():
        require(sha256(read_bytes(name)).hexdigest() == digest, name)


def natural_gains(before, after):
    misses = []
    for n in ('1024', '4096', '16384'):
        a, b = before[n], after[n]
        if b['first_s'] > a['first_s']:
            misses.append([n, 'first token'])
        if b['elapsed_s'] >= a['elapsed_s']:
            misses.append([n, 'total'])
        if b['decode_tps'] <= a['decode_tps']:
            misses.append([n, 'decode'])
    return misses


STAGING = SHADOW['STAGING']
PRIOR = SHADOW['PRIOR']


def natural(previous, ids):
    before, after = RUN.read('natural'), read('natural')
    info = read('natural-modes')
    lease, port = CHECK.exclusive('kvstride-natural', 900, [], previous)
    stage_command('kvstride-natural', lease, port)
    window = read('kvstride-natural-window')
    samples = [json.loads(line) for line in (HERE / 'kvstride-natural-queries.jsonl').read_bytes().splitlines()]
    CHECK.GDN['ordered_pids'](samples, window[0]['monotonic'], window[1]['monotonic'],
                              [info['server_pid']])
    CHECK.BASE['natural_window'](after['rows'], window)
    # The older transcript pins the prompt bytes. Do not use its speculative
    # speeds. The plain run is separately checked against the same inputs.
    RUN.PROGRAM['expert'] = PRIOR['CANDIDATE'][2]
    RUN.reference_report(before)
    PROGRAM.PROGRAM['expert'] = CANDIDATE[2]
    PROGRAM.reference_report(after)
    STAGING['HC']['same_responses'](before['rows'], after['rows'])
    STAGING['plain']()
    plain = STAGING['RUN'].read('plain')
    matched = STAGING['plain_summary'](plain, after)
    server = after['server']
    require(CHECK.BASE['ARENA']['peak'](before['server'], server) <= 0
            and info['source'] == CANDIDATE[0] and info['workspace'] == CANDIDATE[1]
            and info['lines'] == read('cold-kvstride-modes')['lines']
            and sorted(info['projections']) == sorted(CHECK.BASE['ARENA']['PROJECTIONS'])
            and info['storage'] == [CHECK.PRIOR['STORAGE'] + '1'] and not info['preallocated']
            and info['server_log_sha256'] == server['server_log']
            and re.fullmatch('[0-9a-f]{64}', info['server_log_sha256'])
            and not info['early'] and info['views'] == [
                '[35b] gdn_decode_views layers=16 front=134435072 '
                'slot=50725120 workspace=958726144'] * 15
            and not info['layer_save'],
            'natural mode, process or peak')
    PRIOR['natural_cache'](before, ids)
    PRIOR['natural_cache'](after, ids)
    misses = natural_gains(before['q4t'], after['q4t'])
    print('natural medians vs strict', misses or 'pass', 'vs non-speculative vLLM', matched)
    return misses, lease['finished']['monotonic']


def verify():
    observed = {p.name for p in HERE.iterdir() if p.name not in
                {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}}
    require(observed == set(PINS), 'evidence scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    SHADOW['check_control'](lambda name: (CONTROL / name).read_bytes())
    check_references(lambda name: (HERE.parent / name).read_bytes())
    SHADOW['check_layout']()
    SHADOW['XOR']['check_order']()
    previous, seen, misses = 0, set(), []
    for kind in ['deep','pilot','cold']:
        require(not misses, 'continued after a failed pilot')
        previous, misses = pilot(kind, previous, seen)
    require(not misses, 'pilot decision')
    previous = diagnostics(previous)
    misses, previous = validation(previous, seen)
    require(not misses, 'five-tier protection')
    misses, previous = natural(previous, seen)
    require(not misses, 'natural prompts')
    # A subsequent error-path fix only enters the 200K cold shared save.
    # Keep the original samples and exercise a new cold write and both hits.
    _, misses = pilot('deep', previous, seen, 'kvstream')
    require(not misses, 'readback regression')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
