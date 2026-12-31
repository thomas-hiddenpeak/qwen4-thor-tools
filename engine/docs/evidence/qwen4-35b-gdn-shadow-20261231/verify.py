"""Audit ordered 35B reversible GDN inputs in ordinary mode."""

from hashlib import sha256
import json
from pathlib import Path
import math
from statistics import median
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
STORAGE = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-store-20261231/verify.py'))
XOR = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-xor-20261231/verify.py'))
CHECK, TILES, B, Q = (STORAGE[k] for k in ('CHECK', 'TILES', 'B', 'Q'))
require = CHECK.require
BASE = '9b12f8a801e02fad7b6012ffe7065608247c2536'
CANDIDATE = ('9ff038434dd744683182f2db5104251ceacead67',
             '5e5d76ecb834bc8f4da915539b4625b12ab68a07',
             '7b805ca1d23af83b6041357d55ac6ea659e6165c43e3acd030b6a2a2e89a8265')
FILES = {
    'include/q4t/model/decoder_layer.h':
        '2f42b44002b2eaab146b0c9f69637fe597c8f14697fe79436c158135108552eb',
    'include/q4t/model/linear_attention.h':
        'd48390aa29ca97f9bd3f6601a48e34a44a4d29fcd49dd197689d2240fcfc3890',
    'include/q4t/model/model.h':
        '3c7793daebbeb50724a1904da609a335fc653f4f99f611388ca4f215af71f57a',
    'src/model/decoder_layer.cu':
        'b8d452f01c53ff36427fa5758064f9bc858d7dc819ecd766f3e99ad5965ba75b',
    'src/model/gdn_storage.cuh':
        '065ff9514f36e2aaab07c1ad246b58034deb703dbd47e8beef53d5ca9bad8341',
    'src/model/gdn_storage_impl.cuh':
        'abe3d61829bddafb0b0246e41030d019652b0ce24f3ce6e0f4e3a1da11805e9e',
    'src/model/linear_attention.cu':
        'e9ebc3a4fbb1226ed993a1d779eee7bff655a970e4610988a8df1039aef909ef',
    'src/model/model.cu':
        '60a016322bcb76fbf04f15c867fe703f1579781aae93f05f0264eae617335514',
    'src/model/ordered_projection.cu':
        '152b03864b54de0872e769126c260fc0cf919323521c5463308a85a515dc9efb',
    'src/model/vocab_bits.cuh':
        '55c3782ed66ef9e48afa53547e43ef1819e635f50b7b42df9aaa1fd8295d85a7',
    'src/server/chat_embeddings.cpp':
        'be73b75e6cafe5561ca7c01b5daa0e9b2e1ca3acc68aa8752d3e1e5eb118043d',
    'src/server/chat_scheduler.cpp':
        'fa100a1c6bd745aa7dec9bd1780b8124b2b341fed25f72e96acb4cc4b0d6840a',
    'tools/verify/text_capture.cpp':
        'b4872a66ff5f876ed67cefcf354ef328e25b70ee426e19ca189643f425d886eb',
}


HASHES = {
    'binary': 'fefa2e3d310816ba729d877d1f29c94a9c8f1c7684e2756138d371d77783507b',
    'expanded': '1e108558189b49a1ef9439bbdcb59593a63059895701c31c2ff096150d93eca2',
    'contracts': '8da95e85925c69913fa99bd50ccd808d2c2610d5197c792e3c8ebc3b54a0cfe5',
    'mix_source': 'bdbbf01ec3a1a8533519e73e1c459b72656dcb05f638d29b736412c011084d6a',
    'scan_source': 'f178bfd02acc665d09034df80be03da2b370c2cf5750aa97997f056fbd1c1bd7',
    'scan_program': 'e0b1a6e68ee63605339289ebec9d898724979c8714c24eeec233ec11885efca0',
    'reference_script': '708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
    'driver': 'e2f80456127f612bfbad9fb4aba1ab355f6c3c3e603d4fb8fc99ef222dd1144c',
    'capture_source': '077942a58ba6230603111227e4d0c22206b27d42dd410a885a240f25edd491be',
}

PINS = {
    'cold-gdnshadow-lease.json': 'f095f8146aba4ba430a9a0fe3679526b471b0c56cbdb1c87494b3e94524743d8',
    'cold-gdnshadow-modes.json': '0b80bb6d34d2f98b74a96aa874bdf17f12193c57ad555dc012e72fe3c6caa7dc',
    'cold-gdnshadow-queries.jsonl': '1f42c2643325299c31e8bf1ee539d6dc52ba08f944989f5665cbbf0fe7a01cbf',
    'cold-gdnshadow-result.json': '75c0bf059f0102be1f12f8e70624fbf9d8d3a5faff120358c17e69d3ed1cf037',
    'cold-gdnshadow-window.json': 'e76ee816b951f97ab2a95831ca06c50339c4f3bbcaa740361b8d33442962697a',
    'cold-gdnshadow.json': '1f1b4572a6da9ed84f95219531ba11945e5e51c05cdf304876ee24fe01be5ec2',
    'contracts.txt': '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04',
    'gdnshadow-validation-lease.json': 'bc5884abee65fc9b21368c17c4eb3532e141e1c65565c584a3b131adcdf156f3',
    'gdnshadow-validation-queries.jsonl': '8561ff70961842478ac96922378e706ccf5b369bfc837e74969fe903364562ad',
    'gdnshadow-validation-result.json': 'ed3427a0ab1d6e15251639429ef2a4977ad6ee28413c370a2a2c6be68c86abf4',
    'gdnshadow-validation-window.json': '91b474434654dc76bb8a779a86dd8a614176b1af85c29dfce1752040a38fdb8d',
    'long-modes.json': '8d41b6868253964435c63994f3ca1cb183675c035a8d641a9cf23f524e3d48d3',
    'long.json': 'e1cf301454b9625e2f51a29f6be65e58de47ab5528c28200e54d830278cc13e1',
    'numeric-gdnshadow-lease.json': '7643fbaf32efd3bccecd781381d727f1b9a06be917d9c9fcd88ce30fc6e02234',
    'numeric-gdnshadow-queries.jsonl': '80de89cd0a9a427fa6f0985cff2259ddd109ad64821603b786685b9d44416e9f',
    'numeric-gdnshadow-window.json': 'a09b8f3a5511f903ca125b5757c1b7fd7bba96ae858b81629f359f1985a4ffe7',
    'numeric-gdnshadow.json': '7f5fdb08a6358b9b9043ecd76ecdc3424f5bda9a848d8ebfbd708173b8bd1b6d',
    'performance-modes.json': '576a78070827eef7ea0fe31f1696de011f4dad7111139ceee469eccf68fe344d',
    'performance.json': 'afe7ffc165b905c72bc68e9f5a89df4a88a7a64f3dbb5f64fffe65ac0876cc0a',
    'pilot-gdnshadow-lease.json': '50314f4983b81cd063717684f6dbd818d9bf9d8f8e736441bca1c82a767f9d77',
    'pilot-gdnshadow-modes.json': '284a2f251885b86522ea113de91fa49ec5acc8566a23ae5ad2d22462ea8e6801',
    'pilot-gdnshadow-queries.jsonl': 'b590a8adf5403ffe1f56a34c4b5e67839e8c1515e490fba123d4067fb6bd779d',
    'pilot-gdnshadow-result.json': '05728ecc8a7ece2cdea61b50f550d31edc6d515d70accfd4222c1d38a295c503',
    'pilot-gdnshadow-window.json': '71655e8ead12f1118f5b531fe20455f241401064e0dddbb0b5fa4598d7cb6f7e',
    'pilot-gdnshadow.json': '166826b085a584550b6ae39c07f26e0a23734cb411532da1385ae19edf521bd9',
    'small-modes.json': '1f993cb960cddff537a1a5d4138a9f4ac4dca0064818a3b835ee8558803510e3',
    'small.json': '39f754a22735b89d4f0d380273bfc166c8acc55aa32a851a5e4d24feee3b719d',
    'view-test.cpp.in': 'c2cc4f00d513a1df1dbe97a23da81a13f2b665bafaa2afef9e4f43051f348425',
}


CONTROL_PINS = {
    'cold-burst-modes.json':
        '61a99b0349c222583f16b26ea3ac88885891807f2313d028a433fe9660e1c088',
    'cold-burst.json':
        '45ea7319a9f4394cd95486b1ad56c88fab68ba0b43460c0115f382c2374e1bbf',
    'contracts.txt':
        '506d839147cdb6aa52c9323b4ed1bb9cc78f4b6320d5eeef3a267b496b5d6b04',
    'long.json':
        '1a5f3ab4059527decccfd8832b097d87467ab4933449ccc6d8f9d683827ff13e',
    'numeric-burst.json':
        '642541ec913d5e0f33fa30320b38d4f487990af2ca75f324f846b59fa3852198',
    'performance.json':
        'a154b41a2c547c4346f61e9d05c925516f08acaa8b084c21bbfa4f481fbb10e8',
    'pilot-burst-modes.json':
        'a58d2ba705f21d11612353479b04ab6878f6c9488411a29e23920c5fd6df46a9',
    'pilot-burst.json':
        'b92a737ab8c1db93b61572722fc6eeee5f6ecb54d07de46f2aa1ff278ceb4d4b',
    'row-mix.cu.in':
        'bdbbf01ec3a1a8533519e73e1c459b72656dcb05f638d29b736412c011084d6a',
    'small.json':
        '68373deda4a80fd496efd7759e4281fe74c79f4f702d730c64a4b568f6ba707c',
}
PRIOR = Q['PRIOR']
STORE, CONTROL = PRIOR['STORE'], Q['CONTROL']
ROOT, RULES, STAGING = TILES['ROOT'], TILES['RULES'], PRIOR['STAGING']
RUN = PRIOR['PROGRAM']
PROGRAM = STAGING['HC']['rules']()
PROGRAM.HERE = HERE
PROGRAM.OLD['RUNNER'] = RUN.OLD['RUNNER']
PROGRAM.PROGRAM['gdnshadow'] = CANDIDATE[2]
PROGRAM.WORKSPACE['gdnshadow'] = CANDIDATE[1]
CHECK.HERE = HERE
CHECK.PROGRAMS.update(burst=PRIOR['CANDIDATE'], gdnshadow=CANDIDATE)
NUMERIC = 'numeric-gdnshadow'


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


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
    require(n in (1024, 4096, 45056), 'unexpected pilot tier')
    misses = []
    if first(actual) > first(control):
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


def pilot(kind, tiers, seconds, previous, seen):
    original, tag = kind + '-burst', kind + '-gdnshadow'
    base, parent = RUN.read(original), RUN.read(original + '-modes')
    data, info = read(tag), read(tag + '-modes')
    for version, record, modes in [('burst', base, parent), ('gdnshadow', data, info)]:
        CHECK.ordinary(version, record, modes)
        require(not modes['layer_save'] and 'gdn_storage' not in modes, 'stored weights')
        Q['cache_window'](record['rows'])
        TILES['check_streams'](record['rows'])
        CHECK.RUN.OLD['cleanup'](record)
    check_views(info['views'], 3 * len(tiers))
    STORE['paired_ids'](base['rows'], data['rows'], seen, 3 * len(tiers))
    TILES['check_plan'](data, base, kind == 'cold')
    require(B['ARENA']['peak'](base, data) <= 0 and
            data['reservation'][-1]['plan_sha256'] == base['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    rec, port = CHECK.exclusive(tag, seconds, [(info['server_pid'], data['rows'])], previous)
    expected = TILES['pilot_command'](tag)
    expected[-2] = f'{ROOT}/burst/.q4t-work/{original}/http/results.json'
    argv = base['server']['argv'].copy()
    argv[5] = port
    require(rec['command'] == [*expected, port] and
            data['server'] == dict(base['server'], argv=argv), 'ordinary command')
    result = decide(base['rows'], data['rows'], tiers)
    require(result == read(tag + '-result') and all(not item['misses'] for item in result.values()),
            'HTTP decision')
    print('ordinary GDN views', kind, 'pass')
    return rec['finished']['monotonic']


SLOT = 256 + (65536 + 32768) * 516
FRONT, TOTAL = 134435072, 1783234560


def capacity(workspace, prefix, slot=SLOT):
    require(0 <= prefix <= workspace and prefix % 256 == 0 and
            slot == 256 + (8192 + 4096) * 2048 // 256 * (4 + 384 + 128),
            'workspace or group size')
    return min(30, (workspace - prefix) // slot)


def check_views(markers, count):
    n = capacity(TOTAL, FRONT)
    line = f'[35b] gdn_decode_views layers={n} front={FRONT} slot={SLOT} workspace={TOTAL}'
    require(markers == [line] * count and n == 30, 'incomplete or stale GDN views')


def simulate(steps, slots=30):
    """Expected live layer count under the single-token borrowing rule."""
    ready, previous = 0, None
    result = []
    for ordinary, stream, success in steps:
        if not ordinary or not success or stream != previous:
            ready = 0
        if ordinary and success:
            ready = min(slots, ready + 1)
        previous = stream
        result.append(ready)
    return result


def check_layout(stride=256, order=tuple(range(8)), bits=4):
    require(order == tuple(range(8)), 'ordered channel recurrence')
    # Each group is 32 output rows at eight adjacent input channels.
    for groups in (65536, 32768):
        for block in range(groups // 8):
            base = block * 8
            start_row, pack = divmod(base, stride)
            require(pack + 8 <= 256 and start_row * 256 + pack == base,
                    'transpose address')
        require((groups - 1) * 32 + 31 < groups * 32, 'raw tail')
    require(bits == 4, 'exponent range')
    # Exhaust both halves of a packed word. The fourth pair occupies
    # three disjoint nibble fields in the first three pairs.
    mask = 0x87ff87ff
    for v in range(65536):
        lo = (v >> 7) & 255
        other = v ^ 0x807f
        raw = v | (other << 16)
        for start in (lo, max(0, lo - 15)):
            base = start * 0x00800080
            d = raw - base
            require(d & ~mask == 0 and base < 0x80000000, 'exponent carry')
            x = d | ((d << 11) & 0x78007800)
            y = d | ((d << 7) & 0x78007800)
            z = d | ((d << 3) & 0x38003800) | ((d >> 1) & 0x40004000)
            fourth = ((x >> 11) & 0x000f000f) | ((y >> 7) & 0x00f000f0)
            fourth |= ((z >> 3) & 0x07000700) | ((z << 1) & 0x80008000)
            require([base + (word & mask) for word in (x, y, z)] + [base + fourth]
                    == [raw] * 4, 'BF16 round trip')
    # XOR slot ownership retains the original left and right operands.
    owners = [[j ^ (lane >> 2) for j in range(8)] for lane in range(32)]
    for width in (4, 2, 1):
        for lane in range(32):
            peer = lane ^ (4 * width)
            require(owners[lane][:width] == owners[peer][width:2*width],
                    'prefill column mismatch')
    require([o[0] for o in owners] == [i // 4 for i in range(32)], 'final columns')


def check_sources(engine):
    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(git('rev-parse', CANDIDATE[0] + '^').decode().strip() == BASE,
            'unexpected source parent')
    changed = git('diff', '--name-only', BASE, CANDIDATE[0], *domain)
    require(changed.decode().splitlines() == sorted(FILES), 'changed domain')
    for file, digest in FILES.items():
        require(sha256(git('show', CANDIDATE[0] + ':' + file)).hexdigest() == digest, file)

    def scan(rev):
        data = git('show', rev + ':src/model/linear_attention.cu')
        start = data.index(b'// Lane L keeps column j')
        return data[start:data.index(b'// ---- Chunked tensor-core', start)]

    def codec(rev):
        data = git('show', rev + ':src/model/gdn_storage_impl.cuh')
        return data[data.index(b'__device__ __forceinline__ void Accumulate'):
                    data.index(b'\n}', data.index(b'__global__ void Input')) + 2]

    require(scan(XOR['CANDIDATE'][0]) == scan(CANDIDATE[0]), 'XOR scan')
    stored = STORAGE['CANDIDATE'][0]
    require(codec(stored).replace(b'kOtherGroups', b'kZGroups') ==
            codec(CANDIDATE[0]), 'input loop')
    require(git('show', stored + ':src/model/vocab_bits.cuh') ==
            git('show', CANDIDATE[0] + ':src/model/vocab_bits.cuh'), 'codec')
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
    views = (HERE / 'view-test.cpp.in').read_text()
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


def stage_command(tag, record, port):
    home = f'{ROOT}/gdnshadow/.q4t-work/{tag}/isolated-home'
    driver = {NUMERIC: 'verify-gdnshadow', 'gdnshadow-validation': 'full-gdnshadow',
              'gdnshadow-natural': 'natural-gdnshadow'}[tag]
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
    lines = obs['capture'][:-1]
    require(lines.pop(1) == 'projection=pass cases=24 outputs=7307776 offsets=4 guards=16',
            'aligned, scalar and tail outputs')
    CHECK.accuracy(dict(obs, capture=lines, storage=obs['storage'][:2]), base)
    require((HERE / 'contracts.txt').read_bytes() ==
            (CONTROL / 'contracts.txt').read_bytes(), '61 text cases')
    print('GDN views and state, split workspace, 45 captures, CPU and text pass')
    return lease['finished']['monotonic']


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
        if b > a:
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
        CHECK.ordinary('gdnshadow', data, info)
        check_views(info['views'], 15 if tasks is None else 0)
        require(CHECK.BASE['ARENA']['peak'](parent, data) <= 0 and all(
            parent[k] == data[k] for k in ('exit', 'build_cache', 'plan', 'capacity', 'runner',
                                           'evalscope')) and data['server_log_sha256'] !=
            parent['server_log_sha256'] and data['results_sha256'] != parent['results_sha256'],
            'validation conditions')
        before = RUN.http(tag, 'prefix-burst')
        after = PROGRAM.http(tag, 'gdnshadow')
        STORE['paired_ids'](before, after, ids, 15 if tasks is None else len(tasks))
        require([r['output_sha256'] for r in before] == [r['output_sha256'] for r in after],
                'validation outputs')
        if tasks is not None:
            require(RUN.OLD['quality'](before, tasks) == RUN.OLD['quality'](after, tasks)
                    and [r['id'] for r in before] == [r['id'] for r in after], 'retrieval')
        require(not info['layer_save'], 'unexpected layer writes')
        servers.append((info['server_pid'], after))
    lease, port = CHECK.exclusive('gdnshadow-validation', 4800, servers, previous)
    stage_command('gdnshadow-validation', lease, port)
    require(read('small')['server']['argv'][5] == port and len({p for p, _ in servers}) == 3,
            'three validation servers')
    result = five(before, after)
    require(result == read('gdnshadow-validation-result'), 'five-tier HTTP decision')
    print('11 retrievals and 15 performance streams verified', result['misses'])
    cold_a, cold_b = (next(r for r in series if r['length'] == 204800)
                      for series in (before, after))
    saved = []
    for row in (cold_a, cold_b):
        event = row['cache'][-1]
        require(event['event'] == 'save' and event['prefix'] == 204788
                and event['disk_bytes'] == 6467239936, '200K cold save identity')
        saved.append(event['ms'])
    delta = saved[1] - saved[0]
    first = (cold_b['ttft'] - cold_a['ttft']) * 1000
    require(saved == [14914.053, 21171.574] and
            round(first, 3) == 3432.980 and round(first - delta, 3) == -2824.541,
            '200K first-token partition')
    print('200K first-token delta ms, save, remainder', first, delta, first - delta)
    return result['misses'], lease['finished']['monotonic']


def check_control(read_bytes):
    for name, digest in CONTROL_PINS.items():
        require(sha256(read_bytes(name)).hexdigest() == digest, name)


def verify():
    observed = {p.name for p in HERE.iterdir() if p.name not in
                {'verify.py', 'README.md', 'SHA256SUMS', 'change-validation.json', '__pycache__'}}
    require(observed == set(PINS), 'evidence scope')
    for name, digest in PINS.items():
        require(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    check_control(lambda name: (CONTROL / name).read_bytes())
    check_layout()
    XOR['check_order']()
    seen = set()
    previous = pilot('pilot', [1024, 4096], 520, 0, seen)
    previous = pilot('cold', [45056], 320, previous, seen)
    previous = diagnostics(previous)
    misses, previous = validation(previous, seen)
    require(misses == [[204800, 'first total'], [204800, 'uncached first token']],
            'unexpected decision')
    print('NO_GO ordinary GDN views at 200K, no new natural-input claim')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
