"""Audit the ordinary 35B GDN prefill and storage trial on Thor."""

from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
STORAGE = runpy.run_path(str(HERE.parent / 'qwen4-35b-gdn-store-20261231/verify.py'))
CHECK, TILES, B, Q = (STORAGE[k] for k in ('CHECK', 'TILES', 'B', 'Q'))
require = CHECK.require
BASE = '33a57d851a3a682da5cd452dfb708f3b958d6431'
CANDIDATE = ('da5e310f74c3f3f610efb36928b0a2114aa29b64',
             '5c3fa55ad370227ef031714fdc77a129951158db',
             'da3565429604d3cb6aa3f1530c7be6ef2cf9a149aafa3442ba1621f20ea04e1c')
PARENT_EXE = '267fc0eb1560c33b8b1a3657949ee814d08681eb4112f051cd7e023c967ca63b'
SCAN_FILE = 'src/model/linear_attention.cu'
SCAN_SHA = 'cc5296bab495249bb01cc61a3136c3aee6267961b4a4ae0ae11ff447c32603f1'
PINS = {
    'pilot-gdnscan-lease.json': '1de22f5fc3f0cfd7c3e4dd2b743982da7c2c3419d8152adfc216954c4c0d4f8a',
    'pilot-gdnscan-modes.json': '09c59df0b8cd40907a6263adb7db32fe6b9c3fb05cc45dfe7ca3805d8b4b7e1c',
    'pilot-gdnscan-queries.jsonl': '52b29701134d2647cbc3b5510bf26f205e6bcf0314062f89c57e140c9867bd9b',
    'pilot-gdnscan-window.json': '741b054c7692efdb4f31556d37189889791b9292e82842c673829ed6a4bdc75a',
    'pilot-gdnscan.json': '084839b3b9d66bde9c80490dc68f84d5ca6443a5b393f8685cc1396e245a6312',
    'scan.json': '76707895ea632bb371e9e8cb2cc55587b55e01d96b33bd4c484fb623cf9cba5f',
    'pilot-burst.json': Q['PINS']['pilot-burst.json'],
    'pilot-burst-modes.json': Q['PINS']['pilot-burst-modes.json'],
}
EXPECTED = [['uncached first token'], []]


def check_sources(engine):
    STORAGE['check_sources'](engine)

    def git(*args):
        return subprocess.check_output(['git', '-C', engine, *args])

    domain = ['--', 'src', 'include', 'CMakeLists.txt', 'cmake', 'tools/verify']
    require(not git('diff', '--name-only', STORAGE['BASE'], BASE, *domain),
            'changed parent runtime')
    changed = git('diff', '--name-only', STORAGE['CANDIDATE'][0], CANDIDATE[0], *domain)
    require(changed.decode().splitlines() == [SCAN_FILE] and sha256(
        git('show', CANDIDATE[0] + ':' + SCAN_FILE)).hexdigest() == SCAN_SHA, 'scan source')
    print('GDN recurrence and storage sources match')


def scan_summary(sass):
    """Count the body of the recurrence. Ignore operand scheduling bits."""
    lines = re.split(r'Function\s*:\s*[^\n]*Gdn35PrefillScan[^\n]*\n', sass)
    require(len(lines) == 2, 'missing or duplicate scan')
    section = lines[1].split('Function :')[0]
    inst = {}
    for addr, op in re.findall(r'/\*([0-9a-f]+)\*/\s+([^;/\n]+?)\s*;', section):
        pc = int(addr, 16)
        require(pc not in inst, 'repeated instruction')
        inst[pc] = ' '.join(op.split())
    edges = []
    for end, op in inst.items():
        match = re.search(r'\bBRA(?:[.]\w+)*\s+.*?(0x[0-9a-f]+)$', op)
        if match and int(match[1], 16) < end:
            edges.append((int(match[1], 16), end))
    require(len(edges) == 1, 'expected one recurrence loop')
    begin, end = edges[0]
    require(all(addr in inst for addr in range(begin, end + 1, 16)), 'scan gap')
    body = [inst[pc] for pc in range(begin, end + 1, 16)]
    ops = [s.split()[int(s.startswith('@'))] for s in body]
    return dict(loop_begin=begin, loop_end=end, instructions=len(ops),
                counts={k: ops.count(k) for k in sorted(set(ops))},
                digest=sha256('\n'.join(body).encode()).hexdigest())


def disassemble(path):
    def dump(*args):
        return subprocess.check_output(['cuobjdump', *args, path], text=True,
                                       stderr=subprocess.PIPE)

    names = [row.split()[-1] for row in dump('-symbols').splitlines()
             if 'STO_ENTRY' in row and 'Gdn35PrefillScan' in row]
    require(len(names) == 1, 'GDN scan symbol')
    return scan_summary(dump('-sass', '-fun', names[0]))


def read(tag):
    return json.loads((HERE / (tag + '.json')).read_bytes())


def check_assembly(folder):
    records = read('scan')
    programs = {'gdn-scan-parent': PARENT_EXE,
                'gdnstore-program': STORAGE['CANDIDATE'][2], 'gdnscan-program': CANDIDATE[2]}
    require(records.keys() == programs.keys(), 'unexpected program set')
    for tag, digest in programs.items():
        record = records[tag]
        require(record['binary'] == digest and sum(record['counts'].values()) ==
                record['instructions'] == 1 + (record['loop_end'] - record['loop_begin']) // 16,
                'scan record')
        if folder is not None:
            binary = folder / tag / 'q4t'
            require(sha256(binary.read_bytes()).hexdigest() == digest, 'program identity')
            require(dict(disassemble(binary), binary=digest) == record, 'scan disassembly')
    before, prior, after = [records[k] for k in programs]
    require(before['digest'] == prior['digest']
            and before['instructions'] == 267 and after['instructions'] == 268
            and before['counts']['FFMA'] == 104 and after['counts']['FFMA'] == 97
            and before['counts']['FMUL'] == 40 and after['counts']['FMUL'] == 33,
            'static recurrence counts')
    print('static scan counts', [records[t]['instructions'] for t in programs])


def verify():
    stage, tag = 'gdnscan', 'pilot-gdnscan'
    control = Q['CONTROL']
    CHECK.HERE = HERE
    CHECK.PROGRAMS.update(burst=Q['PROGRAMS']['burst'], gdnscan=CANDIDATE)
    CHECK.scope(HERE, [tag], ['scan.json'])
    for name, digest in PINS.items():
        folder = control if name.startswith('pilot-burst') else HERE
        require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    parent = json.loads((control / 'pilot-burst.json').read_bytes())
    meta = json.loads((control / 'pilot-burst-modes.json').read_bytes())
    data, modes = read(tag), read(tag + '-modes')
    require('gdn_storage' not in meta, 'control storage')
    layout = STORAGE['read']('layout')
    require(sha256((STORAGE['HERE'] / 'layout.json').read_bytes()).hexdigest()
            == STORAGE['PINS']['layout.json'], 'prior layout')
    saved = STORAGE['layout'](layout, modes['gdn_storage'])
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
    result = STORAGE['decide'](parent['rows'], rows, [1024, 4096])
    misses = [v['misses'] for v in result.values()]
    require(result == read(tag + '-result') and misses == EXPECTED, 'HTTP decision')
    print('ordinary GDN recurrence pilot', misses, 'logical bytes saved', saved)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources', type=Path, metavar='ENGINE_ROOT')
    parser.add_argument('--programs', type=Path)
    args = parser.parse_args()
    verify()
    if args.check_sources:
        check_sources(args.check_sources)
    check_assembly(args.programs)
