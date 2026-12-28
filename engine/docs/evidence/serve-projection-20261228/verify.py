"""Replay Responses input page contracts with the existing six SDK transports."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys

HERE = Path(__file__).resolve().parent


def cases():
    limit = '🌱' * 64
    media = [dict(type='input_image', image_url='YQ=='),
             dict(type='input_file', file_data='Yg==', filename=None, file_url=None)]
    call = dict(type='function_call', name='lookup', arguments='invalid model text')
    result = dict(type='function_call_output', output=media)
    search = dict(type='tool_search_call', arguments={'call_id': ''})
    found = dict(type='tool_search_output', tools=[])
    shell = dict(type='shell_call', environment=None,
                 action=dict(commands=['pwd'], max_output_length=None, timeout_ms=None))
    screen = dict(type='computer_call_output', output=dict(type='computer_screenshot'))
    computer = dict(type='computer_call', pending_safety_checks=[], action=dict(type='screenshot'))
    samples = [
        call, result, dict(type='custom_tool_call', name='task', input='{}'),
        dict(type='custom_tool_call_output', output='{"call_id":""}'),
        shell, dict(type='shell_call_output', max_output_length=None,
                    output=[dict(stdout='', stderr='', outcome=dict(type='exit', exit_code=0))]),
        dict(type='local_shell_call', action=dict(type='exec', command=['pwd'], env={})),
        dict(type='local_shell_call_output', output='ok'),
        dict(type='apply_patch_call', operation=dict(type='delete_file', path='example')),
        dict(type='apply_patch_call_output', output=None),
        dict(search, execution='client'), dict(found, execution='client'),
        dict(type='program', code='pass', fingerprint='stored'),
        dict(type='program_output', result='done'),
    ]
    for beta in (False, True):
        def page(name, item, verdict='valid', *, save=False, after='cursor', multi=False):
            row = dict(item, id=name)
            if row['type'] != 'program':
                row['status'] = 'completed'
            data = [row] if save else [dict(id='first', type='compaction', encrypted_content='opaque'), row]
            wire = dict(object='list', data=data, first_id=data[0]['id'], last_id=name, has_more=True)
            return dict(name=('beta/' if beta else '')+name, id='resp_items', code=200, raw=json.dumps(wire),
                        verdict=verdict, beta=beta, multi=multi, save=save, after=after,
                        query=dict(limit=10, order='asc', include=[]))

        yield page('cursor', dict(call, call_id='start'), save=True, after=None)
        for item in samples:
            kind = item['type']
            yield page(kind, dict(item, call_id=limit))
            yield page(kind+'-long', dict(item, call_id=limit+'a'), 'missed')
            # Local shell outputs already rejected empty IDs before this change.
            yield page(kind+'-empty', dict(item, call_id=''),
                       'reject' if kind == 'local_shell_call_output' else 'missed')
        for item in (search, found):
            kind = item['type']
            yield page(kind+'-server', dict(item, execution='server', call_id=None))
            yield page(kind+'-wrong', dict(item, execution='server', call_id='x'), 'missed')
            yield page(kind+'-null', dict(item, execution='client', call_id=None), 'missed')
        for item in (computer, screen):
            kind = item['type']
            yield page(kind, dict(item, call_id='x_'*64))
            yield page(kind+'-path', dict(item, call_id='a/b'), 'missed')
            yield page(kind+'-long', dict(item, call_id='x'*129), 'missed')
        child = dict(result, call_id='child')
        for name, value, expected in [('parent', limit, 'valid'), ('parent-long', limit+'a', 'missed'),
                                      ('parent-empty', '', 'missed')]:
            yield page(name, dict(child, caller=dict(type='program', caller_id=value)), expected, multi=True)
        yield page('implicit', result)
        yield page('null', dict(result, call_id=None), 'reject')
        yield page('absent', call, 'reject')
        yield page('split-call', dict(call, call_id=limit), save=True)
        yield page('split-conflict', dict(result, call_id=limit+'a'), 'missed', after='split-call')
        yield page('split-result', dict(result, call_id=limit), after='split-call')


def replay(root, name, capture=None):
    probe = runpy.run_path(str(root/'docs/evidence/serve-agent-page-arguments-20261222/replay.py'))
    rows = list(cases())
    if capture:
        sdk, source, output = capture
        data = probe['collect'](root, sdk, source, rows)
    else:
        data = json.loads(gzip.decompress((HERE/(name+'.json.gz')).read_bytes()))
    # The old helper accepted only the specific malformed pages marked missed.
    for row in rows:
        row['ok'] = row['verdict'] == 'valid' or (name == 'before' and row['verdict'] == 'missed')
    counts = probe['check'](rows, data, before=False)
    assert counts == Counter('valid' if row['ok'] else 'rejected' for row in rows for _ in range(18))
    if capture:
        with output.open('xb') as dst:
            dst.write(gzip.compress(json.dumps(data, sort_keys=True).encode(), mtime=0))


def verify():
    root = HERE.parents[2]
    packages = json.loads((HERE/'packages.json').read_bytes())
    for workflow in ('change-checks.yml', 'host-checks.yml'):
        text = (root/'.github/workflows'/workflow).read_text()
        assert re.findall(r'repository: thomas-hiddenpeak/qwen4-thor-tools\s+ref: ([0-9a-f]{40})\b',
                          text) == [packages['tools_commit']]
    previous = json.loads((HERE/'clients-before.json').read_bytes())
    current = json.loads((HERE/'clients-after.json').read_bytes())
    counts = {'title': 16, 'followup': 10, 'lookup': 14, 'reader': 8}
    assert packages['archives'].keys() == previous['archives'].keys() == current['archives'].keys() == counts.keys()
    for key, count in counts.items():
        old = previous['archives'][key]['sha256']
        record = current['archives'][key]
        new = record['sha256']
        assert packages['archives'][key] == dict(previous=old, sha256=new, files=count)
        assert (old != new) == (key in {'title', 'followup'})
        if old != new:
            assert record['previous_tools_commit'] == packages['tools_base']
            assert record['previous_sha256'] == old
            assert record['receipt'] == str((HERE/'packages.json').relative_to(root))
    assert previous['files'].keys() == current['files'].keys()
    changed = {p: h for p, h in current['files'].items() if previous['files'][p] != h}
    assert changed == packages['files'] and set(changed) == {
        'tools/serve_responses/write_client.'+suffix for suffix in ('py', 'mjs')}
    for path, digest in changed.items():
        assert digest == sha256((root/path).read_bytes()).hexdigest()
    for name in ('before', 'after'):
        replay(root, name)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        verify()
    else:
        _, name, root, sdk, source, output = sys.argv
        assert name in ('before', 'after')
        replay(Path(root), name, tuple(map(Path, (sdk, source, output))))
