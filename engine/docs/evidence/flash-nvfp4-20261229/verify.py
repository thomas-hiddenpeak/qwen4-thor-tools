"""Check the saved Thor Flash checkpoint observations offline."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
MODEL = 'Qwen3.8-Flash-Next-NVFP4'
OLD = MODEL + '-SSD-Stream'
CHAT = 'qwen3.8-flash-next'
REPEAT = 'The quick brown fox jumps over the lazy dog.'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_bytes())


def check_lease(record, run, tags):
    nvml = record['nvml_session']
    require(record['status'] == 'COMPLETED' and record['child_returncode'] == 0
            and record['command'][3:] == [run, *tags]
            and record['lease_inherited_by_child'] is True
            and record['compute_backend'] == 'nvml' and nvml['status'] == 'OK'
            and nvml['worker_reaped'] is True and nvml['worker_returncode'] == 0
            and nvml['completed_queries'] == nvml['queries'] > 0, 'GPU lease')


def tool_loop(requests, replies):
    choice, = json.loads(replies['tool'])['choices']
    tool, = choice['message']['tool_calls']
    f = tool['function']
    require(choice['finish_reason'] == 'tool_calls' and tool['id']
            and tool['type'] == 'function' and f['name'] == 'lookup'
            and json.loads(f['arguments']) == {'code': 'THOR'}, 'tool arguments')
    follow = requests['followup']
    require(follow['stream'] is True and follow['messages'] ==
            requests['tool']['messages'] + [
                {'role': 'assistant', 'tool_calls': [tool]},
                {'role': 'tool', 'tool_call_id': tool['id'], 'content': '7319'}],
            'tool result association')
    lines = [s[5:].strip() for s in replies['followup'].splitlines()
             if s.startswith('data:')]
    require(lines[-1] == '[DONE]' and lines.count('[DONE]') == 1, 'SSE terminator')
    choices = [c for line in lines[:-1] for c in json.loads(line)['choices']]
    answer = ''.join(c['delta'].get('content') or '' for c in choices)
    require([c['finish_reason'] for c in choices if c.get('finish_reason')] == ['stop']
            and answer.strip() == '7319', 'streamed result')
    return f, answer


def draft_counts(log, request_ids):
    entries = re.findall(r'^\[mtp-accept\] request=(\S+) draft_counts=([0-9,]+)$',
                         log, re.MULTILINE)
    require(log.count('[mtp-accept]') == len(entries)
            and [key for key, _ in entries] == request_ids
            and len(set(request_ids)) == len(request_ids), 'draft request identity')
    return [list(map(int, line.split(','))) for _, line in entries]


def stage(run, name, row):
    expected = {'standard': [], 'plain': ['--model-dir', MODEL, '--no-mtp'],
                'legacy': ['--model-dir', OLD]}
    require(row['args'] == expected[name] and row['business_verified'] is True
            and row['exit'] == 0 and row['ports_closed'] is True, 'launch and exit')
    steps = ['ready', 'models', 'chat', 'repeat']
    if name == 'standard':
        steps += ['tool', 'followup']
    replies, requests = row['responses'], row['inputs']
    require(set(replies) == set(steps) and set(requests) == set(steps[2:])
            and row['requests'] == [[k, 200, sha256(replies[k].encode()).hexdigest()]
                                    for k in steps], 'HTTP result and wire digests')
    require(json.loads(replies['ready'])['ready'] is True and CHAT in
            [m['id'] for m in json.loads(replies['models'])['data']], 'readiness')
    require(all(r['model'] == CHAT and r['temperature'] == 0 and
                r['reasoning_effort'] == 'none' for r in requests.values()), 'greedy')
    for k, answer in [('chat', '42'), ('repeat', REPEAT)]:
        reply = json.loads(replies[k])
        choice, = reply['choices']
        require(reply['model'] == CHAT and reply['usage']['completion_tokens'] > 0
                and choice['finish_reason'] == 'stop'
                and choice['message']['content'] == row[k]
                and row[k].strip() == answer, k)
    if name == 'standard':
        tool, answer = tool_loop(requests, replies)
        require(row['tool'] == tool and row['followup'] == answer
                and row['finish'] == ['stop'] and row['stream_done'] is True,
                'tool loop summary')
    log = '\n'.join(row['log'])
    ids = [json.loads(replies[k])['id'] for k in ('chat', 'repeat')]
    counts = draft_counts(log, [] if name == 'plain' else ids)
    require(row['draft_counts'] == counts, 'draft counts')
    if name == 'plain':
        require('effective mtp=0' in log and 'MTP loaded' not in log and not counts,
                'plain decode')
    else:
        peak = 62914560 if run == 'run2' else 3355443200
        require('MTP loaded (k=3 max_seq=1)' in log and 'effective mtp=1' in log
                and 'mtp_weights=5214301696 ' in log
                and f'loading_host_peak={peak} ' in log
                and all(len(hist) == 4 for hist in counts)
                and any(sum(hist[1:]) for hist in counts), 'MTP acceptance and budget')
    reservation, = [json.loads(s.split(' ', 1)[1]) for s in row['log']
                    if s.startswith('[startup-reservation] ')]
    quota, = [json.loads(s.split(' ', 1)[1]) for s in row['log']
              if s.startswith('[q4t][cuda-quota] ')]
    require(reservation['finalized'] is True and reservation['status'] == 'PASS'
            and reservation['count'] == reservation['allocated'] ==
            reservation['consumed'] == reservation['freed'] > 0
            and quota['event'] == 'server_destroyed' and quota['poisoned'] is False
            and all(quota[k] == 0 for k in ('charged_bytes', 'live_bytes',
                    'unknown_bytes', 'pending_bytes', 'entries')), 'resource release')
    return [requests['chat'], requests['repeat']]


def verify(folder=HERE):
    cpu = (folder / 'cpu.txt').read_text().splitlines()
    passed = {s[7:] for s in cpu if s.startswith('[PASS] ')}
    require(cpu[-1] == '47 tests, 47 passed, 0 failed, 0 skipped' and len(passed) == 47
            and {'flash_checkpoint_standard', 'flash_checkpoint_legacy',
                 'flash_draft_fp8_scale_grid', 'flash_draft_rejects_invalid_projection',
                 'ple_page_reader_embedded_offset', 'flash_reject_incomplete_or_duplicate_ple',
                 'budget_mtp_projected_fp8_and_packed_bf16'} <= passed, 'CPU contracts')
    require(load(folder / 'local.json') ==
            {k: {'business_ready': False, 'state': 'STOPPED'} for k in (MODEL, OLD)},
            'isolated local service')
    records = load(folder / 'observations.json')
    prompts = []
    for run, tags in [('run1', ['plain', 'standard', 'legacy']), ('run2', ['standard'])]:
        check_lease(load(folder / (run + '-lease.json')), run, tags)
        data = records[run]
        require(data['complete'] is True and set(data['stages']) == set(tags)
                and re.fullmatch('[0-9a-f]{64}', data['binary']), 'run contents')
        for tag in tags:
            prompts.append(stage(run, tag, data['stages'][tag]))
    require(all(p == prompts[0] for p in prompts)
            and '19 + 23' in prompts[0][0]['messages'][0]['content']
            and REPEAT in prompts[0][1]['messages'][0]['content'], 'prompt parity')


if __name__ == '__main__':
    verify()
    print('PASS Flash NVFP4 and SSD-Stream evidence, 47 CPU checks, 4 launches, 12 Chat')
