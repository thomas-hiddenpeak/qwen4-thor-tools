"""Check the saved engine #1723 relocation and recovery observations offline."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
MODEL = 'qwen3.8-flash-next'
SENTENCE = 'The quick brown fox jumps over the lazy dog.'
QUESTIONS = (
    ('What is 19 + 23? Return only the number.', '42'),
    ('Repeat exactly the following sentence, without quotation marks: ' + SENTENCE,
     SENTENCE),
)


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def digest(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value),
            'invalid SHA-256')
    return value


def check_content(rows, moves):
    require(len(rows) == 23 and {'config.json', 'tokenizer.json',
                                'model.safetensors.index.json',
                                'model-fp8-mtp-ple.safetensors'} <= rows.keys(),
            'standard NVFP4 inputs')
    for value in rows.values():
        digest(value)
    raw = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    sha = sha256(raw).hexdigest()
    require(sha == 'f8d37fc012c01aeab524aa36ac0e728b926ec6a6213f3253002cc52c7659f1f6',
            'checkpoint changed')
    active, relocated, back = moves['selections']
    # Every atomic publication changes the replay guard, even on returning
    # to the original paths and the same inventory.
    require(len({digest(s['selection']) for s in (active, relocated, back)}) == 3
            and {**active, 'selection': back['selection']} == back,
            'location or anti-replay guard did not round trip')
    for row in (active, relocated):
        require(row['model_content'] == dict(format='q4t-model-content-v1',
                                             files=len(rows), sha256=sha), 'content proof')
        inventory = row['model_inventory']
        require(inventory['model_assets'] == len(rows) and
                inventory['format'] == 'q4t-model-inventory-v1', 'inventory')
        meta = {k: v for k, v in rows.items() if k.endswith('.json')}
        encoded = json.dumps(meta, sort_keys=True, separators=(',', ':')).encode()
        require(inventory['model_files'] == len(meta) and
                inventory['model_files_sha256'] == sha256(encoded).hexdigest(), 'metadata')
        for role in ('active', 'previous'):
            for key in ('engine_sha256', 'guardian_sha256'):
                digest(row[role][key])
            require(row[role] == active[role], 'program changed')
        require(row['active']['engine_sha256'] != row['previous']['engine_sha256'],
                'no distinct previous engine')
    require(digest(active['model_inventory']['model_assets_sha256']) !=
            digest(relocated['model_inventory']['model_assets_sha256']), 'same location')
    require(moves['distinct_copies'] == moves['cleanup']['files'] == 26 and
            moves['cleanup']['bytes'] > 120 * 2**30 and
            moves['cleanup']['test_copy_removed'] is True and
            moves['cleanup']['identical_source_snapshot'] is True, 'copy and cleanup')
    before, after = moves['ledgers']
    for start, end in (before, after):
        require(digest(start) == digest(end), 'migration touched recovery ledger')
    require(before != after, 'no recovery recorded')
    require(moves['stale_refusals'] == 3 and moves['unchanged_rev798_files'] == 217,
            'stale selection or retained deployment')
    return active['active']['engine_sha256']


def check_business(run, engine):
    require(engine == run['engine'] and run['online_refused'] is True and
            run['isolated_fault'] == 'SIGKILL' and run['new_process'] is True,
            'running instance or fault')
    require(run['before'] == dict(controller=0, model=0) and
            len(run['generations']) == 2, 'starts')
    seen = set()
    last_created = 0
    for number, generation in enumerate(run['generations'], 1):
        require(generation['generation'] == number and
                generation['program_and_location_verified'] is True and
                len(generation['chat']) == 2, 'generation and executable')
        previous_end = last_created
        for (prompt, wanted), chat in zip(QUESTIONS, generation['chat']):
            require(chat['request'] == dict(model=MODEL, temperature=0, max_tokens=32,
                    reasoning_effort='none', messages=[dict(role='user', content=prompt)]),
                    'request')
            reply = chat['response']
            require(isinstance(reply['id'], str) and reply['id'].strip() and
                    reply['id'] not in seen, 'duplicate or missing response ID')
            seen.add(reply['id'])
            require(type(reply['created']) is int and reply['created'] > 0 and
                    reply['created'] >= last_created and reply['created'] > previous_end,
                    'responses out of order across recovery')
            last_created = reply['created']
            choice, = reply['choices']
            require(reply['model'] == MODEL and reply['object'] == 'chat.completion'
                    and choice['message']['role'] == 'assistant' and
                    reply['usage']['completion_tokens'] > 0 and
                    choice['finish_reason'] == 'stop' and
                    choice['message']['content'].strip() == wanted, 'reply')
    require(run['port_closed'] is True and run['exit'] == 0 and
            run['ledger']['generations'] == dict(controller=2, model=2) and
            run['ledger']['active'] == dict(controller=None, model=None) and
            run['ledger']['last_failure'] == 1 and run['ledger']['desired'] == 'STOPPED'
            and run['ledger']['quarantine'] is None, 'recovery ledger')
    for stop in (run['stop'], run['final']):
        require(stop['generations'] == run['ledger']['generations'] and
                stop['revision'] == run['ledger']['revision'] and
                stop['live_control'] is False and
                stop['state'] == stop['desired'] == 'STOPPED' and
                stop['quarantine'] is None and stop['business_ready'] is False and
                stop['stop_durable'] is True and stop['cleanup_confirmed'] is True,
                'stop not confirmed')


def main(root=HERE):
    def read(name):
        return json.loads((root / (name + '.json')).read_bytes())
    lease = read('lease')
    nvml = lease['nvml_session']
    require(lease['status'] == 'COMPLETED' and lease['child_returncode'] == 0 and
            lease['lock_path'] == 'gpu-exclusive.lock' and
            lease['lease_inherited_by_child'] is True and lease['compute_backend'] == 'nvml'
            and nvml['status'] == 'OK' and nvml['worker_reaped'] is True and
            nvml['worker_returncode'] == 0 and nvml['completed_queries'] == nvml['queries'] > 0,
            'exclusive lease')
    run = read('business')
    require(lease['command'] == ['python3', '-IB', 'http.py', run['name']], 'lease run')
    check_business(run, check_content(read('inputs'), read('relocation')))
    host = (root / 'host.log').read_text().splitlines()
    for prefix in ('budgets, generation', 'v29/v12 and v30/v13 pairs',
                   'legacy enrollment requires verified original and copy',
                   'portable identity, nine auxiliary paths', 'optional location changed',
                   'relocation, paired rollback', 'live move refused, replacement generation',
                   'model inventory, links', 'missing PLE and prelaunch shard',
                   'native version switch'):
        require(any(s.startswith('PASS ' + prefix) for s in host), prefix)
    print('PASS Flash NVFP4 relocation, managed contracts and isolated Thor recovery')


if __name__ == '__main__':
    main()
