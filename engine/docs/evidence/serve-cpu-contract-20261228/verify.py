"""Check the Thor record for engine #1710. Optionally replay frozen CPU requests."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    return json.loads((HERE / name).read_bytes())


def build_results():
    errors = read('baseline.json')['errors']
    require(set(errors) == {'tools/ci/responses_item_contract.py',
                            'tools/serve_protocol/build_probe.py'} and
            all('set_source_files_properties command is not scriptable' in text
                for text in errors.values()), 'two original generation failures')
    build = read('generation.json')
    script = build['script']
    require(build['project'] == script and len(script) == 19 and
            'eval_meteor.h' in script and build['prior'] ==
            {k: v for k, v in script.items() if k != 'eval_meteor.h'},
            'all headers and the previously generated subset must agree')
    require(build['flags'] == ['-ffp-contract=off'] and
            re.fullmatch('[a-f0-9]{64}', build['object_sha256']), 'METEOR object')
    require(read('probe.json')['passed'] is True and
            script['chat_protocol_identity.h'] == build['probe_header'], 'Chat probe')
    for name, expected in build['probe_sources'].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == expected, name)
    items = (HERE / 'items.log').read_text().splitlines()
    require('Item vectors: 679 matched, 0 differed, 3 HTTP-only' in items and
            sum(line.startswith('[PASS] ') for line in items) == 6 and
            items[-1] == '6 tests, 6 passed, 0 failed, 0 skipped', 'Responses items')
    tests = (HERE / 'related.log').read_text()
    require(tests.count(' ... ok\n') == 37 and
            re.search(r'Ran 37 tests in [0-9.]+s\s+OK\s*\Z', tests), 'related suites')


def check_rows(rows):
    expected = {f'ctl-{i}-{j}-{k}' for i in range(16) for j in range(4) for k in range(5)}
    expected |= {f'hist-{i}-{j}' for i in range(8) for j in range(10)}
    expected |= {f'result-{i}-{j}' for i in range(2) for j in range(9)}
    counts = Counter()
    for row in rows:
        name, request, output = row['name'], row['request'], row['native']
        expected.remove(name)
        ok = output['accepted']
        require(type(ok) is bool and row['schema'] is ok, name)
        counts[name.split('-')[0], ok] += 1
        if not ok:
            error = output['response']['error']
            require(error['code'] == 'invalid_request' and error['param'] and
                    'plan' not in output, name)
            continue
        # A past function_call in assistant history never sets the reply dialect.
        legacy = any(request.get(k) is not None for k in ('functions', 'function_call'))
        parallel = request.get('parallel_tool_calls', not legacy)
        plan = output['plan']
        require(type(parallel) is bool and plan['parallel_tool_calls'] is parallel and
                plan['legacy_output'] is (legacy and not parallel), name)
    require(not expected and counts == {
        ('ctl', True): 186, ('ctl', False): 134, ('hist', True): 62,
        ('hist', False): 18, ('result', True): 5, ('result', False): 13,
    }, 'case coverage')
    require(len({json.dumps(r['request'], sort_keys=True) for r in rows}) == 417,
            'distinct requests')


def replay(rows, binary):
    sys.path.insert(0, str(ROOT))
    from tools.serve_protocol.check_contract import Validator
    validator = Validator(json.loads((ROOT / 'docs/serve-chat-request-v1.schema.json').read_bytes()))
    payload = ''.join(json.dumps(dict(raw=json.dumps(row['request']), report_plan=True)) + '\n'
                      for row in rows)
    proc = subprocess.run([binary.resolve(strict=True)], input=payload, capture_output=True,
                          text=True, timeout=30, check=True)
    for row, line in zip(rows, proc.stdout.splitlines(), strict=True):
        require(validator.is_valid(row['request']) is row['schema'], row['name'])
        # Python container equality equates False with 0 and True with 1.
        require(json.dumps(json.loads(line), sort_keys=True) ==
                json.dumps(row['native'], sort_keys=True), row['name'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, help='freshly built trusted contract_probe')
    args = parser.parse_args()
    build_results()
    rows = json.loads(gzip.decompress((HERE / 'cases.json.gz').read_bytes()))
    check_rows(rows)
    if args.probe:
        replay(rows, args.probe)
    print('PASS 418 Chat cases (417 distinct), 679 Responses vectors, 3 HTTP-only excluded')
