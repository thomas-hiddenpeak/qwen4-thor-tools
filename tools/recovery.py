"""Look up historical q4t SDK contracts. No client import or HTTP calls."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys


ENGINE = 'f43b9b1432edb6f5e5a5962078ab4ccb4593d7bd'
DIRECTORY = Path(__file__).resolve().with_name('recovery_index')
# Byte-identical published contract tables. Never fall back to a partial lookup.
TABLES = {
    'sdk': 'fc091ef500f5acff73656853732f5a94312ce1ccda75ce92cb1261ed1e8185ba',
    'errors': '25ff3e9ad73c0e7d707dc3e8eb3900cd51e33751ec9cde2f3d30ab52ec3aa5e0',
    'guide': '6673159c67bacc5742b0c7f7c5295ced87d9d4a91cef24d53bf59e457418b80f',
}


def _read(name):
    data = (DIRECTORY / (name + '.csv')).read_bytes()
    if hashlib.sha256(data).hexdigest() != TABLES[name]:
        raise ValueError('changed recovery table')
    result = {}
    for row in csv.DictReader(io.StringIO(data.decode('ascii'), newline='')):
        key = row['method'], row['target'], row['sdk']
        if key in result:
            raise ValueError('ambiguous recovery entry')
        result[key] = row
    return result


def load():
    """Join only the same verb, exact target (including query) and SDK."""
    sdk, errors, guide = (_read(name) for name in ('sdk', 'errors', 'guide'))
    if (errors.keys() | guide.keys()) - sdk.keys():
        raise ValueError('unmatched contract')
    records = {}
    for key, row in sdk.items():
        advice = guide.get(key)
        read = None
        if advice and advice['get_target']:
            current = sdk['GET', advice['get_target'], row['sdk']]
            read = dict(target=current['target'], sdk_access=current['sdk_access'],
                        current_state_only=True, paired_observations=int(advice['offline_read_pairs']),
                        total_get_observations=int(current['observations']))
        records[key] = dict(contract=row, responses_errors=errors.get(key),
                            first_send=advice, read_after_loss=read,
                            automatic_retry=False, original_result_confirmed=False)
    return records


def summary(records):
    rows = [record['contract'] for record in records.values()]
    beta = [r for r in rows if r['target'].endswith('?beta=true')]
    methods = {(r['scope'], r['method'], r['target']) for r in rows}
    guide = [record['first_send'] for record in records.values() if record['first_send']]
    return dict(
        sdks=sorted({r['sdk'] for r in rows}),
        official_methods=sum(scope == 'official' for scope, _, _ in methods),
        extension_methods=sum(scope == 'extension' for scope, _, _ in methods),
        sdk_rows=len(rows), observations=sum(int(r['observations']) for r in rows),
        with_observations=sum(int(r['observations']) > 0 for r in rows),
        declarations_by_sdk_row=Counter(r['declaration'] for r in rows),
        beta_rows=len(beta), beta_observations=sum(int(r['observations']) for r in beta),
        responses_error_rows=sum(r['responses_errors'] is not None for r in records.values()),
        single_attempt_only=sum(r['single_attempt_only'] == 'yes' for r in rows),
        first_send_methods=len({(r['method'], r['target']) for r in guide}),
        first_send_rows=len(guide), paired_reads=sum(int(r['offline_read_pairs']) for r in guide))


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # An accidental ID or token must not end up in diagnostics.
        self.exit(2, 'Expected one mode or one exact method, path template and SDK. See --help.\n')


def main():
    parser = Parser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--summary', action='store_true', help='show coverage and exact SDK names')
    mode.add_argument('--guide', action='store_true', help='list all first-send records')
    mode.add_argument('--dump', action='store_true', help='export every joined record')
    parser.add_argument('--method', action='append', help='HTTP verb')
    parser.add_argument('--path', action='append', help='exact template with optional /v1 prefix')
    parser.add_argument('--sdk', action='append', help='versioned SDK name from --summary')
    args = parser.parse_args()
    parts = (args.method, args.path, args.sdk)
    listing = args.summary or args.guide or args.dump
    if (listing and any(parts)) or (not listing and any(not p or len(p) != 1 for p in parts)):
        parser.error('incomplete or ambiguous selection')
    try:
        records = load()
    except (OSError, ValueError, KeyError, csv.Error):
        sys.exit('Missing or inconsistent recovery tables. Restore the trusted checkout.')
    result = dict(engine_source=ENGINE, publication_revision=794)
    if args.summary:
        result['summary'] = summary(records)
    elif args.guide or args.dump:
        result['records'] = [r for r in records.values() if args.dump or r['first_send']]
    else:
        method, path, sdk = (p[0] for p in parts)
        target = path if path.startswith('/v1/') else '/v1' + path
        key = method.upper(), target, sdk
        if not method.isascii() or key not in records:
            parser.error('unknown combination')
        result.update(records[key])
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    print()


if __name__ == '__main__':
    main()
