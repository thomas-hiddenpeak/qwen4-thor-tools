"""Replay the deadline classification observed with real host storage workers."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOST_SHA = '05d6fa222edce364d49a142d2d3dc049ea918187e2a275083f51a4171c827828'
SESSION = 'PASS checks=49 direct_io=1 staging_bytes=8388608'
MISMATCH = 'FAIL shared_checks=0 error=read deadline reported as cache storage cancelled'
CORRECTED = 'PASS read deadline, copy failure, reuse and cancellation'
SHARED = 'PASS shared_checks=39 disk_budget=32768'


def check(host, before, after):
    old, new = host['before'], host['after']
    if (host['arch'] != 'aarch64' or 'Thor' not in host['model'] or
            host['target'] != 'q4t_prefix_storage_contract' or
            not 0 < host['deadline_ms'] < host['callback_sleep_ms'] < 1000 * host['timeout_seconds']):
        raise ValueError('host or deadline fixture')
    if (old['test'] != new['test'] or old['program'] == new['program'] or
            old['source'] == new['source'] or old['leftovers'] != 0 or new['leftovers'] != 0):
        raise ValueError('fixture identity or cleanup')
    for record, raw, status, lines in [
            (old, before, 1, [MISMATCH, SESSION]),
            (new, after, 0, [SESSION, CORRECTED, SHARED])]:
        if (type(record['exit']) is not int or record['exit'] != status or
                sha256(raw).hexdigest() != record['output'] or raw.decode().splitlines() != lines):
            raise ValueError('unexpected storage contract result')


def verify():
    raw = (HERE / 'host.json').read_bytes()
    if sha256(raw).hexdigest() != HOST_SHA:
        raise ValueError('host record changed')
    check(json.loads(raw), (HERE / 'before-worker.txt').read_bytes(),
          (HERE / 'after-worker.txt').read_bytes())
    print('Read deadline misdiagnosis reproduced and corrected. Host contracts passed.')


if __name__ == '__main__':
    verify()
