"""Negative controls for the host cache read deadline receipt."""

from hashlib import sha256
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-read-deadline-20261231/verify.py'))


class ReadDeadline(unittest.TestCase):
    def setUp(self):
        self.a = (V['MISMATCH'] + '\n' + V['SESSION']).encode()
        self.b = '\n'.join([V['SESSION'], V['CORRECTED'], V['SHARED']]).encode()

        def record(status, data):
            return dict(test='fixed', program=str(status), source=str(status), leftovers=0,
                        exit=status, output=sha256(data).hexdigest())

        self.host = dict(arch='aarch64', model='Thor', target='q4t_prefix_storage_contract',
                         deadline_ms=500, callback_sleep_ms=550, timeout_seconds=60,
                         before=record(1, self.a), after=record(0, self.b))

    def test_requires_observed_failure(self):
        V['check'](self.host, self.a, self.b)
        self.host['before']['exit'] = 0
        with self.assertRaises(ValueError):
            V['check'](self.host, self.a, self.b)

    def test_same_fixture(self):
        self.host['after']['test'] = 'different'
        with self.assertRaises(ValueError):
            V['check'](self.host, self.a, self.b)

    def test_late_callback(self):
        self.host['callback_sleep_ms'] = 500
        with self.assertRaises(ValueError):
            V['check'](self.host, self.a, self.b)

    def test_content_checked_independently_of_hash(self):
        bad = self.b.replace(b'cancellation', b'success')
        self.host['after']['output'] = sha256(bad).hexdigest()
        with self.assertRaises(ValueError):
            V['check'](self.host, self.a, bad)
