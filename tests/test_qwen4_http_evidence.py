"""Negative controls for offline Thor HTTP evidence."""
import hashlib
from pathlib import Path
import runpy
import unittest


CHECK = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                          'engine/docs/evidence/qwen4-35b-perf-20261229/verify.py'))


class HttpEvidence(unittest.TestCase):
    def test_incomplete_lease(self):
        n = dict(status='OK', shutdown=dict(status='OK'), worker_returncode=0,
                 worker_reaped=True, queries=7, completed_queries=7)
        record = dict(status='COMPLETED', compute_backend='nvml', performance_acceptance=False,
                      child_returncode=0, retained_samples=7, nvml_session=n)
        CHECK['lease'](record)
        failed = dict(record, status='COMMAND_FAILED', child_returncode=1)
        with self.assertRaises(ValueError):
            CHECK['lease'](failed)
        CHECK['lease'](failed, postprocess_failure=True)
        with self.assertRaises(ValueError):
            CHECK['lease'](record, postprocess_failure=True)
        for k, v in [('worker_reaped', False), ('queries', 6), ('shutdown', dict(status='failed'))]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                CHECK['lease'](dict(record, nvml_session=dict(n, **{k: v})))

    def test_length_timing_and_equality(self):
        x = dict(length=1024, actual_input=1006, finish=['length'], actual_output=256,
                 requested_max_tokens=256, decode_tps=12.75, latency=21, ttft=1,
                 prompt_sha256='b' * 64, output_sha256='a' * 64)
        rows = [x.copy() for _ in range(3)]
        CHECK['performance'](rows, [1024], 3)
        self.assertEqual(CHECK['comparison'](rows, rows, [1024]), {1024: 0})
        for k, v in [('finish', ['stop']), ('actual_input', 1024), ('length', 4096),
                     ('actual_output', 1), ('ttft', 2), ('decode_tps', 13)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                CHECK['performance']([x, dict(x, **{k: v}), x], [1024], 3)
        for k in ('prompt_sha256', 'output_sha256'):
            with self.subTest(k=k), self.assertRaises(ValueError):
                CHECK['comparison'](rows, [x, dict(x, **{k: 'c' * 64}), x], [1024])

    def test_exact_answer_and_stop(self):
        m = dict(id='1024-50', length=1024, expected='710130', depth=.5)
        row = dict(m, actual_input=1024, text='710130', output_sha256=hashlib.sha256(b'710130').hexdigest(),
                   requested_max_tokens=32, length_match=True, exact_match=True, finish=['stop'])
        self.assertEqual(CHECK['quality']([row], [m]), {'1024-50': '710130'})
        for k, v in [('finish', ['length']), ('text', '710103'), ('actual_input', 1023),
                     ('exact_match', False), ('expected', '710103')]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                CHECK['quality']([dict(row, **{k: v})], [m])
