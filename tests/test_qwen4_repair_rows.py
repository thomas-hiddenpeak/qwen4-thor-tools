"""Protect the per-row queue counts and the three different pilot baselines."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-repair-rows-20270101/verify.py'))


def rows(ttft, rate, latency):
    return [dict(length=n, ttft=ttft, decode_tps=rate, latency=latency,
                 prompt_sha256='a' * 64, output_sha256='b' * 64)
            for n in (1024, 4096) for _ in range(3)]


class RepairRows(unittest.TestCase):
    def test_join_two_column_matched_panels(self):
        data = [512] * 8 + [512] * 8
        t = V['traffic'](data, 256, 1024)
        self.assertEqual((t['old'], t['new'], t['peak']), (16, 8, 1))
        self.assertEqual(4 * t['new_bytes'], 3 * t['old_bytes'])
        # Only column panel zero crosses the joint batch boundary.
        data[8] += 1
        t = V['traffic'](data, 256, 1024)
        self.assertEqual((t['old'], t['new'], t['peak']), (17, 9, 2))

    def test_dense_tail_counts_only_valid_rows(self):
        t = V['traffic']([4096] * 16 + [32] * 8, 257, 1024)
        self.assertEqual((t['old'], t['multi'], t['new'], t['peak']), (136, 16, 72, 8))
        self.assertEqual(t['new_bytes'], (64 * 384 + 8 * 129) * 4096)
        self.assertEqual(t['old_bytes'], 136 * 256 * 4096)

    def test_empty_half_may_cost_more(self):
        data = [1] * 8 + [0] * 8
        t = V['traffic'](data, 256, 1024)
        self.assertGreater(t['new_bytes'], t['old_bytes'])
        self.assertEqual(V['traffic']([0] * 16, 256, 1024)['new_bytes'], 0)

    def test_reject_bad_coverage_and_tail_overflow(self):
        for data in ([1] * 15, [1] * 17, [1] * 15 + [33], [-1] * 16,
                     [0] * 8 + [False] * 8, [4097] * 8 + [1] * 8):
            with self.subTest(data=data), self.assertRaises(ValueError):
                V['traffic'](data, 129, 1024)

    def test_no_credit_for_earlier_improvement(self):
        old, prior, strict = rows(1.2, 30, 11), rows(1, 33, 8), rows(1.1, 34, 9)
        current = rows(1.01, 33.9, 8.1)
        a, b, c = V['decisions'](old, prior, strict, current)
        self.assertEqual(a, [])
        self.assertEqual(b, [(1024, 'cold'), (1024, 'first total'),
                             (4096, 'cold'), (4096, 'first total')])
        self.assertEqual(c, [(1024, 'decode'), (4096, 'decode')])

    def test_do_not_count_hits_as_cold(self):
        a = rows(1, 30, 10)
        b = rows(.8, 32, 9)
        b[3]['ttft'] = 1.1
        self.assertEqual(V['decisions'](a, a, a, b)[1:], ([(4096, 'cold')],
                                                           [(4096, 'cold TTFT')]))
