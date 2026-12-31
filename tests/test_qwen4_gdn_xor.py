"""Verify lane addressing, reduction order and the ordinary HTTP gates."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-xor-20261231/verify.py'))


class GdnColumnOrder(unittest.TestCase):
    def test_two_ordered_dot_products(self):
        V['check_order']()

    def test_state_boundaries(self):
        for lane in range(32):
            columns = [V['column'](lane, j) for j in range(8)]
            self.assertEqual(sorted(columns), list(range(8)))
            self.assertEqual([columns[j] for j in columns], list(range(8)))
        for key in ('load', 'store'):
            for bad in (lambda lane, j: j ^ (lane >> 3),
                        lambda lane, j: j ^ ((lane >> 2) & 6)):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'boundary'):
                    V['check_order'](**{key: bad})

    def test_wrong_leader(self):
        for bad in (lambda lane, j: 4 * j, lambda lane, j: lane ^ (4 * j)):
            with self.assertRaisesRegex(ValueError, 'broadcast'):
                V['check_order'](leader=bad)

    def test_add_order(self):
        for op in (lambda left, right: (right, left), lambda left, right: (left, left)):
            with self.assertRaisesRegex(ValueError, 'ordered'):
                V['check_order'](combine=op)

    def test_http_boundaries(self):
        for n in (1024, 4096):
            before = [dict(length=n, ttft=1., latency=10., decode_tps=30.)] * 3
            after = [dict(length=n, ttft=1., latency=9., decode_tps=31.)] * 3
            verdict = V['STORAGE']['verdict']
            self.assertFalse(verdict(n, before, after)['misses'])
            slower = [dict(after[0], ttft=1.001)] + after[1:]
            self.assertEqual(verdict(n, before, slower)['misses'],
                             [] if n == 1024 else ['uncached first token'])
            slow = [dict(row, decode_tps=30.59) for row in after]
            self.assertEqual(verdict(n, before, slow)['misses'], ['decode'])


if __name__ == '__main__':
    unittest.main()
