"""Full 35B vocabulary layout and ordinary HTTP guard regressions."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-vocab-planes-20261231/verify.py'))


class VocabPlanes(unittest.TestCase):
    def test_complete_layout(self):
        V['check_layout']()
        f = V['plane']
        self.assertEqual([f(i) for i in (0, 31, 32, 63, 96, 127)],
                         [0, 124, 1, 125, 3, 127])

    def test_bad_encoder(self):
        for change in (dict(encode=lambda i: i // 4), dict(width=127)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'alias'):
                V['check_layout'](**change)

    def test_bad_expansion(self):
        with self.assertRaisesRegex(ValueError, 'restore'):
            V['check_layout'](restore=lambda i: i)

    def test_bad_vector_width(self):
        with self.assertRaisesRegex(ValueError, 'vector'):
            V['check_layout'](stride=3)

    def test_lossless_permutation_alone_is_insufficient(self):
        with self.assertRaisesRegex(ValueError, 'vector'):
            V['check_layout'](encode=lambda i: i, restore=lambda i: i)

    def test_channel_order(self):
        for order in ((0, 2, 1, 3), (0, 1, 2), (0, 1, 1, 3)):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, 'lane order'):
                V['check_layout'](order=order)

    def test_decisions(self):
        for n in (1024, 4096):
            before = [dict(length=n, ttft=1., latency=10., decode_tps=30.)] * 3
            after = [dict(r, latency=9., decode_tps=31.) for r in before]
            verdict = V['STORAGE']['verdict']
            self.assertFalse(verdict(n, before, after)['misses'])
            slower = [dict(after[0], ttft=1.001)] + after[1:]
            self.assertEqual(verdict(n, before, slower)['misses'],
                             [] if n == 1024 else ['uncached first token'])
            for change, expected in (
                    (dict(ttft=1.001), ['uncached first token']),
                    (dict(latency=10.), ['first total', 'median total']),
                    (dict(decode_tps=30.59), ['decode'])):
                slow = [dict(row, **change) for row in after]
                self.assertEqual(verdict(n, before, slow)['misses'], expected)


if __name__ == '__main__':
    unittest.main()
