"""35B GDN device layout and ordinary HTTP guard regressions."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-stripe-20261231/verify.py'))


class GdnStripe(unittest.TestCase):
    def test_complete_tile_and_boundaries(self):
        V['check_stripe']()
        for row in (0, 7, 8, 31, 32, 127, 128, 4095, 4096, 8191):
            for pack in (0, 3, 4, 7, 8, 255):
                address = V['stripe'](row, pack)
                self.assertEqual(V['packed_source'](address), (row, pack))

    def test_corrupt_reorder(self):
        with self.assertRaisesRegex(ValueError, 'permutation'):
            V['check_stripe'](reorder=lambda p: (p % 8, (p // 8) ^ 1))

    def test_small_rows(self):
        with self.assertRaisesRegex(ValueError, 'small tile'):
            V['check_stripe'](read=lambda row, pack: row * 256 + pack)

    def test_prefill(self):
        for bad in (dict(step=1), dict(skew=0)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'shared read'):
                V['check_stripe'](**bad)

    def test_decode(self):
        V['check_decode']()
        for bad in (dict(wide_stride=32), dict(gate_stride=8), dict(lead=1)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'owner|slot'):
                V['check_decode'](**bad)

    def test_recurrence(self):
        V['GDN']['check_order']()
        with self.assertRaisesRegex(ValueError, 'ordered'):
            V['GDN']['check_order'](combine=lambda a, b: (b, a))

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
