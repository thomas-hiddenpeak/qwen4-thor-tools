"""Reject conflicting GRRead, attention and GDN placement or incomplete restores."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-mix-20261231/verify.py'))


class GdnMix(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(V['grid'](), 16384)
        for counts in [(8191, 4096, 4096), (8192, 4095, 4097), (8192, 4096, 4095)]:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                V['grid'](counts)

    def test_shape_and_tail(self):
        for rows, blocks in [(128, 2), (129, 4), (1006, 16), (4074, 64),
                             (4096, 64), (8192, 128)]:
            n, z, end = V['placement'](rows)
            self.assertEqual(n, blocks)
            self.assertEqual(end - z, 32 << 20)
        for rows in (1, 127, 8193):
            with self.assertRaises(ValueError):
                V['placement'](rows)

    def test_alias(self):
        for rows in (128, 1006, 4074, 4096, 8192):
            n, z, end = V['placement'](rows)
            for offset in (0, z - 256, z + 256, end):
                with self.assertRaises(ValueError):
                    V['placement'](rows, tail=offset)
            with self.assertRaises(ValueError):
                V['placement'](rows, gemm=(32 << 20) - 256)


if __name__ == '__main__':
    unittest.main()
