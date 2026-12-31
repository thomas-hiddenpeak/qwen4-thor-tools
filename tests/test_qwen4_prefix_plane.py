"""Reject incorrect strip coverage and extra ordered correction passes."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-plane-20261231/verify.py'))


class SharedStrip(unittest.TestCase):
    def test_coverage(self):
        for rows in range(1, 65):
            self.assertEqual(V['layout'](rows), 1024)
        for change in ((0,), (65,), (64, 8), (1, 9, 255), (63, 9, 257)):
            with self.subTest(shape=change), self.assertRaises(ValueError):
                V['layout'](*change)

    def test_logical_conversions(self):
        for count, groups, rounds in [(0, 0, 0), (1, 1, 1), (1024, 256, 1),
                                      (1025, 257, 2), (4096, 1024, 4)]:
            case = dict(m=64, n=64, redo=count, tiles=[[count, groups]])
            self.assertEqual(V['conversions']([case]),
                             (groups * 5 * 2048, rounds * 128 * 2048))
        with self.assertRaises(ValueError):
            V['conversions']([dict(m=64, n=64, redo=5, tiles=[[5, 1]])])


if __name__ == '__main__':
    unittest.main()
