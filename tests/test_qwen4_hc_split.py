"""Counterexamples for the 35B HC prefill and its protection gates."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-hc-split-20261231/verify.py'))


class HcPrefill(unittest.TestCase):
    def test_grid(self):
        for rows, x in ((128, 2), (208, 2), (209, 3), (1006, 10), (1024, 10),
                        (4075, 40), (4096, 40), (8192, 79)):
            self.assertEqual(V['grid'](rows), (x, 2))
        for rows in (1, 127, 8193, 128.0):
            with self.assertRaises(ValueError):
                V['grid'](rows)

    def test_ownership(self):
        for rows in (1, 2, 4, 52, 53, 103, 104):
            V['check_cells'](rows)
            V['staging'](rows)

    def test_misplaced_injection(self):
        for gate in (103, 105):
            with self.assertRaisesRegex(ValueError, 'shared operand'):
                V['staging'](104, gate=gate)
        with self.assertRaisesRegex(ValueError, 'shared operand'):
            V['staging'](1, stride=1)

    def test_gate_duplication_and_tail_omission(self):
        for change in ({'split': 1}, {'split': 3}, {'first': 231}, {'offset': 12}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                V['check_cells'](104, **change)

    def test_ordinary_gates(self):
        for n in (1024, 4096):
            ctrl = [dict(length=n, ttft=1., latency=10., decode_tps=30.)] * 3
            slow = [dict(length=n, ttft=1.001, latency=9., decode_tps=31.)] * 3
            result = V['STORAGE']['verdict'](n, ctrl, slow)
            self.assertEqual(result['misses'], ['uncached first token'])


if __name__ == '__main__':
    unittest.main()
