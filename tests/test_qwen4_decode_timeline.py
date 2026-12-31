"""Exercise event boundaries and diagnostics independently of the private trace."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-decode-timeline-20261231/verify.py'))


class Timeline(unittest.TestCase):
    def test_union_and_gap(self):
        rows = [(1, 10, 'a', 0), (2, 3, 'b', 1), (8, 14, 'c', 2),
                (10015, 10019, 'ProjectStored', 3)]
        row, counts, times = V['interval'](1, 10019, rows, {}, 0)
        self.assertEqual(row[:4], [10018, 17, 10001, 10001])
        self.assertEqual(sum(times.values()), 20)
        self.assertEqual(len(counts), 4)

    def test_crossing_or_extra_head(self):
        for rows in ([(0, 3, 'ProjectStored', 1)],
                     [(1, 2, 'ProjectStored', 0), (2, 3, 'ProjectStored', 1)]):
            with self.assertRaises(ValueError):
                V['interval'](1, 3, rows, {}, 0)

    def test_clip_allocations_and_reject_unrelated_calls(self):
        rows = [(0, 20, 'MixGateKernel', 1), (90, 100, 'Input', 8)]
        for k, n in [('ProjectGdn', 29), ('Store', 2), ('ProjectHcRow', 81),
                     ('SparseAttentionKernel', 10), ('ProjectStored', 1)]:
            rows.extend([(100, 110, k, 10)] * n)
        api = {1: (0, 1, 'cudaLaunchKernel', 12), 8: (87, 88, 'cudaLaunchKernel', 12)}
        for i in range(6):
            api[i+2] = (15 + i*10, 24 + i*10, 'cudaMallocAsync', 12)
        row, _, _ = V['interval'](0, 110, rows, api, 1)
        self.assertEqual(row[4:], [70, 49, 54, 6])
        for tid in (13, None):
            if tid:
                api[2] = (15, 24, 'cudaMallocAsync', tid)
            else:
                del api[2]
            with self.assertRaises(ValueError):
                V['interval'](0, 110, rows, api, 1)

    def test_denies_missing_windows_or_double_count(self):
        rows = [[10, 10, 0, 0, 0, 0, 0, 0]] + [[21, 10, 11, 11, 11, 5, 7, 6]] * 255
        for bad in (rows[:-1], rows[:-1] + [[21, 11, 11, 11, 11, 5, 7, 6]]):
            with self.assertRaises(ValueError):
                V['validate'](dict(warnings=V['WARNINGS'], fields=V['FIELDS'], windows=bad))
