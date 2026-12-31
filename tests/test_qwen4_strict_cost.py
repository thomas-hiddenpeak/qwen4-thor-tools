"""Check attribution, ordinary decoding and limits of the short GPU probe."""

from collections import Counter
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-strict-cost-20270101/verify.py'))


class StrictCost(unittest.TestCase):
    def setUp(self):
        self.grids = [[32, width, 1, 1] for _, width in V['projections']()] * 4

    def test_identical_widths_have_distinct_owners(self):
        costs = V['validate_grids'](self.grids, 1688)
        self.assertEqual({k: costs[k] for k in ('hc_up', 'gdn_qkv', 'qsa_q_gate', 'ple_key')},
                         dict(hc_up=320, gdn_qkv=120, qsa_q_gate=40, ple_key=4))
        self.assertEqual(costs['hc_down'], 320)
        self.assertEqual(costs['router'], 160)
        self.assertEqual(sum(costs.values()), 1688)

    def test_equal_histogram_wrong_order(self):
        before = Counter(tuple(g) for g in self.grids)
        self.grids[2], self.grids[3] = self.grids[3], self.grids[2]
        self.assertEqual(before, Counter(tuple(g) for g in self.grids))
        with self.assertRaises(ValueError):
            V['validate_grids'](self.grids, 1688)

    def test_missing_grid_or_bad_duration(self):
        for grids, total in ((self.grids[:-1], 1687), (self.grids, 1689),
                             ([[32, 2, 1, 0]] + self.grids[1:], 1687)):
            with self.subTest(total=total), self.assertRaises(ValueError):
                V['validate_grids'](grids, total)

    def test_ordinary_mode_fails_closed(self):
        counts = {'mtp_workspace=0 ': 1, '[prediction]': 0, '[mtp-accept]': 0}
        V['ordinary'](counts)
        for key in counts:
            with self.assertRaises(ValueError):
                V['ordinary'](dict(counts, **{key: 1 - counts[key]}))
        with self.assertRaises(ValueError):
            V['ordinary'](counts, True)

    def test_short_probe_keeps_blind_spot(self):
        child = dict(event='child_started', pid=10, child_pid=20, monotonic=2)
        samples = [dict(monotonic=i, pids=[]) for i in (1, 3, 4)]
        V['short_probe'](child, samples, 10, 0, 5)
        for pids in ([20], [30], [20, 30]):
            samples[1]['pids'] = pids
            with self.assertRaises(ValueError):
                V['short_probe'](child, samples, 10, 0, 5)

    def test_reject_incomplete_dense_queue(self):
        sizes = [('full', 128), ('tail', 129), ('one_short', 255), ('half_ulp', 128),
                 ('signed', 257), ('inside', 193), ('zeros', 191), ('units', 192),
                 ('chunk', 1025)]
        cases = []
        for name, rows in sizes:
            dense = name in ('signed', 'zeros')
            selected = rows * 8192 if dense else int(name != 'units')
            cases.append(dict(label=name, m=rows, n=8192, k=256, guards=True, missed=0,
                              peak=8192 if dense else selected, raw=selected, selected=selected))
        self.assertEqual(V['probe_cases'](cases)[0], 20463616)
        for field, val in [('peak', 8191), ('guards', False), ('missed', 1)]:
            old = cases[4][field]
            cases[4][field] = val
            with self.assertRaises(ValueError):
                V['probe_cases'](cases)
            cases[4][field] = old


if __name__ == '__main__':
    unittest.main()
