"""Controls for the ordinary host restore replay."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-restore-waits-20261231/verify.py'))


class RestoreWaits(unittest.TestCase):
    def test_layout_counts_and_split_threshold(self):
        for length, count, logical, span in [(45049, 204, 1131836844, 1131880448),
                                             (204788, 654, 4916373872, 4916412416)]:
            ranges = V['plan'](length)
            self.assertEqual(len(ranges), count)
            self.assertEqual(sum(r[2] for r in ranges), logical)
            self.assertEqual(sum(r[1] for r in ranges), span)
            self.assertEqual(ranges[-1][0] + ranges[-1][1], span)

    def test_staging_has_one_canonical_tail(self):
        self.assertEqual(list(V['saves'](45049)), [[0, 0, 1131880448]])
        stages = list(V['saves'](204788))
        self.assertEqual(len(stages), 25)
        self.assertEqual(stages[-1], [196608, 0, 889880576])
        self.assertEqual(sum(s[2] for s in stages[:-1]), 480 * (8 << 20))

    def test_no_double_counting(self):
        result = self.run_block()
        self.assertEqual(result, dict(total=100, before_pread=5, pread=10,
                                      after_pread=15, verification_interval=20,
                                      host_copy=10, remainder=40, pread_cpu=4))

    def run_block(self, disk=(0, 4096, 25, 35, 4)):
        return V['restore'](10, 110, [[0, 4096, 4095]],
                            [[0, 4096, 4095, 20, 50, 70, 80]], [list(disk)])

    def test_worker_must_match_call_and_fit_interval(self):
        for sample in [(4096, 4096, 25, 35, 4), (0, 4095, 25, 35, 4),
                       (0, 4096, 18, 35, 4), (0, 4096, 25, 51, 4),
                       (0, 4096, 35, 25, 4), (0, 4096, 25, 35, 11)]:
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                self.run_block(sample)

    def test_partial_coverage_is_rejected(self):
        with self.assertRaises(ValueError):
            V['records'](45049, ['save 0 0 1131880448'], [], 0)
        with self.assertRaises(ValueError):
            V['restore'](10, 110, [[0, 4096, 4095]], [], [])

    def test_resource_and_deadline_fail_closed(self):
        def result(disk=16 << 30, mem=16 << 20, start=10, end=150000000010, status=0):
            return V['limits']([f'{disk} {mem} {start}', f'{status} {end}'], 5)

        self.assertEqual(result(), 150000000010)
        for change in [dict(mem=(16 << 20) - 1), dict(disk=(16 << 30) - 1),
                       dict(status=1), dict(start=5), dict(end=150000000011)]:
            with self.assertRaises(ValueError):
                result(**change)
