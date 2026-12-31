"""Protect each no-MTP GDN pilot gate, including cold and restored latency."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-store-20261231/verify.py'))


def run(n=1024, times=(10., 10., 10.), duration=15., speed=30.):
    return [dict(length=n, ttft=t, latency=duration, decode_tps=speed) for t in times]


class GdnStore(unittest.TestCase):
    def setUp(self):
        self.data = dict(index=V['INDEX'], logical={
            k: dict(tensors=30, groups256=n, eligible256=n, bytes=n * 512)
            for k, n in [('in_proj_qkv', 1966080), ('in_proj_z', 983040),
                         ('out_proj', 983040)]})
        self.marker = '[35b] stored_gdn layers=30 bytes={} dense=2013265920'

    def test_extra_plane_and_header(self):
        count = 3932160
        for raw in (0, 1, 93496):
            self.data['logical']['in_proj_qkv']['eligible256'] = 1966080 - raw
            logged = self.marker.format(388 * count + 128 * raw)
            self.assertEqual(V['layout'](self.data, [logged]), count * 124 - raw * 128)

    def test_missing_or_wrong_marker(self):
        logged = self.marker.format(3932160 * 388)
        for markers in ([], [logged, logged], [self.marker.format(3932160 * 384)],
                        [logged.replace('layers=30', 'layers=29')]):
            with self.assertRaises(ValueError):
                V['layout'](self.data, markers)

    def test_dense_or_malformed(self):
        for key, value in [('eligible256', -1), ('eligible256', 983041),
                           ('eligible256', True), ('tensors', 29), ('bytes', 1),
                           ('groups256', 1), ('eligible256', 30720)]:
            trial = deepcopy(self.data)
            trial['logical']['out_proj'][key] = value
            with self.assertRaises(ValueError):
                size = 3932160 * 388 + ((983040 - value) * 128 if key == 'eligible256' else 0)
                V['layout'](trial, [self.marker.format(size)])

    def test_median_and_uncached(self):
        judge = V['verdict']
        for n, times, ok in [(1024, (12, 9, 10), True),
                             (1024, (9, 10.00001, 12), False),
                             (4096, (10, 1, 1), True),
                             (4096, (10.00001, 1, 1), False)]:
            with self.subTest(n=n, times=times):
                decision = judge(n, run(n), run(n, times, 14., 30.6))
                self.assertEqual(decision['misses'], [] if ok else ['uncached first token'])

    def test_protection_is_independent(self):
        actual = run(times=(8, 8, 8), duration=14., speed=30.6)
        for ids, key, value, reason in [
                ([0], 'latency', 15., 'first total'),
                ([1, 2], 'latency', 15., 'median total'),
                ([1, 2], 'decode_tps', 30.5999, 'decode')]:
            trial = deepcopy(actual)
            for i in ids:
                trial[i][key] = value
            self.assertEqual(V['verdict'](1024, run(), trial)['misses'], [reason])

    def test_no_missing_or_bad_times(self):
        judge = V['verdict']
        for data in (run()[:2], run(4096)):
            with self.assertRaises(ValueError):
                judge(1024, run(), data)
        for key in ('ttft', 'latency', 'decode_tps'):
            for bad in (float('nan'), float('inf'), True, 0, -1):
                data = run()
                data[-1][key] = bad
                with self.assertRaises(ValueError):
                    judge(1024, data, run())

    def test_cache_duration_is_bounded(self):
        for t in (float('nan'), float('inf'), -1, True, 0, 1.5):
            with self.assertRaises(ValueError):
                V['Q']['cache_window']([dict(ttft=.002, cache=[
                    dict(event='restore', ms=.5), dict(event='save', ms=t)])])

    def test_first_total_and_median_total_are_separate(self):
        control, test = run(n=4096), run(n=4096, duration=14., speed=31.)
        test[0]['latency'] = 15.
        test[0]['ttft'] = 10.001
        test[2]['ttft'] = 1.
        self.assertEqual(V['verdict'](4096, control, test)['misses'],
                         ['uncached first token', 'first total'])


if __name__ == '__main__':
    unittest.main()
