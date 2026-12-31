"""Ensure latency, ownership failure and ordinary decode gates stay separate."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-row-scratch-20261231/verify.py'))


class RowScratch(unittest.TestCase):
    def test_short_gains_do_not_excuse_late_first_token(self):
        def rows(ttft, speed):
            return [dict(length=4096, ttft=t, latency=d, decode_tps=speed)
                    for t, d in [(ttft, 15.), (.2, 11.), (.3, 10.)]]
        control = rows(4., 25.)
        actual = rows(4.01, 26.)
        for row in actual:
            row['latency'] -= .2
        self.assertEqual(V['PREV']['verdict'](4096, control, actual)['misses'],
                         ['uncached first token'])

    def test_individual_guard(self):
        data = {'1024': dict(misses=[], total_ms=[-1., 0., -2.])}
        self.assertEqual(V['misses'](data, True), {'1024': ['individual total']})
        self.assertEqual(V['misses'](data, False), {'1024': []})

    def test_save_and_decode_boundaries(self):
        def rows(cost, speed, duration):
            return [dict(length=45056, ttft=3., latency=duration, decode_tps=speed,
                         cache=[dict(ms=cost)]) for _ in range(3)]
        judge = V['PREV']['verdict']
        base = rows(100., 25., 14.)
        self.assertEqual(judge(45056, base, rows(1911.2056, 25.5, 13.))['misses'], [])
        self.assertEqual(judge(45056, base, rows(1911.206, 25.49, 13.))['misses'],
                         ['decode', 'save'])

    def test_first_failure_is_not_a_performance_sample(self):
        failed = dict(source=V['FAILED'][0], workspace=V['FAILED'][1], binary=V['FAILED'][2],
                      last='[q4t][cleanup-fatal] api=cudaFreeAsync phase=unscoped error=1',
                      modes=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                             '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'],
                      exit=dict(completed=1), response={})
        with self.assertRaisesRegex(ValueError, 'counted as successful'):
            V['check_failure'](failed, {}, b'')


if __name__ == '__main__':
    unittest.main()
