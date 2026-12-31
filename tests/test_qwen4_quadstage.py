"""Check ordinary prefill decisions and distinguish both staging variants."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-quadstage-20261231/verify.py'))


def run(n=1024, times=(10., 10., 10.), duration=15.):
    return [dict(length=n, ttft=t, latency=duration, decode_tps=30.) for t in times]


class QuadStage(unittest.TestCase):
    def test_median_and_uncached(self):
        judge = V['verdict']
        for n, times, ok in [(1024, (12, 9, 9.5), True),
                             (1024, (9, 9.50001, 12), False),
                             (4096, (9.5, 1, 1), True),
                             (4096, (9.50001, 1, 1), False)]:
            with self.subTest(n=n, times=times):
                decision = judge(n, run(n), run(n, times, 14.))
                self.assertEqual(decision['misses'], [] if ok else ['uncached first token'])

    def test_protection_is_independent(self):
        actual = run(times=(8, 8, 8), duration=14.)
        for ids, key, value, reason in [
                ([0], 'latency', 15., 'first total'),
                ([1, 2], 'latency', 15., 'median total'),
                ([1, 2], 'decode_tps', 29.999, 'decode')]:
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
                V['cache_window']([dict(ttft=.002, cache=[
                    dict(event='restore', ms=.5), dict(event='save', ms=t)])])

    def test_changed_code(self):
        kernels = {}
        for lane in ('0', '1'):
            ops = {'FFMA': 512, 'STS.128': 8, 'LDGSTS.E.BYPASS.128': 8}
            ops.update({'STG.E.64': 16} if lane == '1' else {'STG.E.U16': 64})
            kernels[lane] = dict(opcodes=ops, registers=123, shared=50176,
                                 local=0, stack=0, sha256='a' * 64)
        report = dict(program=V['PROGRAMS']['asyncquad'][2], kernels=kernels)
        V['check_code']('asyncquad', report)
        for lane, kernel in kernels.items():
            for op in kernel['opcodes']:
                changed = deepcopy(report)
                changed['kernels'][lane]['opcodes'][op] += 1
                with self.assertRaises(ValueError):
                    V['check_code']('asyncquad', changed)
            for field in ('registers', 'shared', 'local', 'stack'):
                changed = deepcopy(report)
                changed['kernels'][lane][field] += 1
                with self.assertRaises(ValueError):
                    V['check_code']('asyncquad', changed)


if __name__ == '__main__':
    unittest.main()
