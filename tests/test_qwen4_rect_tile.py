"""Offline guard cases for the single 8 x 16 study."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-rect-tile-20261231/verify.py'))


class RectTile(unittest.TestCase):
    def test_staging_and_output_coverage(self):
        self.assertEqual(V['tile_mapping'](), (4096, 16384))
        for bad in [{'load_step': 16}, {'load_step': 33}, {'column_step': 16}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                V['tile_mapping'](**bad)

    def test_store_and_registers(self):
        common = {'FFMA': 1024, 'LDS.128': 56, 'STS': 64, 'LDGSTS.E.BYPASS.128': 16}

        def kernel(op, count):
            return dict(registers=220, stack=0, local=0, shared=50176,
                        opcodes={**common, op: count})

        good = dict(program='a', kernels={'0': kernel('STG.E.U16', 128),
                                          '1': kernel('STG.E.64', 32)})
        check = V['check_code']
        check(good, 'a', 16)
        for lane, kernel_data in good['kernels'].items():
            for field in ('registers', 'shared', 'stack', 'local'):
                bad = deepcopy(good)
                bad['kernels'][lane][field] += 1
                with self.assertRaises(ValueError):
                    check(bad, 'a', 16)
            for op in kernel_data['opcodes']:
                bad = deepcopy(good)
                bad['kernels'][lane]['opcodes'][op] -= 1
                with self.assertRaises(ValueError):
                    check(bad, 'a', 16)
        for program, width in [('b', 16), ('a', 8)]:
            with self.assertRaises(ValueError):
                check(good, program, width)

    def test_first_and_median_failures_are_distinct(self):
        misses = {'1024': ['uncached first token', 'first total', 'median total'],
                  '4096': ['uncached first token', 'first total']}
        V['decision'](misses)
        for tier, reasons in misses.items():
            for reason in reasons:
                bad = deepcopy(misses)
                bad[tier].remove(reason)
                with self.assertRaises(ValueError):
                    V['decision'](bad)

    def test_no_trade_of_first_token_for_decode(self):
        def rows(first, total, rate):
            return [dict(length=1024, ttft=first, latency=total, decode_tps=rate)] * 3
        verdict = V['Q']['verdict'](1024, rows(1., 10., 30.), rows(.951, 9., 34.))
        self.assertEqual(verdict['misses'], ['uncached first token'])


if __name__ == '__main__':
    unittest.main()
