"""Reject incorrect QSA coverage, kernel identity and short HTTP decisions."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-qsa-heads-20261231/verify.py'))


class QsaHeads(unittest.TestCase):
    def test_destinations(self):
        positions = list(V['coordinates']())
        verify = V['check_layout']
        verify(positions)
        for bad in [positions[:-1], positions + [positions[0]],
                    positions[:-1] + [positions[0]], positions[:-1] + [(8, 0)]]:
            with self.assertRaises(ValueError):
                verify(bad)

    def test_cold_and_decode_protections(self):
        def rows(speed, total):
            return [dict(length=4096, ttft=t, latency=d, decode_tps=speed)
                    for t, d in [(10., total), (.2, total - 5), (.3, total - 4)]]
        judge = V['PREV']['verdict']
        trial = rows(25.5, 14.)
        self.assertEqual(judge(4096, rows(25., 15.), trial)['misses'], [])
        trial[0].update(ttft=10.01, latency=15.001)
        trial[1]['decode_tps'] = trial[2]['decode_tps'] = 25.49
        self.assertEqual(judge(4096, rows(25., 15.), trial)['misses'],
                         ['uncached first token', 'decode', 'first total'])

    def test_kernel_coverage_and_control(self):
        def qsa(hmma, sync, registers, shared, size):
            return dict(matrix=hmma, block_sync=sync, registers=registers,
                        shared=shared, instructions=size, local=0, stack=0)

        def report(identity, entry):
            return dict(program=identity, kernels={'8-1': entry, '12-0': {}, '12-1': {}})

        ref = report(V['PREV']['CANDIDATE'][2], qsa(20, 7, 40, 49488, 1708))
        cand = report(V['CANDIDATE'][2], qsa(18, 5, 48, 48976, 1656))
        check = V['check_code']
        check(ref, cand)
        for key in ('12-0', '12-1', '8-1'):
            bad = deepcopy(cand)
            bad['kernels'][key]['block_sync'] = 7
            with self.assertRaises(ValueError):
                check(ref, bad)
        with self.assertRaises(ValueError):
            check(cand, ref)

    def test_all_misses_must_remain_visible(self):
        with self.assertRaises(ValueError):
            V['decision']({'1024': ['decode'], '4096': ['decode']})


if __name__ == '__main__':
    unittest.main()
