"""Guard the decision, the cold-request selection and both code paths."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-channel-slab-20261231/verify.py'))


class ChannelSlab(unittest.TestCase):
    def test_cold_first_is_independent_of_warm_median(self):
        def rows(first, total):
            return [dict(length=4096, ttft=t, latency=d, decode_tps=30.)
                    for t, d in [(first, total), (.2, total - 5), (.3, total - 4)]]
        judge = V['Q']['verdict']
        trial = rows(9.5, 14.)
        self.assertEqual(judge(4096, rows(10., 15.), trial)['misses'], [])
        trial[0].update(ttft=9.501, latency=15.001)
        self.assertEqual(judge(4096, rows(10., 15.), trial)['misses'],
                         ['uncached first token', 'first total'])

    def test_cannot_promote_a_miss(self):
        misses = {'1024': ['uncached first token'],
                  '4096': ['uncached first token', 'first total']}
        V['decision'](misses)
        for key in misses:
            with self.assertRaises(ValueError):
                V['decision']({**misses, key: misses[key][:-1]})

    def test_both_store_paths_and_expansion(self):
        def kernel(ops):
            return dict(stack=0, local=0, shared=50176,
                        opcodes={'FFMA': 2048, 'LDS.128': 132, **ops})
        good = dict(program='a', kernels={'0': kernel({'STG.E.U16': 64}),
                                          '1': kernel({'STG.E.64': 16})})
        check = V['check_code']
        check(good, 'a', 32)
        for lane in good['kernels']:
            for op in good['kernels'][lane]['opcodes']:
                bad = deepcopy(good)
                bad['kernels'][lane]['opcodes'][op] -= 1
                with self.assertRaises(ValueError):
                    check(bad, 'a', 32)
        for program, width in [('a', 8), ('b', 32)]:
            with self.assertRaises(ValueError):
                check(good, program, width)


if __name__ == '__main__':
    unittest.main()
