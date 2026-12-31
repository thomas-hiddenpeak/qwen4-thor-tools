"""Guard the non-speculative 35B normalization pilot and its rejection."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-norm-read-20261231/verify.py'))


class NormRead(unittest.TestCase):
    def test_kernel_memory_order(self):
        check = V['check_memory']

        def kernel(ld, st, before, barrier):
            return dict(load_count=ld, store_count=st, loads_before_store=before,
                        loads_before_barrier=barrier, shared=1536, stack=0, local=0)

        for trial, plain, gated in [
            (False, kernel(32, 16, 17, 16), kernel(64, 32, 3, 48)),
            (True, kernel(32, 16, 32, 32), kernel(49, 32, 49, 49)),
        ]:
            report = dict(program='a', kernels={'0': plain, '1': gated})
            check(report, 'a', trial=trial)
            for branch, values in report['kernels'].items():
                for key in values:
                    bad = deepcopy(report)
                    bad['kernels'][branch][key] += 1
                    with self.subTest(trial=trial, branch=branch, key=key), self.assertRaises(ValueError):
                        check(bad, 'a', trial=trial)
            for program, mode in [('b', trial), ('a', not trial)]:
                with self.assertRaises(ValueError):
                    check(report, program, trial=mode)

    def test_ordinary_request_and_effective_mode_required(self):
        c = V['CHECK']
        source, workspace, program = V['CANDIDATE']
        data = dict(workspace=workspace, binary=program, rows=[], server_log_sha256='log',
                    server=dict(argv=['--no-mtp'], effective_q4t_environment={}, removed_environment=[]))
        modes = dict(source=source, workspace=workspace, server_log_sha256='log',
                     projections=list(c.BASE['ARENA']['PROJECTIONS']),
                     storage=[c.PRIOR['STORAGE'] + '0'], preallocated=[],
                     lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                            '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'])
        c.ordinary('normread', data, modes)
        for i in (0, 1):
            bad = deepcopy(modes)
            bad['lines'][i] = bad['lines'][i].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                c.ordinary('normread', data, bad)
        data['server']['argv'] = []
        with self.assertRaises(ValueError):
            c.ordinary('normread', data, modes)

    def test_warm_median_cannot_hide_cold_failure(self):
        def rows(first, other, total, rate):
            return [dict(length=4096, ttft=f, latency=t, decode_tps=rate)
                    for f, t in [(first, total), (0.1, other), (0.1, other)]]
        result = V['PREV']['verdict'](4096, rows(4., 9., 12., 31.), rows(4.5, 8., 12.01, 34.))
        self.assertEqual(result['misses'], ['uncached first token', 'first total'])
        missed = V['PRIOR']['misses']({'1024': dict(misses=[], total_ms=[-1.] * 3),
                                        '4096': result}, True)
        V['decision'](missed)
        for reason in missed['4096']:
            bad = deepcopy(missed)
            bad['4096'].remove(reason)
            with self.assertRaises(ValueError):
                V['decision'](bad)

    def test_individual_tie_fails(self):
        missed = V['PRIOR']['misses']({'4096': dict(misses=[], total_ms=[-5., 0., -2.])}, True)
        self.assertEqual(missed, {'4096': ['individual total']})


if __name__ == '__main__':
    unittest.main()
