"""Check that the GDN study retains its failure and the ordinary path."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-rounding-20261231/verify.py'))


def lines():
    return [f'[gdn-observe] {i} 4074 {n} 12 18 0 25 0 50 0 -1 0'
            for i in range(40) if i % 4 != 3 for n in (8192, 4096)]


def sample():
    def row(n):
        return dict(status='OK', pids=[], worker_lifetime='lease', operation='query',
                    worker_pid=77, request_id=f'{n:032x}', monotonic=n,
                    api_calls=(['import_pynvml', 'init'] if n == 1 else []) +
                    ['device_count', 'handle[0]', 'compute_v3[0]'],
                    device_count=1, process_memory=[])

    shutdown = dict(row(3), operation='shutdown', api_calls=['shutdown'])
    session = dict(worker_pid=77, worker_reaped=True, worker_returncode=0,
                   status='OK', completed_queries=2, queries=2, shutdown=shutdown)
    rec = dict(compute_backend='nvml', external_lease=False, status='COMMAND_FAILED',
               performance_acceptance=False, nvml_session=session, retained_samples=2,
               lock_path='gpu-exclusive.lock', nvml_worker_lifetime='lease')
    return rec, [row(1), row(2)]


class Rounding(unittest.TestCase):
    def test_strict_trajectory(self):
        rows = lines()
        rows[44] = '[gdn-observe] 29 4074 8192 12 18 1 25 0 50 0 26545312 0'
        counts, failures = V['observe'](rows)
        self.assertEqual(counts['size'], 1501839360)
        self.assertEqual(failures, [(29, 8192, 3240, 3232)])

    def test_missing_duplicate_or_swapped_projection(self):
        rows = lines()
        for altered in (rows[1:], rows + [rows[-1]], [rows[1], *rows[1:]],
                        [rows[1], rows[0], *rows[2:]]):
            with self.assertRaises(ValueError):
                V['observe'](altered)

    def test_range_can_only_rescue_selected_errors(self):
        for tail in ['18 1 18 0 50 0 3 0', '18 0 25 1 50 0 -1 0', '18 0 25 0 50 0 -1 1',
                     '18 1 25 0 50 0 -1 0', '18 0 25 0 50 0 7 0', '11 0 25 0 50 0 -1 0']:
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                V['observe']([f'[gdn-observe] 0 4074 8192 12 {tail}', *lines()[1:]])

    def test_counterexample_must_survive(self):
        case = dict(index=0, estimate=1.0040282, observed=1.0078125, expected=1)
        V['counterexample'](case)
        for key, value in [('expected', 1.0078125), ('observed', 1), ('estimate', 1.00390625)]:
            with self.assertRaises(ValueError):
                V['counterexample'](dict(case, **{key: value}))

    def test_screen_never_counts_as_strict_observer_or_speculation(self):
        tag = V['PILOT']
        source, workspace, binary = V['IDENTITY'][tag]
        data = dict(binary=binary, workspace=workspace, server_log_sha256='a'*64)
        log = dict(source=source, workspace=workspace, server_log_sha256='a'*64,
                   study=[V['SCREEN']], projections=V['BASE']['ARENA']['PROJECTIONS'],
                   lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                          '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'])
        V['mode'](tag, log, data)
        with self.assertRaises(ValueError):
            V['mode'](V['OBSERVE'], log, data)
        for index in range(2):
            bad = deepcopy(log)
            bad['lines'][index] = bad['lines'][index].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                V['mode'](tag, bad, data)
        with self.assertRaises(ValueError):
            V['mode'](tag, dict(log, study=[]), data)

    def test_failed_child_still_needs_fresh_monitoring(self):
        rec, samples = sample()
        V['monitor'](rec, samples, 0, 3, 2)
        self.assertEqual(rec['status'], 'COMMAND_FAILED')
        for key, value in [('api_calls', []), ('worker_pid', 88), ('monotonic', 1),
                           ('request_id', samples[0]['request_id']), ('status', 'TIMEOUT')]:
            bad = [samples[0], dict(samples[1], **{key: value})]
            with self.subTest(key=key), self.assertRaises(ValueError):
                V['monitor'](rec, bad, 0, 3, 2)
        rec['nvml_session']['worker_reaped'] = False
        with self.assertRaises(ValueError):
            V['monitor'](rec, samples, 0, 3, 2)

    def test_failed_median_and_digest_are_separate_gates(self):
        before = [dict(length=n, ttft=1., latency=10., output_sha256='a', decode_tps=30.)
                  for n in (1024, 4096) for _ in range(3)]
        after = [dict(r, latency=9., ttft=.9) for r in before]
        after[-1]['latency'] = after[-2]['latency'] = 10.1
        after[3]['output_sha256'] = 'b'
        with redirect_stdout(io.StringIO()):
            self.assertEqual(V['decisions'](before, after), [(4096, 'total'), (4096, 'output')])


if __name__ == '__main__':
    unittest.main()
