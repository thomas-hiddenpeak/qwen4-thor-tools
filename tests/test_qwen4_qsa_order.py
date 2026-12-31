"""Independent controls for the ordinary sparse attention replay."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-qsa-order-20261231/verify.py'))


class AttentionChecks(unittest.TestCase):
    def test_timeline_uses_union_and_strict_gap_boundary(self):
        rows = [(0, 10, 'copy'), (5, 32, 'kernel'), (7, 15, 'copy'),
                (10032, 10050, 'kernel'), (20051, 20062, 'ProjectStored')]
        times, counts, durations = V['window'](0, 20062, rows)
        self.assertEqual(times, [20062, 61, 20001, 10001])
        self.assertEqual(counts['copy'], 2)
        self.assertEqual(sum(durations.values()), 74)

    def test_windows_cannot_hide_gaps_or_straddle_an_anchor(self):
        for rows in ([(0, 4, 'ProjectStored'), (4, 9, 'copy')],
                     [(0, 9, 'copy')],
                     [(0, 5, 'ProjectStored'), (6, 9, 'ProjectStored')],
                     [(6, 8, 'copy'), (1, 9, 'ProjectStored')],
                     [(0, 10, 'copy'), (5, 9, 'ProjectStored')]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                V['window'](0, 9, rows)

    def test_failed_trace_is_never_performance_evidence(self):
        lease = {'status': 'COMMAND_FAILED', 'child_returncode': 1}
        quota = dict(event='server_destroyed', enabled=True, poisoned=False, peak_bytes=25550820640,
                     live_bytes=0, pending_bytes=0, charged_bytes=0, unknown_bytes=0, entries=0,
                     byte_rejections=0, entry_rejections=0, stream_rejections=0,
                     contract_failures=0, backend_failures=0)
        release = dict(event='finalized', status='PASS', count=1289,
                       allocated=1289, freed=1289, release_unknown=0)
        start = [dict(release, event=k) for k in ('prepared', 'startup_complete')]
        run = dict(exit=0, shutdown=dict(launcher=0, shutdown=0), quota=quota,
                   driver_error='ValueError: not enough values to unpack (expected 1, got 0)',
                   exit_mtime_ns=1, log_mtime_ns=2, lease_mtime_ns=3, reservation=start + [release])
        V['trace_status'](lease, lease, run)
        for changed in (dict(run, quota=dict(quota, charged_bytes=1)),
                        dict(run, reservation=start + [dict(release, freed=1288)]),
                        dict(run, log_mtime_ns=3), dict(run, driver_error='')):
            with self.assertRaises(ValueError):
                V['trace_status'](lease, lease, changed)
        with self.assertRaises(ValueError):
            V['trace_status'](dict(lease, status='COMPLETED'), lease, run)

    def test_single_row_results_cannot_certify_pipeline(self):
        rows = ['35B QSA passed 3 seeds, 25 lengths, single and paired slots',
                'ordered rows=300 outputs=1228800 guards=pass scratch=2394240']
        V['check_probe']('qsaorder', rows)
        with self.assertRaises(ValueError):
            V['check_probe']('qsapipe', rows)
        rows.insert(1, 'pipelined rows=150 outputs=614400 guards=pass')
        V['check_probe']('qsapipe', rows)
        rows[-1] = rows[-1].replace('pass', 'failed')
        with self.assertRaises(ValueError):
            V['check_probe']('qsapipe', rows)

    def test_positive_decode_cannot_cancel_cold_or_individual_miss(self):
        def rows(first, speed, end):
            return [dict(length=1024, ttft=first, decode_tps=speed, latency=x, cache=[])
                    for x in end]
        before = rows(1., 32., [9., 9., 9.])
        after = rows(1.000412, 34., [8., 9., 8.])
        result = {'1024': V['PREV']['verdict'](1024, before, after)}
        self.assertEqual(V['PRIOR']['misses'](result, True),
                         {'1024': ['uncached first token', 'individual total']})

    def test_only_real_shared_hits_within_first_token_window(self):
        event = dict(event='restore', source='shared', prefix=204788, ms=9200,
                     layout='target', error='none')
        sample = dict(ttft=9.5, latency=17., cache=[event])
        self.assertEqual(V['restore_times'](sample, 204788), [9200, 300, 7500])
        for update in (dict(prefix=0), dict(ms=9500), dict(ms=float('nan')),
                       dict(source='session'), dict(error='timeout')):
            with self.assertRaises(ValueError):
                V['restore_times'](dict(sample, cache=[dict(event, **update)]), 204788)

    def test_failed_200k_median_blocks_further_timing(self):
        with self.assertRaisesRegex(ValueError, 'preserve 200K'):
            V['verify_stop']([], [], [])
        with self.assertRaisesRegex(ValueError, 'scope'):
            V['inventory'](['performance.json', 'natural.json'], {'performance.json'})
