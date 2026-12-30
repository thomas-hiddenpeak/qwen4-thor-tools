"""Counterexamples for the ordinary-generation 35B combined experiment."""

from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-balance-20261231/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


def inputs():
    a, b = series(1., 10.), series(.91, 9.)
    for r in b:
        for event in r['cache']:
            if event['event'] == 'save':
                event['ms'] = .8
    return a, b


def time(row, first, rest):
    row.update(ttft=first, latency=first + rest, decode_tps=255 / rest)
    t = row['timing']
    t['end_monotonic_seconds'] = t['start_monotonic_seconds'] + row['latency']


def mode():
    log = dict(source=V['SOURCE'], workspace=V['WORKSPACE'], server_log_sha256='f' * 64,
               lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                      '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'],
               projections=list(V['ARENA']['PROJECTIONS']))
    data = dict(binary=V['PROGRAM'], workspace=log['workspace'], server_log_sha256='f' * 64)
    return data, log


def metrics(first, rate, total):
    return {n: dict(first_s=first, decode_tps=rate, elapsed_s=total)
            for n in ('1024', '4096', '16384')}


class Balance(unittest.TestCase):
    def test_natural_window_includes_warmups_and_all_tiers(self):
        rows = [dict(q4t=dict(elapsed_s=10.)) for _ in range(15)]
        events = [dict(monotonic=1.), dict(monotonic=151.)]
        V['natural_window'](rows, events)
        with self.assertRaisesRegex(ValueError, 'exceed'):
            V['natural_window'](rows[2:], events)
        rows[0]['q4t']['elapsed_s'] += .01
        with self.assertRaisesRegex(ValueError, 'exceed'):
            V['natural_window'](rows, events)

    def test_both_partial_syscall_counts_required(self):
        marker = 'worker_short_count requested=8388608 returned=4194304 file_size=4194304'
        lines = [marker, '[PASS] prefix_real_short_count_does_not_return_digest',
                 marker, '[PASS] prefix_real_short_count_does_not_publish_snapshot',
                 '2 tests, 2 passed, 0 failed, 0 skipped']
        V['short_writes'](lines)
        for i in (0, 2):
            for edit in ['', marker.replace('returned=4194304', 'returned=8388608'),
                         marker.replace('file_size=4194304', 'file_size=0')]:
                with self.assertRaisesRegex(ValueError, 'short write'):
                    V['short_writes'](lines[:i] + [edit] + lines[i + 1:])

    def test_private_program_bindings(self):
        for k in ('ARENA', 'JOINT'):
            self.assertNotEqual(V[k]['PROGRAM'], V['PROGRAM'])
            self.assertEqual(V[k]['RUN'].PROGRAM['expert'], V[k]['PROGRAM'])
        self.assertEqual(V['RUN'].PROGRAM['expert'], V['PROGRAM'])
        self.assertNotIn('balance', V['PARENT'].PROGRAM)

    def test_no_speculation_requested_or_effective(self):
        data, log = mode()
        V['mode'](data, log)
        for i in (0, 1):
            changed = deepcopy(log)
            changed['lines'][i] = changed['lines'][i].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                V['mode'](data, changed)
        for edit in [dict(workspace='1' * 40), dict(source='1' * 40),
                     dict(server_log_sha256='0' * 64), dict(projections=log['projections'][2:])]:
            with self.assertRaises(ValueError):
                V['mode'](data, dict(log, **edit))
        with self.assertRaises(ValueError):
            V['mode'](dict(data, binary=V['ARENA']['PROGRAM']), log)

    def test_five_tiers_do_not_pool_prompt_and_decode(self):
        a, b = inputs()
        self.assertEqual(V['measure'](a, b, pilot=False)['misses'], [])
        for i, n in enumerate(V['ARENA']['TIERS']):
            changed = deepcopy(b)
            for r in changed[3 * i:3 * i + 3]:
                time(r, r['ttft'], 9.6)
            self.assertEqual(V['measure'](a, changed, pilot=False)['misses'], [[n, 'decode']])
            changed = deepcopy(b)
            for r in changed[3 * i:3 * i + (3 if i == 0 else 1)]:
                time(r, .951, 9.)
            self.assertEqual(V['measure'](a, changed, pilot=False)['misses'],
                             [[n, 'cold first token']])

    def test_median_and_first_total_must_both_improve(self):
        a, b = inputs()
        time(b[3], .90, 10.11)
        self.assertEqual(V['measure'](a[:6], b[:6], pilot=True)['misses'],
                         [[4096, 'first total']])
        time(b[3], .90, 9.)
        for r in b[4:6]:
            time(r, 1.4, 9.)
        self.assertEqual(V['measure'](a[:6], b[:6], pilot=True)['misses'],
                         [[4096, 'median total']])

    def test_preserve_44k_save_condition(self):
        a, b = inputs()
        b[9]['cache'][-1]['ms'] = .800001
        self.assertEqual(V['measure'](a, b, pilot=False)['misses'], [[45056, '44K prefix save']])
        for bad in [0, 920, float('nan')]:
            b[9]['cache'][-1]['ms'] = bad
            with self.assertRaises(ValueError):
                V['measure'](a, b, pilot=False)

    def test_cannot_switch_to_short_or_unmatched_rows(self):
        a, b = inputs()
        for change in [dict(prompt_sha256='a' * 64), dict(output_sha256='b' * 64),
                       dict(cache=[]), dict(actual_output=255)]:
            bad = deepcopy(b)
            bad[-1].update(change)
            with self.assertRaises(ValueError):
                V['measure'](a, bad, pilot=False)

    def test_decision_uses_plain_reference_and_rejects_each_regression(self):
        a = dict(q4t=metrics(1., 26., 11.))
        b = dict(q4t=metrics(.95, 27.4, 10.3), reference=metrics(2., 13., 22.))
        plain = dict(plain=metrics(.25, 42., 6.4))
        report = V['natural_result'](a, b, plain)
        self.assertEqual(report['misses'], [])
        ratios = report['changes']['1024']['relative_to_vllm']
        self.assertGreater(ratios['first_s'], 3.)
        self.assertGreater(ratios['elapsed_s'], 1.)
        self.assertLess(ratios['decode_tps'], 1.)
        del b['reference']
        self.assertEqual(V['natural_result'](a, b, plain), report)
        for metric, value, reason in [('first_s', .951, 'first token'), ('decode_tps', 27., 'decode'),
                                      ('elapsed_s', 11., 'total')]:
            bad = deepcopy(b)
            bad['q4t']['16384'][metric] = value
            self.assertEqual(V['natural_result'](a, bad, plain)['misses'], [['16384', reason]])

    def test_failure_excludes_a_followup_natural_run(self):
        names = [V['PILOT'], 'small', 'long', 'performance']
        logs = {k: dict(server_log_sha256=str(i) * 64) for i, k in enumerate(names)}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            V['check_scope'](root, logs, [[204800, 'decode']])
            with self.assertRaises(ValueError):
                V['check_scope'](root, logs, [])
            for part in ('', '-result', '-window', '-lease'):
                (root / f'natural{part}.json').touch()
            with self.assertRaisesRegex(ValueError, 'past stop'):
                V['check_scope'](root, logs, [[45056, '44K prefix save']])
            logs['natural'] = dict(server_log_sha256='f' * 64)
            V['check_scope'](root, logs, [])
            logs['performance'] = logs['small']
            with self.assertRaisesRegex(ValueError, 'startup'):
                V['check_scope'](root, logs, [])

    def test_lease_is_bound_to_program_and_drain(self):
        d = f"{V['ARENA']['ROOT']}/balance/.q4t-work/validation/isolated-home"
        cmd = ['env', f'HOME={d}', f'XDG_CACHE_HOME={d}/.cache', f'XDG_STATE_HOME={d}/.local/state',
               'python3', '-IB', f"{V['ARENA']['ROOT']}/full-balance.py", V['PROGRAM'],
               '--port', '4567']
        shutdown = dict(worker_lifetime='lease', worker_pid=7, status='OK',
                        operation='shutdown', api_calls=['shutdown'])
        session = dict(shutdown, shutdown=shutdown, worker_reaped=True, worker_returncode=0,
                       queries=5, completed_queries=5)
        record = dict(command=cmd, status='COMPLETED', child_returncode=0,
                      performance_acceptance=False, compute_backend='nvml',
                      external_lease=False, lock_path='gpu-exclusive.lock',
                      nvml_worker_lifetime='lease', nvml_session=session,
                      retained_samples=5, retained_samples_sha256='e' * 64)
        self.assertEqual(V['lease']('validation', record), '4567')
        for change in [dict(command=cmd[:-3] + [V['ARENA']['PROGRAM']] + cmd[-2:]),
                       dict(retained_samples=4), dict(command=cmd + ['--mtp']),
                       dict(external_lease=True), dict(nvml_session=dict(session, worker_reaped=False))]:
            with self.assertRaises(ValueError):
                V['lease']('validation', dict(record, **change))

    def test_new_projection_and_exact_captures_are_required(self):
        a = dict(binary=V['ARENA']['CAPTURE'], capture=['ordered_projection=pass cases=26', 'tail'],
                 captures={str(n): n for n in range(45)}, comparison=dict(logits_l2=.14, decode_l2=.15))
        b = dict(a, binary=V['CAPTURE'], capture=['ordered_projection=pass cases=27', 'tail'])
        V['numeric'](b, a)
        for edit in [dict(capture=a['capture']), dict(binary=a['binary']), dict(captures={}),
                     dict(comparison=dict(logits_l2=.14, decode_l2=.151))]:
            with self.assertRaises(ValueError):
                V['numeric'](dict(b, **edit), a)


if __name__ == '__main__':
    unittest.main()
