"""Exercise the plain router/shared projection decision with synthetic inputs."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-moein-20261230/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


class MoeInputs(unittest.TestCase):
    def test_parent_is_joint_and_candidate_is_independent(self):
        self.assertIs(V['PARENT'], V['JOINT']['RUN'])
        self.assertEqual(V['PARENT'].WORKSPACE['joint'], V['JOINT']['WORKSPACE'])
        self.assertNotIn('moein', V['PARENT'].PROGRAM)
        self.assertEqual(V['RUN'].PROGRAM['expert'], V['PROGRAM'])
        self.assertNotEqual(V['RUN'].PROGRAM['expert'], V['PARENT'].PROGRAM['expert'])

    def test_lease_uses_joint_performance_and_current_pilot(self):
        home = f"{V['ROOT']}/moein/.q4t-work/pilot-moein/isolated-home"
        cmd = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
               f'XDG_STATE_HOME={home}/.local/state', 'python3', '-B',
               'tools/evalscope/run_acceptance.py', '--mode', 'performance',
               '--perf-lengths', '1024,4096', '--request-deadline-ms', '5400000',
               '--perf-repeats', '3', '--binary', V['RUN'].BUILD, '--model-dir', '$MODEL',
               '--qwen4-35b', '--output', '.q4t-work/pilot-moein/http', '--fixtures',
               '$ENGINE/.q4t-work/q4-35b-perf-20261229/fixtures/performance',
               '--reference', f"{V['ROOT']}/joint/.q4t-work/validation/performance/results.json",
               '--port', '4567']
        end = dict(status='OK', worker_lifetime='lease', worker_pid=10,
                   operation='shutdown', api_calls=['shutdown'])
        nvml = dict(shutdown=end, worker_pid=10, worker_reaped=True, status='OK',
                    worker_returncode=0, completed_queries=2, queries=2)
        rec = dict(nvml_session=nvml, nvml_worker_lifetime='lease', command=cmd,
                   status='COMPLETED', child_returncode=0, performance_acceptance=False,
                   lock_path='gpu-exclusive.lock', compute_backend='nvml', external_lease=False,
                   retained_samples=2, retained_samples_sha256='8' * 64)
        self.assertEqual(V['lease']('pilot-moein', pilot=rec), '4567')
        for bad in (dict(rec, retained_samples=1), dict(rec, external_lease=True),
                    dict(rec, nvml_session=dict(nvml, worker_pid=11)),
                    dict(rec, command=[s.replace('/joint/', '/inject/') for s in cmd]),
                    dict(rec, command=[*cmd[:-2], '--mtp', *cmd[-2:]])):
            with self.assertRaisesRegex(ValueError, 'GPU lease'):
                V['lease']('pilot-moein', pilot=bad)

    def test_each_stage_runs_once_in_order_within_its_budget(self):
        windows, receipts = {}, {}
        for i, (tag, limit) in enumerate((('pilot', 520), ('numeric-moein', 600),
                                           ('validation', 4800), ('natural', 1200))):
            start = 1 + 6000 * i
            end = start + limit
            windows[tag] = [dict(event='lease_acquired', pid=i + 1, monotonic=start),
                            dict(event='lease_released', pid=i + 1, monotonic=end - .01,
                                 status='COMPLETED')]
            receipts[tag] = dict(status='COMPLETED', finished=dict(pid=i + 1, monotonic=end))
        V['schedule'](windows, receipts)
        for tag in windows:
            bad = deepcopy(receipts)
            bad[tag]['finished']['monotonic'] += .01
            with self.assertRaisesRegex(ValueError, 'lease window'):
                V['schedule'](windows, bad)
            del bad[tag]
            with self.assertRaisesRegex(ValueError, 'lease stages'):
                V['schedule'](windows, bad)
        for event in windows['validation']:
            event['monotonic'] -= 6000
        receipts['validation']['finished']['monotonic'] -= 6000
        with self.assertRaisesRegex(ValueError, 'lease order'):
            V['schedule'](windows, receipts)

    def test_live_capabilities_must_match_their_own_logs(self):
        lines = ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                 '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        tags = ('pilot-moein', 'small', 'long', 'performance', 'natural')
        logs = {tag: f'{i:064x}' for i, tag in enumerate(tags)}
        records = {k: dict(server_log_sha256=v, lines=lines) for k, v in logs.items()}
        V['capabilities'](records, logs)
        for tag in tags:
            bad = deepcopy(records)
            bad[tag]['lines'] = [lines[0], lines[1].replace('mtp=0', 'mtp=1')]
            with self.assertRaises(ValueError):
                V['capabilities'](bad, logs)
        with self.assertRaises(ValueError):
            V['capabilities'](records, dict(logs, natural=logs['small']))

    def test_do_not_hide_first_token_changes(self):
        a, b = series(1, 10), series(.99, 9.7)
        b[0] = series(1.01, 9.7)[0]
        for n, pilot in [(6, True), (15, False)]:
            gains = V['compare'](a[:n], b[:n], pilot=pilot)
            self.assertEqual([round(v) for v in gains[1024]['first_delta_ms']], [10, -10, -10])

    def test_threshold_applies_independently_at_every_length(self):
        a, b = series(1, 10), series(.99, 9.7)
        V['compare'](a, b)
        for i in range(0, 15, 3):
            bad = deepcopy(b)
            bad[i:i+3] = series(.97, 9.81)[i:i+3]
            with self.assertRaisesRegex(ValueError, 'ordinary decode'):
                V['compare'](a, bad)
            if i < 6:
                with self.assertRaisesRegex(ValueError, 'ordinary decode'):
                    V['compare'](a[:6], bad[:6], pilot=True)

    def test_200k_first_request_stops_despite_better_median(self):
        a, b = series(1, 10), series(.9, 9.4)
        b[12] = series(1.7, 9.4)[12]
        with self.assertRaisesRegex(ValueError, 'first request'):
            V['compare'](a, b)

    def test_report_stop_before_opening_absent_natural_evidence(self):
        a, b = series(1, 10), series(.9, 9.4)
        b[12] = series(1.7, 9.4)[12]
        steps = []
        with patch.dict(V['verify'].__globals__,
                        pilot=lambda: steps.append('pilot'),
                        contracts=lambda: steps.append('contracts'),
                        validation=lambda: V['compare'](a, b)), \
                patch.object(V['RUN'], 'read', side_effect=FileNotFoundError), \
                patch('builtins.print'):
            with self.assertRaisesRegex(ValueError, 'first request'):
                V['verify']()
            self.assertEqual(steps, ['pilot', 'contracts'])

    def test_median_and_identities_cannot_drift(self):
        a, b = series(1, 10), series(.99, 9.4)
        for i, update in ((5, dict(output_sha256='7' * 64)), (7, dict(cache=[])),
                          (8, dict(actual_output=255)), (13, dict(decode_tps=66.))):
            bad = deepcopy(b)
            bad[i].update(update)
            with self.assertRaises(ValueError):
                V['compare'](a, bad)
        b[1:3] = series(1.7, 9.4)[1:3]
        with self.assertRaisesRegex(ValueError, 'median end-to-end'):
            V['compare'](a, b)

    def test_new_projection_group_and_previous_checks_are_required(self):
        lines = ['expert_decode=pass layers=3 lanes=6144',
                 'layers=40 slots=2 first=11751 second=13 decode_equal=1']
        inputs = dict(captures={str(i): 'a' * 64 for i in range(45)},
                      comparison=dict(logits_l2=.15, decode_l2=.14))
        obs = dict(inputs, binary=V['CAPTURE'], capture=['ordered_projection=pass cases=24', *lines])
        parent = dict(inputs, binary=V['JOINT']['CAPTURE'],
                      capture=['ordered_projection=pass cases=23', *lines])
        qsa = dict(binary=V['QSA'],
                   result='35B QSA passed 3 seeds, 25 lengths, single and paired slots')
        V['numeric'](obs, parent, qsa)
        for bad in (dict(obs, capture=parent['capture']), dict(obs, captures={}),
                    dict(obs, binary=parent['binary']), dict(obs, capture=obs['capture'][:-1])):
            with self.assertRaises(ValueError):
                V['numeric'](bad, parent, qsa)
        with self.assertRaises(ValueError):
            V['numeric'](obs, parent, dict(qsa, result='passed'))
        inputs['comparison']['decode_l2'] = .150001
        with self.assertRaises(ValueError):
            V['numeric'](obs, parent, qsa)

    def test_natural_gains_and_external_comparison_are_independent(self):
        rows = [dict(entry='prompt', input_sha256=str(i), q4t=dict(output_sha256='e' * 64))
                for i in range(15)]
        a, b = [dict(rows=deepcopy(rows), server=dict(quota=dict(peak_bytes=42)),
                     q4t={n: dict(first_s=t, elapsed_s=e, decode_tps=d)
                          for n in ('1024', '4096', '16384')})
                for t, e, d in ((1, 11, 25), (1.01, 10.85, 25.5))]
        with ExitStack() as stack:
            for program in (V['PARENT'], V['RUN']):
                stack.enter_context(patch.object(program, 'reference_report', return_value=True))
            stack.enter_context(patch.object(V['STAGING']['RUN'], 'read', return_value='plain'))
            stack.enter_context(patch.dict(V['STAGING'], plain=lambda: None,
                                           plain_summary=lambda r, p: (r, p is b)))
            first, reference = V['natural'](a, b)
            self.assertEqual(reference, ('plain', True))
            self.assertTrue(all(round(value) == 10 for value in first.values()))
            for n in a['q4t']:
                for k in ('elapsed_s', 'decode_tps'):
                    bad = deepcopy(b)
                    bad['q4t'][n][k] = a['q4t'][n][k]
                    with self.assertRaisesRegex(ValueError, 'ordinary natural'):
                        V['natural'](a, bad)
            b['rows'][1]['q4t']['output_sha256'] = 'c' * 64
            with self.assertRaisesRegex(ValueError, 'identity'):
                V['natural'](a, b)


if __name__ == '__main__':
    unittest.main()
