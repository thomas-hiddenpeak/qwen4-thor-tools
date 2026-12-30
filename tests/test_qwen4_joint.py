"""Attribution and safety guards for the ordinary 35B combined projection run."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-joint-20261230/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


class JointInputs(unittest.TestCase):
    def test_each_server_reports_ordinary_mode_in_its_own_log(self):
        lines = ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                 '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        tags = ('pilot-joint', 'small', 'long', 'performance', 'natural')
        logs = {k: f'{i:064x}' for i, k in enumerate(tags)}
        records = {k: dict(server_log_sha256=v, lines=lines) for k, v in logs.items()}
        V['capabilities'](records, logs)
        for tag in tags:
            bad = deepcopy(records)
            bad[tag]['lines'] = [lines[0], lines[1].replace('mtp=0', 'mtp=1')]
            with self.assertRaises(ValueError):
                V['capabilities'](bad, logs)
            del bad[tag]
            with self.assertRaises(ValueError):
                V['capabilities'](bad, logs)
        with self.assertRaises(ValueError):
            V['capabilities'](records, dict(logs, natural=logs['small']))
        with self.assertRaises(ValueError):
            V['capabilities'](records, dict(logs, long='f' * 64))

    def receipt(self, cmd):
        end = dict(status='OK', worker_lifetime='lease', worker_pid=10,
                   operation='shutdown', api_calls=['shutdown'])
        nvml = dict(shutdown=end, worker_pid=10, worker_reaped=True, status='OK',
                    worker_returncode=0, completed_queries=2, queries=2)
        return dict(nvml_session=nvml, nvml_worker_lifetime='lease', command=cmd,
                    status='COMPLETED', child_returncode=0, performance_acceptance=False,
                    lock_path='gpu-exclusive.lock', compute_backend='nvml', external_lease=False,
                    retained_samples=2, retained_samples_sha256='8' * 64)

    def test_lease_worker_and_driver_must_match(self):
        home = f"{V['ROOT']}/joint/.q4t-work/validation/isolated-home"
        cmd = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
               f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
               f"{V['ROOT']}/full-joint.py", V['PROGRAM'], '--port', '4444']
        receipt = self.receipt(cmd)
        end = receipt['nvml_session']['shutdown']
        nvml = receipt['nvml_session']
        with patch.object(V['RUN'], 'read', return_value=receipt):
            V['lease']('validation')
            for k, v in (('external_lease', True), ('retained_samples', 1),
                         ('command', [*cmd[:-3], 'other-binary', *cmd[-2:]]),
                         ('nvml_session', dict(nvml, shutdown=dict(end, worker_pid=11)))):
                with patch.dict(receipt, {k: v}), self.assertRaisesRegex(ValueError, 'GPU lease'):
                    V['lease']('validation')

    def test_pilot_driver_must_use_the_measured_parent(self):
        home = f"{V['ROOT']}/joint/.q4t-work/pilot-joint/isolated-home"
        cmd = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
               f'XDG_STATE_HOME={home}/.local/state', 'python3', '-B',
               'tools/evalscope/run_acceptance.py', '--mode', 'performance',
               '--perf-lengths', '1024,4096', '--request-deadline-ms', '5400000',
               '--perf-repeats', '3', '--binary', V['RUN'].BUILD, '--model-dir', '$MODEL',
               '--qwen4-35b', '--output', '.q4t-work/pilot-joint/http', '--fixtures',
               '$ENGINE/.q4t-work/q4-35b-perf-20261229/fixtures/performance',
               '--reference', f"{V['ROOT']}/inject/.q4t-work/validation/performance/results.json",
               '--port', '4567']
        receipt = self.receipt(cmd)
        self.assertEqual(V['lease']('pilot-joint', pilot=receipt), '4567')
        cmd[-3] = cmd[-3].replace('/inject/', '/quad/')
        with self.assertRaisesRegex(ValueError, 'GPU lease'):
            V['lease']('pilot-joint', pilot=receipt)
        self.assertNotIn('joint', V['PARENT'].PROGRAM)
        self.assertEqual(V['PARENT'].PROGRAM['expert'], V['INJECT']['PROGRAM'])

    def test_all_evalscope_requests_must_fit_the_same_lease(self):
        start = dict(event='lease_acquired', pid=7, monotonic=1)
        stop = dict(event='lease_released', pid=7, monotonic=8, status='COMPLETED')
        record = dict(status='COMPLETED', finished=dict(pid=7, monotonic=9))
        rows = [dict(timing=dict(start_monotonic_seconds=t, end_monotonic_seconds=t + 1))
                for t in (2, 4, 6)]
        check = V['check_window']
        check([start, stop], record, 8, rows)
        for a, b, r, limit, batch in (
                (dict(start, monotonic=3), stop, record, 8, rows),
                (start, dict(stop, monotonic=6), record, 8, rows),
                (start, dict(stop, pid=8), record, 8, rows),
                (start, stop, dict(record, finished=dict(pid=7, monotonic=6)), 8, rows),
                (start, stop, record, 7, rows),
                (start, stop, record, 8, [rows[1], rows[0], rows[2]])):
            with self.assertRaises(ValueError):
                check([a, b], r, limit, batch)

    def schedule(self):
        windows, receipts = {}, {}
        for i, (name, limit) in enumerate((('pilot', 520), ('numeric-joint', 600),
                                           ('validation', 4800), ('natural', 1200))):
            start = 20001 + 6000 * i
            end = start + limit
            windows[name] = [dict(event='lease_acquired', pid=i + 1, monotonic=start),
                             dict(event='lease_released', pid=i + 1, monotonic=end - .01,
                                  status='COMPLETED')]
            receipts[name] = dict(status='COMPLETED', finished=dict(pid=i + 1, monotonic=end))
        return windows, receipts

    def test_every_stage_has_its_own_deadline(self):
        windows, receipts = self.schedule()
        V['schedule'](windows, receipts)
        for tag in windows:
            bad = deepcopy(receipts)
            bad[tag]['finished']['monotonic'] += .01
            with self.assertRaisesRegex(ValueError, 'lease window'):
                V['schedule'](windows, bad)
        del receipts['numeric-joint']
        with self.assertRaisesRegex(ValueError, 'lease stages'):
            V['schedule'](windows, receipts)

    def test_reject_overlapping_and_reordered_leases(self):
        windows, receipts = self.schedule()
        for earlier, later in zip(list(windows)[:-1], list(windows)[1:], strict=True):
            for offset in (.01, 10000):
                bad, records = deepcopy(windows), deepcopy(receipts)
                shift = (bad[later][0]['monotonic']
                         - records[earlier]['finished']['monotonic'] + offset)
                for event in bad[later]:
                    event['monotonic'] -= shift
                records[later]['finished']['monotonic'] -= shift
                with self.assertRaisesRegex(ValueError, "lease order"):
                    V['schedule'](bad, records)

    def test_measured_parent_remains_the_qualified_injection(self):
        self.assertIs(V['PARENT'], V['INJECT']['RUN'])
        self.assertIsNot(V['PARENT'], V['GDN']['RUN'])
        self.assertEqual(V['PARENT'].WORKSPACE['inject'], V['INJECT']['WORKSPACE'])
        self.assertNotIn('joint', V['GDN']['RUN'].WORKSPACE)

    def test_pilot_protects_first_token_even_with_faster_decoding(self):
        a, b = series(1, 10), series(.99, 9.4)
        V['compare'](a[:6], b[:6], pilot=True)
        for i in (0, 3):
            bad = deepcopy(b)
            bad[i] = series(1, 9.4)[i]
            with self.assertRaisesRegex(ValueError, 'uncached pilot'):
                V['compare'](a[:6], bad[:6], pilot=True)

    def test_keep_first_token_delta_and_identity_at_every_length(self):
        a, b = series(1, 10), series(.99, 9.4)
        b[1] = series(1.01, 9.4)[1]
        gains = V['compare'](a, b)
        self.assertEqual(list(gains), V['TIERS'])
        self.assertEqual([round(x) for x in gains[1024]['first_delta_ms']], [-10, 10, -10])
        for i, update in ((5, dict(output_sha256='7' * 64)), (7, dict(cache=[])),
                          (8, dict(actual_output=255)), (13, dict(decode_tps=66.))):
            bad = deepcopy(b)
            bad[i].update(update)
            with self.assertRaises(ValueError):
                V['compare'](a, bad)

    def test_pilot_and_full_each_require_five_percent(self):
        a, b = series(1, 10), series(.9, 9.4)
        with self.assertRaises(ValueError):
            V['compare'](a[:6], b[:6])
        for i in range(0, len(a), 3):
            bad = deepcopy(b)
            bad[i:i + 3] = series(.9, 9.53)[i:i + 3]
            with self.assertRaisesRegex(ValueError, 'ordinary decode'):
                V['compare'](a, bad)
            if i < 6:
                with self.assertRaisesRegex(ValueError, 'ordinary decode'):
                    V['compare'](a[:6], bad[:6], pilot=True)

    def test_200k_first_request_cannot_hide_behind_median(self):
        a, b = series(1, 10), series(.9, 9.4)
        b[12] = series(1.7, 9.4)[12]
        with self.assertRaisesRegex(ValueError, 'end-to-end time'):
            V['compare'](a, b)
        b[12] = series(.9, 9.4)[12]
        for i in (1, 2):
            b[i] = series(1.7, 9.4)[i]
        with self.assertRaisesRegex(ValueError, 'end-to-end time'):
            V['compare'](a, b)

    def test_required_projection_and_expert_cases(self):
        lines = ['expert_decode=pass layers=3 lanes=6144',
                 'layers=40 slots=2 first=11751 second=13 decode_equal=1']
        inputs = dict(captures={str(i): 'a' * 64 for i in range(45)},
                      comparison=dict(logits_l2=.15, decode_l2=.14))
        obs = dict(inputs, binary=V['CAPTURE'], capture=['ordered_projection=pass cases=23', *lines])
        parent = dict(inputs, binary=V['INJECT']['CAPTURE'],
                      capture=['ordered_projection=pass cases=17', *lines])
        qsa = dict(binary=V['QSA'],
                   result='35B QSA passed 3 seeds, 25 lengths, single and paired slots')
        V['numeric'](obs, parent, qsa)
        for bad in [dict(obs, capture=parent['capture']), dict(obs, captures={}),
                    dict(obs, binary=parent['binary'])]:
            with self.assertRaises(ValueError):
                V['numeric'](bad, parent, qsa)
        with self.assertRaises(ValueError):
            V['numeric'](obs, parent, dict(qsa, result='passed'))
        inputs['comparison']['logits_l2'] = .150001
        with self.assertRaises(ValueError):
            V['numeric'](obs, parent, qsa)

    def test_ordinary_target_and_plain_reference_are_separate(self):
        rows = [dict(entry='prompt', input_sha256=str(i), q4t=dict(output_sha256='e' * 64))
                for i in range(15)]
        a, b = [dict(rows=deepcopy(rows), server=dict(quota=dict(peak_bytes=42)),
                     q4t={n: dict(first_s=t, elapsed_s=t + 10, decode_tps=d)
                          for n in ('1024', '4096', '16384')}) for t, d in ((2, 25), (1, 27))]
        with ExitStack() as stack:
            for program in (V['PARENT'], V['RUN']):
                stack.enter_context(patch.object(program, 'reference_report', return_value=True))
            stack.enter_context(patch.object(V['STAGING']['RUN'], 'read', return_value='ordinary'))
            stack.enter_context(patch.dict(V['STAGING'], plain=lambda: None,
                                           plain_summary=lambda r, p: (r, p is b)))
            self.assertEqual(V['natural'](a, b), ('ordinary', True))
            for n in a['q4t']:
                for k in ('first_s', 'elapsed_s', 'decode_tps'):
                    bad = deepcopy(b)
                    bad['q4t'][n][k] = a['q4t'][n][k]
                    with self.assertRaisesRegex(ValueError, 'ordinary natural'):
                        V['natural'](a, bad)
                bad = deepcopy(b)
                bad['q4t'][n]['decode_tps'] = a['q4t'][n]['decode_tps'] * 1.0499
                with self.assertRaisesRegex(ValueError, 'ordinary natural'):
                    V['natural'](a, bad)
            b['rows'][1]['q4t']['output_sha256'] = 'c' * 64
            with self.assertRaisesRegex(ValueError, 'identity'):
                V['natural'](a, b)


if __name__ == '__main__':
    unittest.main()
