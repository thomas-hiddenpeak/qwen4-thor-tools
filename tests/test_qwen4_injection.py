"""Attribution and safety guards for the ordinary 35B HC and QSA run."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-inject-20261230/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


class OrderedHC(unittest.TestCase):
    def test_each_server_reports_ordinary_mode_in_its_own_log(self):
        lines = ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                 '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        tags = ('pilot-inject', 'small', 'long', 'performance', 'natural')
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
            V['capabilities'](records, dict(logs, natural='f' * 64))

    def test_historical_pilots_stay_independent_after_failure(self):
        with patch.object(V['RUN'], 'read', return_value={
                'lease': {'external_lease': True, 'lock_path': 'gpu-exclusive.lock'}}):
            with self.assertRaisesRegex(ValueError, 'pilot lock'):
                V['pilot']()
        previous = V['STAGING']
        self.assertEqual(list(previous['SOURCE']), ['fixedrow', 'slots', 'stage'])
        self.assertNotIn('inject', previous['RUN'].PROGRAM)
        self.assertNotIn('inject', previous['RUN'].WORKSPACE)

    def test_lease_worker_and_driver_must_match(self):
        home = f"{V['ROOT']}/inject/.q4t-work/validation/isolated-home"
        cmd = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
               f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
               f"{V['ROOT']}/full-inject.py", V['PROGRAM'], '--port', '4444']
        end = dict(status='OK', worker_lifetime='lease', worker_pid=10,
                   operation='shutdown', api_calls=['shutdown'])
        nvml = dict(shutdown=end, worker_pid=10, worker_reaped=True, status='OK',
                    worker_returncode=0, completed_queries=2, queries=2)
        receipt = dict(nvml_session=nvml, nvml_worker_lifetime='lease', command=cmd,
                       status='COMPLETED', child_returncode=0, performance_acceptance=False,
                       lock_path='gpu-exclusive.lock', compute_backend='nvml', external_lease=False,
                       retained_samples=2, retained_samples_sha256='8' * 64)
        with patch.object(V['RUN'], 'read', return_value=receipt):
            V['lease']('validation')
            for k, v in (('external_lease', True), ('retained_samples', 1),
                         ('command', [*cmd[:-3], 'other-binary', *cmd[-2:]]),
                         ('nvml_session', dict(nvml, shutdown=dict(end, worker_pid=11)))):
                with patch.dict(receipt, {k: v}), self.assertRaisesRegex(ValueError, 'GPU lease'):
                    V['lease']('validation')

    def test_first_token_is_guarded_independently_of_prefix_hits(self):
        before, after = series(1, 10), series(.95, 9.7)
        gains = V['compare'](before, after)
        self.assertEqual(list(gains), V['TIERS'])
        for i in range(0, len(before), 3):
            bad = deepcopy(after)
            bad[i] = series(.950001, 9.)[i]
            with self.assertRaisesRegex(ValueError, 'uncached'):
                V['compare'](before, bad)
        for i, update in ((5, dict(output_sha256='7' * 64)), (7, dict(cache=[])),
                          (8, dict(actual_output=255)), (13, dict(decode_tps=66.))):
            bad = deepcopy(after)
            bad[i].update(update)
            with self.assertRaises(ValueError):
                V['compare'](before, bad)

    def test_pilot_does_not_qualify_the_other_three_tiers(self):
        a, b = series(1, 10), series(.9, 9.7)
        b[:3] = series(.9, 10)[:3]
        V['compare'](a[:6], b[:6], pilot=True)
        with self.assertRaisesRegex(ValueError, 'ordinary decode'):
            V['compare'](a, b)
        with self.assertRaises(ValueError):
            V['compare'](a[:6], b[:6])
        b[:3] = series(.9, 10.01)[:3]
        with self.assertRaisesRegex(ValueError, 'ordinary decode'):
            V['compare'](a[:6], b[:6], pilot=True)
        b[:3] = series(.9, 10)[:3]
        b[3:6] = series(.9, 9.99)[3:6]
        with self.assertRaisesRegex(ValueError, 'ordinary decode'):
            V['compare'](a[:6], b[:6], pilot=True)

    def test_first_end_to_end_is_independent_of_median(self):
        a, b = series(1, 10), series(.9, 9.7)
        b[0] = series(.9, 10.2)[0]
        with self.assertRaisesRegex(ValueError, 'end-to-end'):
            V['compare'](a, b)

    def test_required_projection_and_expert_cases(self):
        lines = ['expert_decode=pass layers=3 lanes=6144',
                 'layers=40 slots=2 first=11751 second=13 decode_equal=1']
        inputs = dict(captures={str(i): 'a' * 64 for i in range(45)},
                      comparison=dict(logits_l2=.15, decode_l2=.14))
        obs = dict(inputs, binary=V['CAPTURE'], capture=['ordered_projection=pass cases=17', *lines])
        parent = dict(inputs, binary=V['QUAD']['CAPTURE'],
                      capture=['ordered_projection=pass cases=14', *lines])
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
                          for n in ('1024', '4096', '16384')}) for t, d in ((2, 25), (1, 26))]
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
            b['rows'][1]['q4t']['output_sha256'] = 'c' * 64
            with self.assertRaisesRegex(ValueError, 'identity'):
                V['natural'](a, b)


if __name__ == '__main__':
    unittest.main()
