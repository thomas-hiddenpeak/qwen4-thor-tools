"""Negative controls for the ordered prefill decision. No model or GPU."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-quad-20261230/verify.py'))
TIERS = V['RUN'].OLD['LENGTHS']


def rows(first):
    data = []
    for length, tokens in TIERS.items():
        for repeat in range(3):
            prefix = tokens - 1
            events = []
            if length != 1024:
                events = ([('restore', prefix, 'shared')] if repeat else
                          [('restore', 0, 'session'), ('save', prefix, 'shared')])
            cache = [dict(event=name, prefix=end, source=source,
                          layout='target', error='none', ms=1.)
                     for name, end, source in events]
            ttft = .3 if repeat and length != 1024 else first
            start = 100 * len(data)
            data.append(dict(length=length, actual_input=tokens, actual_output=256,
                             requested_max_tokens=256, finish=['length'], cache=cache,
                             ttft=ttft, latency=ttft + 10, decode_tps=25.5,
                             timing=dict(start_monotonic_seconds=start,
                                         end_monotonic_seconds=start + ttft + 10),
                             prompt_sha256='0' * 64, output_sha256='f' * 64))
    return data


class PrefillChecks(unittest.TestCase):
    def natural_reports(self):
        rows = [dict(entry='prompt', input_sha256=f'{i:064x}',
                     q4t=dict(output_sha256='f' * 64)) for i in range(15)]
        server = dict(quota=dict(peak_bytes=100))
        return [dict(rows=deepcopy(rows), server=deepcopy(server),
                     q4t={n: dict(first_s=t, elapsed_s=t + 10)
                          for n in ('1024', '4096', '16384')}) for t in (2., 1.8)]

    def test_natural_parent_gain_does_not_imply_reference_parity(self):
        before, after = self.natural_reports()
        with patch.object(V['PARENT'], 'reference_report', return_value=True) as parent, \
                patch.object(V['RUN'], 'reference_report', return_value=False) as current:
            self.assertIs(V['natural'](before, after), False)
            parent.assert_called_once_with(before)
            current.assert_called_once_with(after)
            after['rows'][3]['q4t']['output_sha256'] = 'c' * 64
            with self.assertRaisesRegex(ValueError, 'natural response identity'):
                V['natural'](before, after)

    def test_natural_requires_two_improvements_at_every_length(self):
        before, after = self.natural_reports()
        with patch.object(V['PARENT'], 'reference_report', return_value=False), \
                patch.object(V['RUN'], 'reference_report', return_value=True):
            self.assertIs(V['natural'](before, after), True)
            for n in before['q4t']:
                for key in ('first_s', 'elapsed_s'):
                    invalid = deepcopy(after)
                    invalid['q4t'][n][key] = before['q4t'][n][key]
                    with self.assertRaisesRegex(ValueError, 'natural prefill or end-to-end'):
                        V['natural'](before, invalid)

    def test_pilot_decisions_and_identity(self):
        before, look, quad = (rows(x)[:3] for x in (2, 1.99, 1.8))
        V['pilot']('look', before, look)
        V['pilot']('quad', before, quad)
        with self.assertRaisesRegex(ValueError, 'pilot decision'):
            V['pilot']('quad', before, look)
        with self.assertRaisesRegex(ValueError, 'pilot decision'):
            V['pilot']('look', before, quad)
        for key in ('prompt_sha256', 'output_sha256'):
            invalid = deepcopy(quad)
            invalid[1][key] = 'b' * 64
            with self.assertRaisesRegex(ValueError, 'performance equality'):
                V['pilot']('quad', before, invalid)

    def test_require_first_request_gain_at_every_tier(self):
        before, after = rows(2), rows(1.8)
        self.assertEqual(set(V['compare_tiers'](before, after)), set(TIERS))
        for pos in range(0, len(before), 3):
            invalid = deepcopy(after)
            invalid[pos] = rows(1.95)[pos]
            with self.assertRaisesRegex(ValueError, 'first uncached request'):
                V['compare_tiers'](before, invalid)
        delayed = deepcopy(after)
        delayed[-3].update(latency=12.8, decode_tps=255 / 11)
        with self.assertRaisesRegex(ValueError, 'first uncached request'):
            V['compare_tiers'](before, delayed)

    def test_no_cached_substitution_or_reordering(self):
        before, after = rows(2), rows(1.8)
        with self.assertRaises(ValueError):
            V['compare_tiers'](before, after[:-1])
        after[0], after[1] = after[1], after[0]
        with self.assertRaisesRegex(ValueError, 'single-stream'):
            V['compare_tiers'](before, after)
        after = rows(1.8)
        after[-3]['cache'] = after[-1]['cache']
        with self.assertRaisesRegex(ValueError, 'prefix cache path'):
            V['compare_tiers'](before, after)

    def test_new_runner_cannot_replace_parent_runner(self):
        self.assertNotEqual(V['PARENT'].OLD['RUNNER'], V['RUN'].OLD['RUNNER'])
        self.assertNotEqual(V['PARENT'].PROGRAM['expert'], V['PROGRAM']['quad'])
        self.assertNotEqual(V['RUN'].WORKSPACE['look'], V['RUN'].WORKSPACE['quad'])

    def test_capture_and_error_bounds(self):
        parent = dict(binary=V['HC']['CAPTURE']['wide'],
                      captures={str(i): 'a' * 64 for i in range(45)},
                      capture=['ordered_projection=pass cases=14',
                               'expert_decode=pass layers=3 lanes=6144',
                               'layers=40 slots=2 first=11751 second=13 decode_equal=1'],
                      comparison=dict(logits_l2=.14, decode_l2=.145))
        obs = dict(parent, binary=V['CAPTURE'])
        V['numeric'](obs, parent)
        for invalid in (parent, dict(obs, captures={}), dict(obs, capture=[])):
            with self.assertRaises(ValueError):
                V['numeric'](invalid, parent)
        bad = dict(obs['comparison'], decode_l2=.16)
        with self.assertRaises(ValueError):
            V['numeric'](dict(obs, comparison=bad), dict(parent, comparison=bad))

    def test_enumeration_cannot_replace_required_contracts(self):
        fixed = ['[PASS] test' + str(i) for i in range(59)]
        moe = ['[PASS] chat_qwen4_moe_protocol_decode', '[PASS] chat_qwen4_moe_pinned_tiktoken']
        skipped = ['[SKIP] flash' + str(i) for i in range(3)]
        parent = skipped + fixed + moe + ['64 tests, 61 passed, 0 failed, 3 skipped']
        initial = skipped + fixed + [x.replace('[PASS]', '[SKIP]') +
                                     ': requires Q4T_QWEN4_MOE_MODEL' for x in moe]
        initial.append('64 tests, 59 passed, 0 failed, 5 skipped')
        required = fixed + moe + ['61 tests, 61 passed, 0 failed, 0 skipped']
        V['host_contracts'](parent, initial, required)
        for invalid in (initial, required[1:], required[:-2] + required[-2:] * 2):
            with self.assertRaises(ValueError):
                V['host_contracts'](parent, initial, invalid)

    def test_lease_cannot_be_reused_across_commands(self):
        home = V['ROOT'] + '/quad/.q4t-work/validation/isolated-home'
        cmd = ['env', 'HOME=' + home, 'XDG_CACHE_HOME=' + home + '/.cache',
               'XDG_STATE_HOME=' + home + '/.local/state', 'python3', '-IB',
               V['ROOT'] + '/full-quad.py', V['PROGRAM']['quad'], '--port', '5000']
        end = dict(status='OK', worker_pid=10, worker_lifetime='lease',
                   operation='shutdown', api_calls=['shutdown'])
        session = dict(status='OK', worker_pid=10, worker_reaped=True, worker_returncode=0,
                       completed_queries=4, queries=4, shutdown=end)
        good = dict(command=cmd, nvml_worker_lifetime='lease', nvml_session=session,
                    status='COMPLETED', child_returncode=0, performance_acceptance=False,
                    compute_backend='nvml', retained_samples=4, retained_samples_sha256='f' * 64)
        V['lease']('validation', good)
        for value in (dict(good, status='COMMAND_FAILED'), dict(good, retained_samples=3),
                      dict(good, nvml_session=dict(session, worker_reaped=False))):
            with self.assertRaisesRegex(ValueError, 'GPU lease'):
                V['lease']('validation', value)
        with self.assertRaisesRegex(ValueError, 'GPU lease'):
            V['lease']('natural', good)
