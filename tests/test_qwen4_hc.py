"""Negative controls for the ordered HC comparison without engine data."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-hc-20261230/verify.py'))


def rows(decode, first, tiers):
    result = []
    for tier in tiers:
        tokens = V['RUN'].OLD['LENGTHS'][tier]
        for index in range(3):
            cache = []
            if tier != 1024:
                def event(kind, n, source):
                    return dict(event=kind, prefix=n, source=source, layout='target',
                                error='none', ms=0.0)
                cache = ([event('restore', 0, 'session'), event('save', tokens - 1, 'shared')]
                         if not index else [event('restore', tokens - 1, 'shared')])
            start = 100 * len(result)
            timing = dict(start_monotonic_seconds=start,
                          end_monotonic_seconds=start + first + 255 / decode)
            result.append(dict(length=tier, actual_input=tokens, actual_output=256, timing=timing,
                               requested_max_tokens=256, finish=['length'], cache=cache,
                               ttft=first, latency=first + 255 / decode, decode_tps=decode,
                               output_sha256='a' * 64, prompt_sha256='b' * 64))
    return result


class HcEvidenceTests(unittest.TestCase):
    def test_identical_implementation_cannot_qualify(self):
        self.assertNotEqual(V['BASE'].PROGRAM['expert'], V['RUN'].PROGRAM['expert'])
        a = rows(20, 1.5, [1024])
        b = rows(22, 1.4, [1024])
        V['pilot_gain']('pair', a, b)
        with self.assertRaisesRegex(ValueError, 'thresholds'):
            V['pilot_gain']('wide', b, b)
        with self.assertRaisesRegex(ValueError, 'count'):
            V['pilot_gain']('pair', a, b[:-1])
        with self.assertRaisesRegex(ValueError, 'thresholds'):
            V['pilot_gain']('pair', a, rows(22, 1.5, [1024]))

    def test_no_missing_tier_or_manufactured_speed(self):
        tiers = V['RUN'].OLD['LENGTHS']
        a = rows(20, 1.5, tiers)
        b = rows(22, 1.4, tiers)
        V['compare_tiers'](a, b)
        with self.assertRaisesRegex(ValueError, 'matrix'):
            V['compare_tiers'](a, b[:-3])
        with self.assertRaisesRegex(ValueError, 'thresholds'):
            V['compare_tiers'](a, rows(21, 1.4, tiers))
        b[0]['decode_tps'] += 1
        with self.assertRaisesRegex(ValueError, 'metrics'):
            V['compare_tiers'](a, b)

    def test_no_skipping_previous_passes(self):
        lines = [f'[PASS] test{i}' for i in range(61)]
        new = lines + [f'[SKIP] {x}: not configured' for x in (
            'model_config_parse_real', 'flash_checkpoint_standard', 'flash_checkpoint_legacy')]
        new.append('64 tests, 61 passed, 0 failed, 3 skipped')
        V['host_contracts'](lines, new)
        new[0] = new[1]
        with self.assertRaisesRegex(ValueError, 'contracts'):
            V['host_contracts'](lines, new)

    def test_reordered_uncached_first_prompt(self):
        tiers = V['RUN'].OLD['LENGTHS']
        a = rows(20, 1.5, tiers)
        b = rows(22, 1.4, tiers)
        for side in (a, b):
            side[0], side[1] = side[1], side[0]
            with self.assertRaisesRegex(ValueError, 'single-stream order'):
                V['compare_tiers'](a, b)
            with self.assertRaisesRegex(ValueError, 'single-stream order'):
                V['pilot_gain']('pair', a[:3], b[:3])
            side[0], side[1] = side[1], side[0]

    def test_guarded_capture_and_numerical_bound(self):
        base = dict(captures={str(i): 'a' * 64 for i in range(45)},
                    comparison=dict(logits_l2=.14, decode_l2=.149))
        new = dict(base, binary=V['CAPTURE']['wide'], capture=[
            'ordered_projection=pass cases=14', 'expert_decode=pass layers=3 lanes=6144',
            'layers=40 slots=2 first=11751 second=13 decode_equal=1'])
        V['numeric']('wide', new, base)
        parent = dict(new, binary=V['BASE'].CAPTURE['expert'],
                      capture=['ordered_projection=pass cases=11'] + new['capture'][1:])
        V['numeric']('expert', parent, base)
        for invalid in (new, dict(new, binary=parent['binary']),
                        dict(parent, binary=new['binary'])):
            with self.assertRaisesRegex(ValueError, 'numerical'):
                V['numeric']('expert', invalid, base)
        for invalid in (dict(new, binary=V['BASE'].CAPTURE['expert']),
                        dict(new, capture=new['capture'][::2]),
                        dict(new, captures={**base['captures'], '42': 'f' * 64})):
            with self.assertRaisesRegex(ValueError, 'numerical'):
                V['numeric']('wide', invalid, base)
        base['comparison']['decode_l2'] = .15001
        with self.assertRaisesRegex(ValueError, 'numerical'):
            V['numeric']('wide', new, base)

    def test_same_tokens_and_outputs(self):
        a = [dict(entry='prompt', input_sha256=str(i), q4t=dict(output_sha256=str(i)))
             for i in range(15)]
        b = deepcopy(a)
        V['same_responses'](a, b)
        b[0]['q4t']['output_sha256'] = 'x'
        with self.assertRaisesRegex(ValueError, 'identity'):
            V['same_responses'](a, b)

    def test_incomplete_or_misdirected_lease(self):
        home = f"{V['RUN'].ROOT}/wide/.q4t-work/validation/isolated-home"
        args = ['env', 'HOME=' + home, 'XDG_CACHE_HOME=' + home + '/.cache',
                'XDG_STATE_HOME=' + home + '/.local/state', 'python3', '-IB',
                V['RUN'].ROOT + '/full-hc.py', V['PROGRAM']['wide'], '--port', '8000']
        end = dict(worker_pid=15, worker_lifetime='lease', status='OK', operation='shutdown',
                   api_calls=['shutdown'])
        nvml = dict(worker_pid=15, worker_reaped=True, worker_returncode=0, status='OK',
                    completed_queries=3, queries=3, shutdown=end)
        record = dict(command=args, nvml_session=nvml, compute_backend='nvml', status='COMPLETED',
                      child_returncode=0, performance_acceptance=False, nvml_worker_lifetime='lease',
                      retained_samples=3, retained_samples_sha256='b' * 64)
        V['phase_lease']('validation', record)
        for invalid in (dict(record, retained_samples=2), dict(record, status='ENV_ABORT'),
                        dict(record, command=args[:4] + ['Q4T_ABLATE_MOE_DECODE_T1=0'] + args[4:])):
            with self.assertRaisesRegex(ValueError, 'GPU lease'):
                V['phase_lease']('validation', invalid)
