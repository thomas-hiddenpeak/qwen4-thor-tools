"""CPU-only controls for the separate prompt study and the joint HTTP gates."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-overlap-20261230/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


class OrdinaryPrefill(unittest.TestCase):
    def test_builds_and_reference_path(self):
        self.assertEqual(V['PARENT'].PROGRAM['joint'], V['JOINT']['PROGRAM'])
        self.assertNotIn('overlap', V['PARENT'].PROGRAM)
        self.assertEqual(V['RUN'].PROGRAM['expert'], V['OVERLAP'][2])
        self.assertEqual(len({V['PREFETCH'][2], V['OVERLAP'][2], V['JOINT']['PROGRAM']}), 3)
        for tag in ('pilot-prefetch', 'pilot-overlap'):
            cmd = V['command'](tag)
            self.assertEqual(cmd[-3:], ['--reference',
                             f"{V['ROOT']}/joint/.q4t-work/pilot-joint/http/results.json",
                             '--port'])
            self.assertEqual(cmd[cmd.index('--output') + 1], f'.q4t-work/{tag}/http')
            self.assertNotIn('--mtp', cmd)
        self.assertEqual(V['command']('validation')[-2], V['OVERLAP'][2])

    def test_single_stop_uses_cold_row_not_hit_median(self):
        a, b = series(1, 10)[:6], series(.97, 10)[:6]
        b[0] = series(.97, 10.05)[0]
        result = V['single_decision'](a, b)
        self.assertEqual(result['decision'], 'NO_GO')
        self.assertAlmostEqual(result['reductions'][1], .03)
        # Changing either cold gate or the observed total-time miss loses
        # attribution to the stopped trial, even with both hits unchanged.
        for index, row in [(0, series(.97, 10)[0]), (3, series(.95, 10)[3]),
                           (3, series(1, 10)[3])]:
            bad = deepcopy(b)
            bad[index] = row
            with self.assertRaisesRegex(ValueError, 'expected prefetch stop'):
                V['single_decision'](a, bad)
        b[1:3] = series(.949, 10)[1:3]
        with self.assertRaisesRegex(ValueError, 'expected prefetch stop'):
            V['single_decision'](a, b)

    def test_single_cannot_borrow_combination_qualification(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for f in ('pilot-prefetch.json', 'pilot-prefetch-window.json', 'numeric-overlap.json'):
                (folder / f).touch()
            V['check_stop_boundary'](folder)
            (folder / 'numeric-prefetch.json').touch()
            with self.assertRaisesRegex(ValueError, 'standalone evidence'):
                V['check_stop_boundary'](folder)

    def test_combined_first_token_even_when_total_improves(self):
        a, b = series(1, 10), series(.97, 9.4)
        V['combined_decision'](a[:6], b[:6], pilot=True)
        result = V['combined_decision'](a, b, pilot=False)
        self.assertEqual(list(result), V['TIERS'])
        for index in range(0, 15, 3):
            bad = deepcopy(b)
            bad[index] = series(1.01, 9.4)[index]
            with self.assertRaisesRegex(ValueError, 'uncached first token'):
                V['combined_decision'](a, bad, pilot=False)
        b[1:3] = series(1.01, 9.4)[1:3]
        with self.assertRaisesRegex(ValueError, '1K median'):
            V['combined_decision'](a[:6], b[:6], pilot=True)

    def test_each_decode_tier_and_both_totals_apply(self):
        a, b = series(1, 10), series(.97, 9.4)
        for i in range(0, 15, 3):
            for target, change in [('ordinary decode', series(.9, 9.53)[i:i + 3]),
                                   ('end-to-end time', [series(.97, 10.1)[i], *b[i + 1:i + 3]])]:
                bad = deepcopy(b)
                bad[i:i + 3] = change
                with self.assertRaisesRegex(ValueError, target):
                    V['combined_decision'](a, bad, pilot=False)
        b[1:3] = series(1.7, 9.4)[1:3]
        with self.assertRaisesRegex(ValueError, 'end-to-end time'):
            V['combined_decision'](a, b, pilot=False)

    def test_original_inputs_outputs_and_cache_paths_required(self):
        for update in (dict(output_sha256='3' * 64), dict(prompt_sha256='2' * 64),
                       dict(cache=[]), dict(actual_output=255), dict(decode_tps=999)):
            a, b = series(1, 10), series(.98, 9)
            b[12].update(update)
            with self.assertRaises(ValueError):
                V['combined_decision'](a, b, pilot=False)

    def test_link_capabilities_to_servers_and_exclude_speculation(self):
        lines = ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                 '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        logs = {'pilot-prefetch': 'b' * 64, 'pilot-overlap': 'c' * 64}
        modes = {k: dict(lines=lines.copy(), server_log_sha256=v) for k, v in logs.items()}
        V['capabilities'](modes, logs)
        for index in (0, 1):
            bad = deepcopy(modes)
            bad['pilot-overlap']['lines'][index] = lines[index].replace('mtp=0', 'mtp=1')
            with self.assertRaisesRegex(ValueError, 'non-speculative'):
                V['capabilities'](bad, logs)
        for bad in (dict(logs, other='a' * 64), dict.fromkeys(logs, 'b' * 64),
                    dict(logs, **{'pilot-prefetch': 'a' * 64})):
            with self.assertRaises(ValueError):
                V['capabilities'](modes, bad)

    def test_nvml_and_exact_command(self):
        tag = 'pilot-overlap'
        worker = dict(status='OK', worker_pid=42, worker_lifetime='lease', operation='shutdown',
                      api_calls=['shutdown'])
        nvml = dict(status='OK', worker_pid=42, shutdown=worker, worker_reaped=True,
                    worker_returncode=0, completed_queries=17, queries=17)
        cmd = V['command'](tag) + ['8976']
        receipt = dict(command=cmd, status='COMPLETED', child_returncode=0,
                       performance_acceptance=False, external_lease=False, compute_backend='nvml',
                       lock_path='gpu-exclusive.lock', nvml_worker_lifetime='lease',
                       nvml_session=nvml, retained_samples=17, retained_samples_sha256='a' * 64)
        self.assertEqual(V['lease'](tag, receipt), '8976')
        for update in (dict(command=V['command']('pilot-prefetch') + ['8976']),
                       dict(command=cmd[:-3] + ['wrong-parent', '--port', '8976']),
                       dict(command=cmd[:-1] + ['0']), dict(retained_samples=16),
                       dict(external_lease=True), dict(status='ENV_ABORT'),
                       dict(nvml_session=dict(nvml, completed_queries=16)),
                       dict(nvml_session=dict(nvml, shutdown=dict(worker, worker_pid=43)))):
            with self.assertRaisesRegex(ValueError, 'GPU lease'):
                V['lease'](tag, dict(receipt, **update))

    def test_finite_lease_order(self):
        data = {}
        stages = [('validation', 4800, []), ('natural', 1200, [])]
        for i, (tag, limit, rows) in enumerate(stages):
            start = 10 + 5 * i
            data[tag + '-lease'] = dict(status='COMPLETED', finished=dict(pid=6, monotonic=start+4))
            data[tag + '-window'] = [dict(pid=6, event='lease_acquired', monotonic=start),
                                     dict(pid=6, event='lease_released', monotonic=start+3,
                                          status='COMPLETED')]
        with patch.object(V['RUN'], 'read', side_effect=data.__getitem__), \
                patch.dict(V['schedule'].__globals__, lease=lambda *a: '8976'):
            V['schedule'](stages)
            with self.assertRaisesRegex(ValueError, 'stage order'):
                V['schedule'](stages[::-1])
            with self.assertRaisesRegex(ValueError, 'lease window'):
                V['schedule']([('natural', 3, [])])

    def test_captures_and_independent_numeric_limit(self):
        common = ['expert_decode=pass layers=3 lanes=6144',
                  'layers=40 slots=2 first=11751 second=13 decode_equal=1']
        captures = {str(i): 'a' * 64 for i in range(45)}
        values = dict(captures=captures, comparison=dict(logits_l2=.15, decode_l2=.14))
        parent = dict(values, binary=V['JOINT']['CAPTURE'],
                      capture=['ordered_projection=pass cases=23', *common])
        after = dict(values, binary=V['CAPTURE'], capture=['ordered_projection=pass cases=27', *common])
        qsa = dict(binary=V['QSA'],
                   result='35B QSA passed 3 seeds, 25 lengths, single and paired slots')
        V['numeric'](after, parent, qsa)
        for update in (dict(capture=parent['capture']), dict(binary=parent['binary']),
                       dict(captures=dict(captures, **{'0': 'c' * 64}))):
            with self.assertRaises(ValueError):
                V['numeric'](dict(after, **update), parent, qsa)
        with self.assertRaises(ValueError):
            V['numeric'](after, parent, dict(qsa, result='pass'))
        for k in values['comparison']:
            with patch.dict(values['comparison'], {k: .1500001}), self.assertRaises(ValueError):
                V['numeric'](after, parent, qsa)

    def test_ordinary_natural_gates_are_per_tier(self):
        rows = [dict(entry='prompt', input_sha256=str(i), q4t=dict(output_sha256='a' * 64))
                for i in range(15)]
        a, b = [dict(rows=deepcopy(rows), server=dict(quota=dict(peak_bytes=42)),
                     q4t={n: dict(first_s=t, elapsed_s=t+10, decode_tps=d)
                          for n in ('1024', '4096', '16384')}) for t, d in ((2, 25), (1, 27))]
        with patch.object(V['PARENT'], 'reference_report'), patch.object(V['RUN'], 'reference_report'), \
                patch.object(V['STAGING']['RUN'], 'read', return_value='plain'), \
                patch.dict(V['STAGING'], plain=lambda: None, plain_summary=lambda r, p: (r, p is b)):
            self.assertEqual(V['natural'](a, b), ('plain', True))
            for n in a['q4t']:
                for k, v in [('first_s', 2), ('elapsed_s', 12), ('decode_tps', 25 * 1.0499)]:
                    with patch.dict(b['q4t'][n], {k: v}), self.assertRaisesRegex(ValueError, 'target'):
                        V['natural'](a, b)
            with patch.dict(b['server']['quota'], peak_bytes=43), self.assertRaises(ValueError):
                V['natural'](a, b)
            b['rows'][0]['q4t']['output_sha256'] = 'b' * 64
            with self.assertRaisesRegex(ValueError, 'identity'):
                V['natural'](a, b)


if __name__ == '__main__':
    unittest.main()
