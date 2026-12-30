"""Counterexamples for ordinary 35B prefill and its device leases."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-arena-20261231/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


def timing(row, first, rest=10.):
    row.update(ttft=first, latency=first + rest, decode_tps=255 / rest)
    t = row['timing']
    t['end_monotonic_seconds'] = t['start_monotonic_seconds'] + row['latency']


class Arena(unittest.TestCase):
    def test_distinct_implementations(self):
        self.assertNotIn('arena', V['PARENT'].PROGRAM)
        self.assertEqual(V['PARENT'].PROGRAM['joint'], V['JOINT']['PROGRAM'])
        for i in range(3):
            self.assertEqual(len({row[i] for row in V['IDENTITIES'].values()}), 3)

    def test_every_length_has_a_cold_gate(self):
        a = series(1., 10.)
        for n, tier in enumerate(V['TIERS']):
            b = series(.95, 10.)
            self.assertFalse(V['measure'](a, b, pilot=False)[1])
            for index in (range(3) if n == 0 else [3 * n]):
                timing(b[index], .951)
            _, misses = V['measure'](a, b, pilot=False)
            self.assertEqual(misses, [(tier, 'cold first token')])

    def test_first_total_and_1k_median_are_separate(self):
        a, b = series(1., 10.)[:6], series(.8, 10.)[:6]
        timing(b[2], .8, 11.)
        timing(b[1], .8, 11.)
        timing(b[3], .8, 11.)
        report, misses = V['measure'](a, b, pilot=True)
        self.assertEqual(misses, [(1024, 'median total'), (4096, 'first total')])
        self.assertLess(report[1024]['decode_gain'], 0)
        self.assertGreater(report[4096]['total_delta_ms'][0], 0)

    def test_hits_are_reported_but_cannot_hide_a_miss(self):
        a, b = series(1., 10.)[:6], series(.97, 10.)[:6]
        for row in b[4:]:
            timing(row, .01)
        values, misses = V['measure'](a, b, pilot=True)
        self.assertIn((4096, 'cold first token'), misses)
        self.assertLess(values[4096]['ttft_delta_ms'][1], 0)

    def test_ordinary_mode_and_dispatch(self):
        source, workspace, binary = V['IDENTITIES']['arena']
        data = dict(binary=binary, workspace=workspace, server_log_sha256='a' * 64)
        log = dict(source=source, workspace=workspace, server_log_sha256='a' * 64,
                   projections=V['PROJECTIONS'],
                   lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                          '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'])
        V['mode']('arena', data, log)
        for name, record in [('grouped', log), ('arena', dict(log, projections=log['projections'][2:])),
                             ('arena', dict(log, workspace='0' * 40)),
                             ('arena', dict(log, server_log_sha256='f' * 64))]:
            with self.assertRaises(ValueError):
                V['mode'](name, data, record)
        for index in (0, 1):
            changed = deepcopy(log)
            changed['lines'][index] = changed['lines'][index].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                V['mode']('arena', data, changed)

    def test_same_capacity_cannot_hide_new_peak(self):
        q = dict(enabled=True, scope='process_requested_cuda_bytes', physical_ram_limit=False,
                 peak_bytes=80, limit_bytes=100, byte_rejections=0, entry_rejections=0,
                 stream_rejections=0)

        def record(**edits):
            return dict(quota=dict(q, **edits), reservation=[
                dict(event=e, device_bytes=80)
                for e in ('prepared', 'startup_complete', 'finalized')])

        self.assertEqual(V['peak'](record(), record(peak_bytes=92)), 12)
        for edit in [dict(limit_bytes=110), dict(enabled=False), dict(byte_rejections=1),
                     dict(peak_bytes=0), dict(scope='physical')]:
            with self.assertRaises(ValueError):
                V['peak'](record(), record(**edit))
        for a, b in [(record(), record(peak_bytes=1)), (record(peak_bytes=79), record())]:
            with self.assertRaisesRegex(ValueError, 'reservation'):
                V['peak'](a, b)
        candidate = record()
        candidate['reservation'][1]['device_bytes'] = 81
        with self.assertRaisesRegex(ValueError, 'reservation'):
            V['peak'](record(), candidate)

    def test_prompt_output_time_and_cache_mutations(self):
        a = series(1., 10.)
        for mutate in [dict(output_sha256='a' * 64), dict(prompt_sha256='b' * 64),
                       dict(ttft=.01), dict(cache=[]), dict(actual_output=255)]:
            b = series(.8, 10.)
            b[-1].update(mutate)
            with self.assertRaises(ValueError):
                V['measure'](a, b, pilot=False)

    def test_numeric_equality_includes_recurrent_state(self):
        compared = dict(cases=36, output_values=339345408, state_values=18874368,
                        mismatches=0, nonfinite=0)
        direct = ['hc_comparison=pass lanes=54876160', json.dumps(compared)]
        parent = dict(captures={str(i): i for i in range(45)}, binary=V['JOINT']['CAPTURE'],
                      comparison=dict(logits_l2=.14, decode_l2=.15))
        obs = dict(parent, binary=V['CAPTURE'], capture=[
            'ordered_projection=pass cases=26', 'layout=pass cases=22',
            'expert_decode=pass layers=3 lanes=6144',
            'expert_prefill=pass layer=0 tokens=256 mode=0 lanes=524288',
            'expert_prefill=pass layer=19 tokens=257 mode=0 lanes=526336',
            'expert_prefill=pass layer=39 tokens=1006 mode=1 lanes=2060288',
            'expert_prefill=pass layer=0 tokens=4096 mode=1 lanes=8388608',
            'expert_prefill=pass layer=19 tokens=8192 mode=2 lanes=16777216',
            'layers=40 slots=2 first=11751 second=13 decode_equal=1'])
        V['numeric'](obs, parent, direct)
        for key in ('mismatches', 'nonfinite', 'state_values'):
            with self.assertRaises(ValueError):
                V['numeric'](obs, parent, [direct[0], json.dumps(dict(compared, **{key: 1}))])
        for change in [dict(capture=obs['capture'][:-1]), dict(binary='0' * 64),
                       dict(captures={}), dict(comparison=dict(logits_l2=.14, decode_l2=.151))]:
            with self.assertRaises(ValueError):
                V['numeric'](dict(obs, **change), parent, direct)

    def test_vllm_target_is_distinct_from_parent_gate(self):
        def metrics(first, total):
            return {k: dict(first_s=first, elapsed_s=total, decode_tps=255 / (total - first))
                    for k in ('1024', '4096', '16384')}
        a = dict(q4t=metrics(1., 11.))
        # The historical inline reference would suggest parity on all targets.
        b = dict(q4t=metrics(.9, 10.9), reference=metrics(1.5, 15.))
        plain = dict(plain=metrics(.25, 6.2))
        report = V['natural_result'](a, b, plain)
        self.assertGreater(report['1024']['relative_to_vllm']['first_s'], 3.)
        self.assertGreater(report['4096']['relative_to_vllm']['elapsed_s'], 1.)
        self.assertLess(report['16384']['relative_to_vllm']['decode_tps'], 1.)
        del b['reference']
        self.assertEqual(report, V['natural_result'](a, b, plain))
        for name, change in [('first_s', .951), ('elapsed_s', 11.)]:
            c = deepcopy(b)
            c['q4t']['16384'][name] = change
            with self.assertRaises(ValueError):
                V['natural_result'](a, c, plain)

    def test_stage_boundaries_and_review_of_rejected_builds(self):
        tags = ['pilot-scan', 'pilot-grouped', 'pilot-arena', 'small', 'long', 'performance']
        logs = {k: dict(server_log_sha256=str(i) * 64) for i, k in enumerate(tags)}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for tag in tags[:2]:
                for tail in ('', '-lease', '-window'):
                    (folder / f'{tag}{tail}.json').touch()
            V['check_scope'](folder, logs, [(45056, 'cold first token')])
            with self.assertRaises(ValueError):
                V['check_scope'](folder, logs, [])
            (folder / 'natural.json').touch()
            with self.assertRaisesRegex(ValueError, 'past stop'):
                V['check_scope'](folder, logs, [(204800, 'cold first token')])
            logs['natural'] = dict(server_log_sha256='a' * 64)
            V['check_scope'](folder, logs, [])
            (folder / 'numeric-grouped.json').touch()
            with self.assertRaisesRegex(ValueError, 'stopped'):
                V['check_scope'](folder, logs, [])

    def test_lease_identity_and_monitor(self):
        home = f"{V['ROOT']}/arena/.q4t-work/validation/isolated-home"
        command = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
                   f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
                   f"{V['ROOT']}/full-arena.py", V['PROGRAM'], '--port', '1234']
        shutdown = dict(worker_lifetime='lease', worker_pid=123, status='OK',
                        operation='shutdown', api_calls=['shutdown'])
        session = dict(shutdown, shutdown=shutdown, worker_reaped=True, worker_returncode=0,
                       completed_queries=3, queries=3)
        receipt = dict(command=command, status='COMPLETED', child_returncode=0,
                       performance_acceptance=False, compute_backend='nvml',
                       external_lease=False, lock_path='gpu-exclusive.lock',
                       nvml_worker_lifetime='lease', nvml_session=session, retained_samples=3,
                       retained_samples_sha256='e' * 64)
        V['driver']('validation', receipt)
        for edit in [dict(retained_samples=2), dict(nvml_session=dict(session, worker_reaped=False)),
                     dict(command=command[:-3] + [V['IDENTITIES']['scan'][2]] + command[-2:]),
                     dict(command=command + ['--mtp']), dict(external_lease=True)]:
            with self.assertRaises(ValueError):
                V['driver']('validation', dict(receipt, **edit))


if __name__ == '__main__':
    unittest.main()
