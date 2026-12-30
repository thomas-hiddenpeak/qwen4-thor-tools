"""Offline controls for the ordinary 35B pilots and their parent selection."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-writecheck-20261231/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


def snapshots():
    parent = series(1., 10.)[:12:3]
    rows = series(.9, 10.)[:12:3]
    for batch, sizes in [(parent, [161087488, 418934784, 1550819328]),
                         (rows, [161087488, 418930688, 1550815232])]:
        for row, charge in zip(batch[1:], sizes, strict=True):
            row['cache'][1]['disk_bytes'] = charge
    for row in rows[1:]:
        row['cache'][1]['ms'] = .9
    return parent, rows


class OrdinaryPilots(unittest.TestCase):
    def test_commands_and_separate_builds(self):
        ids = V['IDENTITIES']
        self.assertEqual(len(ids), 3)
        for field in range(3):
            self.assertEqual(len({identity[field] for identity in ids.values()}), 3)
        for tag in ids:
            cmd = V['command'](tag)
            self.assertEqual(cmd[-1], '--port')
            self.assertEqual(cmd[cmd.index('--output') + 1], f'.q4t-work/{tag}/http')
            ref = 'validation/performance' if tag == V['TAG'] else 'pilot-joint/http'
            self.assertEqual(cmd[-2], f"{V['ROOT']}/joint/.q4t-work/{ref}/results.json")
            self.assertNotIn('--mtp', cmd)

    def test_separate_storage_accounting(self):
        parent, rows = snapshots()
        self.assertEqual([V['aligned_bytes'](r['actual_input'] - 1) for r in rows[1:]],
                         [161087488, 257843200, 1131880448])
        self.assertEqual(V['prefix_stop'](parent, rows)['misses'],
                         [(8192, 'disk charge'), (45056, 'disk charge'), (45056, 'save')])
        for n in (1, 2, 3):
            bad = deepcopy(rows)
            previous = rows[n - 1]['cache'][1]['disk_bytes'] if n > 1 else 0
            size = V['aligned_bytes'](bad[n]['actual_input'] - 1)
            bad[n]['cache'][1]['disk_bytes'] = previous + size - 4096
            with self.assertRaises(ValueError):
                V['decision'](parent, bad)
        # The last file includes an allocation block beyond its logical end.
        changed = deepcopy(rows)
        changed[-1]['cache'][1]['disk_bytes'] -= 4096
        V['decision'](parent, changed)
        with self.assertRaises(ValueError):
            V['prefix_stop'](parent, changed)
        rows[2]['cache'][1]['disk_bytes'] += 4096
        rows[3]['cache'][1]['disk_bytes'] += 4096
        with self.assertRaises(ValueError):
            V['prefix_stop'](parent, rows)

    def test_strict_save_and_elapsed_boundaries(self):
        parent, rows = snapshots()
        rows[-1]['cache'][1]['ms'] = .8
        self.assertNotIn((45056, 'save'), V['decision'](parent, rows)['misses'])
        with self.assertRaises(ValueError):
            V['prefix_stop'](parent, rows)
        rows[-1]['cache'][1]['ms'] = .80001
        rows[1]['cache'][1]['ms'] = 1.
        rows[2].update(ttft=1., latency=11.)
        misses = V['decision'](parent, rows)['misses']
        for failure in [(45056, 'save'), (4096, 'save'), (8192, 'first'), (8192, 'total')]:
            self.assertIn(failure, misses)

    def test_substitution_and_cache_failures(self):
        parent, rows = snapshots()
        for k, bad in [('cache', series(1., 10.)[4]['cache']), ('output_sha256', '9' * 64),
                       ('prompt_sha256', '8' * 64), ('actual_output', 255)]:
            changed = deepcopy(rows)
            changed[1][k] = bad
            with self.assertRaises(ValueError):
                V['decision'](parent, changed)

    def test_decode_per_tier_and_cold_end_to_end(self):
        a, b = series(1., 10.)[:6], series(.9, 9.7)[:6]
        decision = V['decode_decision']
        self.assertEqual(decision(a, b, [1024, 4096])['misses'], [])
        b[3] = series(1.4, 9.7)[3]
        self.assertEqual(decision(a, b, [1024, 4096])['misses'], [(4096, 'first total')])
        b[:3] = series(.9, 9.9)[:3]
        self.assertIn((1024, 'decode'), decision(a, b, [1024, 4096])['misses'])
        b[:3] = series(1.4, 9.7)[:3]
        self.assertIn((1024, 'median total'), decision(a, b, [1024, 4096])['misses'])

    def test_actual_mtp_and_log_binding(self):
        tag = V['HC']
        source, workspace, binary = V['IDENTITIES'][tag]
        obs = dict(workspace=workspace, binary=binary, server_log_sha256='a' * 64)
        record = dict(source=source, server_log_sha256='a' * 64, lines=[
            '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
            '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'])
        V['modes'](tag, obs, record)
        for i in (0, 1):
            bad = deepcopy(record)
            bad['lines'][i] = bad['lines'][i].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                V['modes'](tag, obs, bad)
        with self.assertRaises(ValueError):
            V['modes'](V['HEAD'], obs, record)
        with self.assertRaises(ValueError):
            V['modes'](tag, dict(obs, server_log_sha256='b' * 64), record)

    def test_monitoring_and_interpreter_command(self):
        tag = V['TAG']
        shutdown = dict(worker_lifetime='lease', worker_pid=71, operation='shutdown',
                        api_calls=['shutdown'], status='OK')
        worker = dict(shutdown=shutdown, worker_pid=71, worker_reaped=True, worker_returncode=0,
                      status='OK', queries=140, completed_queries=140)
        sample = dict(nvml_session=worker, command=V['command'](tag) + ['9123'],
                      status='COMPLETED', child_returncode=0, compute_backend='nvml',
                      performance_acceptance=False, external_lease=False,
                      lock_path='gpu-exclusive.lock', nvml_worker_lifetime='lease',
                      retained_samples=140, retained_samples_sha256='1' * 64)
        self.assertEqual(V['lease'](tag, sample), '9123')
        for key, value in [('retained_samples', 139), ('compute_backend', 'off'),
                           ('command', V['command'](V['HC']) + ['9123']),
                           ('nvml_session', dict(worker, worker_reaped=False)),
                           ('nvml_session', dict(worker, status='TIMEOUT'))]:
            with self.assertRaises(ValueError):
                V['lease'](tag, dict(sample, **{key: value}))

    def test_decode_stops_are_distinct(self):
        a = series(1., 10.)[:6]
        hc = series(.9, 9.9)[:6]
        head = series(1., 10.1)[:3] + series(.9, 9.9)[3:6]
        head[4:] = series(1., 10.2)[4:6]
        head[4] = series(1., 9.99)[4]
        for tag, other, b in [(V['HC'], V['HEAD'], hc), (V['HEAD'], V['HC'], head)]:
            result = V['decode_decision'](a, b, [1024, 4096])
            V['decode_stop'](tag, result)
            with self.assertRaises(ValueError):
                V['decode_stop'](other, result)
            result['misses'].pop()
            with self.assertRaises(ValueError):
                V['decode_stop'](tag, result)

    def test_missing_or_later_stage(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'capabilities.json').touch()
            for tag in V['IDENTITIES']:
                for suffix in ('.json', '-lease.json', '-window.json'):
                    (folder / (tag + suffix)).touch()
            V['check_scope'](folder)
            (folder / 'natural.json').touch()
            with self.assertRaises(ValueError):
                V['check_scope'](folder)
            (folder / 'natural.json').unlink()
            (folder / 'pilot-writecheck.json').unlink()
            with self.assertRaises(ValueError):
                V['check_scope'](folder)


if __name__ == '__main__':
    unittest.main()
