"""Protect ordinary HTTP gates, queue reuse and the independent CUDA timeline."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest


V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-repair-reuse-20270101/verify.py'))


class RepairReuse(unittest.TestCase):
    def test_queue_lifetime(self):
        for n in (0, 1, 511, 512, 513, 4095, 4096):
            self.assertEqual(V['reuse'](n), (n + 511) // 512)
        for n in (-1, 4097, 1.0, True):
            with self.subTest(n=n), self.assertRaises(ValueError):
                V['reuse'](n)
        for args in (dict(count_offset=8176), dict(count_offset=8192),
                     dict(count_offset=16384),
                     dict(entry_stride=4), dict(entry_stride=40),
                     dict(publish=False), dict(retire=False)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                V['reuse'](513, **args)

    def test_swizzle(self):
        V['layout']()
        for bad in (lambda r, p: 64 * r, lambda r, p: 64 * r + 16 * p,
                    lambda r, p: V['placement'](r, p) ^ (16 if r >= 128 else 0)):
            with self.assertRaises(ValueError):
                V['layout'](bad)

    def test_ordinary_profile(self):
        cmd = V['stage_command'](V['DIAG'], '43210')
        self.assertIn('Q4T_STUDY_GDN_PAIR=1', cmd)
        self.assertIn('/tri35/.q4t-work/profile-reuse35/', cmd[1])
        self.assertEqual(cmd[-2:], ['--port', '43210'])
        for k in ('[prediction]', '[mtp-accept]', 'mtp_workspace=0 '):
            counts = {'mtp_workspace=0 ': 1, '[prediction]': 0, '[mtp-accept]': 0}
            counts[k] ^= 1
            with self.assertRaises(ValueError):
                V['COST']['ordinary'](counts)

    def test_repair_mode(self):
        markers = [f'[gdn-handoff] width={w} slices=64 buffers=3 repair=3' for w in V['WIDTHS']]
        V['handoff'](markers)
        for bad in (markers[1:], [s.split(' repair')[0] for s in markers],
                    [markers[0], markers[0], markers[2]]):
            with self.assertRaises(ValueError):
                V['handoff'](bad)

    def test_repair_instructions(self):
        previous, new = {}, {}
        for w in V['WIDTHS']:
            previous[f'screen{w}'] = new[f'screen{w}'] = dict(digest='screen')
            previous[f'repair{w}'] = {}
            new[f'repair{w}'] = dict(usage=[64, 8, 50176, 0], waits=['0x1'],
                                     opcodes=V['PRE']['opcodes'](5, 4, 64, 0))
        V['resources'](new, previous)
        for key, field, value in (('repair1024', 'usage', [63, 0, 46096, 0]),
                                  ('repair8192', 'waits', ['0x0']),
                                  ('screen12288', 'digest', 'changed')):
            bad = deepcopy(new)
            bad[key][field] = value
            with self.assertRaises(ValueError):
                V['resources'](bad, previous)

    def test_projection_order_and_sum(self):
        grids = [[32, w, 1, 10] for op, w in V['COST']['projections']()
                 if op not in ('gdn_qkv', 'gdn_z', 'qsa_q_gate', 'shared_in', 'hc_up')] * 4
        sums = V['validate_grids'](grids, 9280)
        self.assertEqual([sums['gdn_out'], sums['hc_down'], sums['router']], [1200, 3200, 1600])
        for bad in (grids[1:], grids[::-1], grids[1:] + grids[:1], grids + grids[:1]):
            with self.assertRaises(ValueError):
                V['validate_grids'](bad, 10 * len(bad))
        with self.assertRaises(ValueError):
            V['validate_grids'](grids, 9281)

    def test_diagnostic_file_scope(self):
        keys = ('binary', 'server_log', 'tool', 'options', 'quota', 'reservation',
                'cache', 'requests', 'exit')
        raw = dict.fromkeys(keys, 123)
        raw.update(rows=[456], shutdown={'shutdown': 0}, pid=999)
        expected = V['diagnostic_files'](raw)
        self.assertEqual(expected['speeds'], {'rows': [456]})
        self.assertEqual(expected['receipt'], dict.fromkeys(keys, 123))
        self.assertEqual(expected['shutdown'], raw['shutdown'])
        for key in (*keys, 'rows', 'shutdown'):
            with self.subTest(key=key), self.assertRaises(KeyError):
                V['diagnostic_files']({k: v for k, v in raw.items() if k != key})

    def test_post_release(self):
        samples, events = [], []
        for i in range(43):
            samples.append(dict(pids=[] if i < 5 else [V['PID']], device_count=1, monotonic=i+1))
            events.append(dict(event='monitor' if i else 'preflight', pid=1, monotonic=i+1,
                               conflicts=[], unreadable_processes=[], retired_owned_contexts=[]))
        post = dict(finished=46, monotonic=45, absent_pid=V['PID'], returncode=1,
                    stdout='', stderr='', argv=['fuser', '/dev/nvidia0', '/dev/nvidiactl',
                                                '/dev/nvidia-uvm'])
        check = V['profile_samples']
        check(samples, events, 1, 0, 44, post)
        for bad in (dict(post, monotonic=43), dict(post, returncode=0), dict(post, stderr='error')):
            with self.assertRaises(ValueError):
                check(samples, events, 1, 0, 44, bad)
        samples[-1]['pids'].append(888)
        with self.assertRaises(ValueError):
            check(samples, events, 1, 0, 44, post)


if __name__ == '__main__':
    unittest.main()
