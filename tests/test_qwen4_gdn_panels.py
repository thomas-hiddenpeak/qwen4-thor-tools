"""Keep the ordinary incremental comparison separate from profiler diagnostics."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-panels-20270101/verify.py'))


def requests(cold=100, total=200):
    return [dict(length=n, ttft=cold if n == 1024 or i == 0 else 1, latency=total)
            for n in (1024, 4096) for i in range(3)]


def diagnostic():
    owners = [[] for _ in range(5)] + [[V['PID']] for _ in range(39)]
    samples = [dict(device_count=1, pids=p, monotonic=2 * i + 1)
               for i, p in enumerate(owners)]
    polls = [dict(event='monitor' if i else 'preflight', pid=9, monotonic=2 * i + 2,
                  conflicts=[], unreadable_processes=[], retired_owned_contexts=[])
             for i in range(len(samples))]
    return samples, polls, 9, 0, 89, dict(monotonic=90, pids=[])


class Panels(unittest.TestCase):
    def test_two_percent_boundary_and_first_total(self):
        check = V['incremental']
        self.assertEqual(check(requests(), requests(98, 199)), [])
        self.assertEqual(check(requests(), requests(98.01, 200)),
                         [(1024, 'cold'), (1024, 'first total'),
                          (4096, 'cold'), (4096, 'first total')])
        with self.assertRaises(ValueError):
            check(requests(), requests()[:-1])

    def test_cold_median_and_shared_hits(self):
        rows = requests(98, 199)
        rows[0]['ttft'] = rows[3]['ttft'] = 100
        self.assertEqual(V['incremental'](requests(), rows), [(4096, 'cold')])
        rows[1]['ttft'] = 99
        self.assertEqual(V['incremental'](requests(), rows), [(1024, 'cold'), (4096, 'cold')])

    def test_owner_until_last_diagnostic_sample_only(self):
        check = V['profile_samples']
        check(*diagnostic())
        for index, owners in [(0, [V['PID']]), (5, [7]), (43, []), (43, [V['PID'], 7])]:
            data = diagnostic()
            data[0][index]['pids'] = owners
            with self.subTest(index=index, owners=owners), self.assertRaises(ValueError):
                check(*data)
        for field, value in [('pids', [V['PID']]), ('monotonic', 89)]:
            data = diagnostic()
            data[-1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(*data)

    def test_monitor_integrity(self):
        for key, value in [('conflicts', [7]), ('unreadable_processes', [7]),
                           ('retired_owned_contexts', [7]), ('pid', 7),
                           ('monotonic', 91), ('event', 'preflight')]:
            data = diagnostic()
            data[1][6][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                V['profile_samples'](*data)
        data = diagnostic()
        data[1].pop()
        with self.assertRaises(ValueError):
            V['profile_samples'](*data)
