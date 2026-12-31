"""Check event lifetimes, release and strictly ordinary HTTP evidence."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-forward-timing-20261231/verify.py'))


class Timing(unittest.TestCase):
    def test_reports(self):
        rows = ['[sub-timing] T=17 total=2', '[qsa-subtiming] T=17 valid=1 layers=10 total=1',
                '[hc-mix-subtiming] T=17 total=1', '[layer-timing] T=17 total=2',
                '[sub-timing] T=1 total=1', '[moe-subtiming] T=1 total=1',
                '[hc-mix-subtiming] T=1 total=1', '[layer-timing] T=1 total=1']
        check = V['check_reports']
        check(rows, 17, 1)
        for i in range(len(rows)):
            for alter in (rows[:i] + rows[i + 1:], rows[:i] + rows[i: i + 1] + rows[i:]):
                with self.subTest(row=i), self.assertRaises(ValueError):
                    check(alter, 17, 1)
        for item in ('valid=0 layers=10', 'valid=1 layers=1', 'valid=1 error=aborted'):
            with self.subTest(item=item), self.assertRaises(ValueError):
                check([r.replace('valid=1 layers=10', item) for r in rows], 17, 1)

    def test_window(self):
        lease = dict(status='COMPLETED', compute_backend='nvml', child_returncode=0,
                     finished=dict(pid=9, monotonic=181.5))
        first = dict(event='lease_acquired', pid=9, monotonic=1.)
        last = dict(event='lease_released', pid=9, monotonic=181., status='COMPLETED')
        span = dict(start_monotonic_seconds=20., end_monotonic_seconds=44.,
                    within_client_boundaries=True)
        check = V['check_window']
        check(lease, [first, last], span)
        for change in (dict(pid=1), dict(status='ENV_ABORT'), dict(monotonic=181.1),
                       dict(monotonic=42.), dict(event='lease_lost')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(lease, [first, dict(last, **change)], span)

    def test_process(self):
        check = V['check_pids']
        check([dict(pids=p) for p in ([], [4], [])], 4)
        for pids in (([], []), ([], [4, 5], []), ([4], []), ([], [4])):
            with self.subTest(pids=pids), self.assertRaises(ValueError):
                check([dict(pids=p) for p in pids], 4)

    def test_host_only(self):
        host = dict(model='Thor', arch='aarch64', links=['libcudart.so'])
        with self.assertRaisesRegex(ValueError, 'counted events'):
            V['host_result'](host)


if __name__ == '__main__':
    unittest.main()
