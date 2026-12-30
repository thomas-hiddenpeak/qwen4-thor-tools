"""Exercise the non-speculative cold and warm observation gates."""

from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-reduce-20261231/verify.py'))


class OrdinaryPrefill(unittest.TestCase):
    def test_long_tier_protection(self):
        check = V['first_guard']
        for n in (45056, 204800):
            self.assertFalse(check(.009999, n))
            self.assertTrue(check(.01, n))
        for n in (1024, 4096, 8192):
            self.assertFalse(check(0, n))
            self.assertTrue(check(.00001, n))

    def test_uncached_measurement(self):
        tiers = [1024, 4096, 45056]
        before = [dict(length=n, ttft=10.) for n in tiers for _ in range(3)]
        after = [dict(row, ttft=t) for row, t in zip(
            before, [11., 9., 9.99, 10., 1., 1., 9.91, 1., 1.], strict=True)]

        def compare(a, b, ns):
            self.assertEqual(ns, tiers)
            return dict(changes={n: dict(decode_gain=g)
                                 for n, g in zip(ns, [.05, .0499, .02], strict=True)},
                        misses=[[45056, 'first total']])

        with patch.dict(V['CHECK'].RULES, decode_decision=compare):
            result = V['judge'](before, after, tiers)
            self.assertEqual(result['misses'], [[45056, 'first total'], [4096, 'short decode'],
                                                 [4096, 'uncached first token'],
                                                 [45056, 'uncached first token']])

    def test_no_go_prevents_followup(self):
        parent = V['CHECK']
        compare = V['pilot'].__globals__
        with patch.dict(compare, RAW={'cold-gdnfold': (), 'pilot-gdnfold': ()}), \
                patch.object(parent, 'scope'), patch.object(parent, 'control'), \
                patch.dict(compare, pilot=lambda *args: (['stop'], 1)):
            with self.assertRaisesRegex(ValueError, 'continued after stop'):
                V['pilots']()

    def test_split_does_not_shortcut_ttft(self):
        def record(save, ttft, latency):
            return dict(rows=[dict(ttft=ttft, latency=latency)], save=save)
        with patch.dict(V['CHECK'].PRIOR['V'], save_ms=lambda x: x['save']):
            delta = V['split'](record(1000, 12., 22.), record(3000, 13., 21.5))
            self.assertEqual(delta, (2000, -1000, -1500))
            self.assertFalse(V['first_guard'](1 - 13. / 12., 45056))

    def test_response_identity_and_finite_cache_time(self):
        def row(reply, ms=1.25):
            return dict(ttft=1., response_id=reply, cache=[dict(ms=ms)])
        previous = set()
        V['responses']([row('a')], [row('b')], previous, 1)
        for collision in ('a', 'b', 'c'):
            with self.assertRaisesRegex(ValueError, 'reused response'):
                V['responses']([row('c')], [row(collision)], previous, 1)
        for invalid in (True, False, float('nan'), float('inf'), -1, 1000):
            with self.assertRaises(ValueError):
                V['responses']([row('c')], [row('d', invalid)], previous, 1)


if __name__ == '__main__':
    unittest.main()
