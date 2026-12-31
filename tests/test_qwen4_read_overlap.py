"""Negative controls for the ordinary 200K shared KV restore gates."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-read-overlap-20261231/verify.py'))


def rows(ms, seconds):
    shared = dict(source='shared', prefix=204788, layout='target', error='none')
    cold = [dict(event='restore', prefix=0, error='none', source='session', layout='target'),
            dict(shared, event='save')]
    return [dict(actual_input=204789, actual_output=256, prompt_sha256='a' * 64,
                 output_sha256='b' * 64, ttft=seconds, latency=seconds + 8,
                 cache=[dict(shared, event='restore', ms=ms)] if i else cold)
            for i in range(3)]


class SharedReads(unittest.TestCase):
    def setUp(self):
        self.before = rows(4000, 6)
        self.after = rows(3600, 5)

    def check(self):
        return V['check_hits'](self.before, self.after)['misses']

    def test_cutoff_uses_both_hits(self):
        self.assertEqual(self.check(), [])
        self.after[2]['cache'][0]['ms'] += .001
        self.assertEqual(self.check(), ['restore time'])

    def test_one_equal_first_token_or_total_fails(self):
        for index in (1, 2):
            self.after[index]['ttft'] = 6
            self.assertEqual(self.check(), [f'hit {index} first token'])
            self.after[index]['ttft'] = 5
        for index in (0, 1, 2):
            self.after[index]['latency'] = 14
            self.assertEqual(self.check(), [f'individual total {index + 1}'])
            self.after[index]['latency'] = 13

    def test_cache_identity_and_timing(self):
        for bad in [dict(event='save'), dict(prefix=204787), dict(source='session'),
                    dict(error='timeout'), dict(layout='mtp'), dict(ms=0),
                    dict(ms=5000), dict(ms=float('nan'))]:
            self.after = rows(3600, 5)
            self.after[1]['cache'][0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.check()

    def test_cold_and_incomplete_restore(self):
        self.after[0]['cache'][0]['prefix'] = 204788
        with self.assertRaises(ValueError):
            self.check()
        self.after = rows(3600, 5)[:-1]
        with self.assertRaises(ValueError):
            self.check()
        self.after = rows(3600, 5)
        self.after[1]['cache'] *= 2
        with self.assertRaises(ValueError):
            self.check()

    def test_input_and_output(self):
        for bad in [dict(actual_output=255), dict(actual_input=204788),
                    dict(output_sha256='c' * 64), dict(prompt_sha256='d' * 64)]:
            self.after = rows(3600, 5)
            self.after[2].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.check()

    def test_no_speculative_credit(self):
        def report(name, speed):
            return {'rows': [dict(length=n, kind='measure',
                                  **{name: dict(first_s=1, decode_tps=speed, elapsed_s=8),
                                     'reference': dict(first_s=3, decode_tps=5, elapsed_s=60)})
                             for n in [1024, 4096, 16384] for _ in range(3)]}
        result = V['PARENT']['ordinary_comparison'](
            report('q4t', 32), report('q4t', 35), report('plain', 42))
        for tier in result.values():
            self.assertFalse(tier['meets_reference']['decode_tps'])
            self.assertEqual(tier['vllm_without_speculation']['decode_tps'], 42)
