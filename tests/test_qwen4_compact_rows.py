"""Offline negative controls for the compact prefill decision."""

from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-compact-rows-20261231/verify.py'))


def rows(tps, latency):
    return [dict(length=n, ttft=1. if n == 4096 and i > 0 else 5., decode_tps=tps,
                 latency=latency, prompt_sha256='a' * 64, output_sha256='b' * 64)
            for n in (1024, 4096) for i in range(3)]


class CompactRows(unittest.TestCase):
    def test_unique_output_ownership(self):
        self.assertEqual(V['tile'](), 104 * 128)
        for threads in (192, 207, 209, 224):
            with self.assertRaises(ValueError):
                V['tile'](104, threads)

    def test_committed_blocks(self):
        for length in (204788, 204799):
            self.assertEqual(V['staged'](length, 200704), (490, 60, 550 << 23))
        for prefix, ready in [(45049, 40960), (204788, 196608), (204788, 200703),
                              (204788, 204788), (204788, 204800), (204788, 0)]:
            with self.assertRaises(ValueError):
                V['staged'](prefix, ready)

    def test_raw_capacity_has_one_unambiguous_record(self):
        # Parsed values and lifetime counters are checked separately by the parent.
        with patch.dict(V['PRIOR'], check_capacity=lambda _: None):
            line = V['RAW']
            V['capacity']({'capacity': {'raw_lines': [line]}})
            for raw in (None, [], [line, line], [line + ' bogus'], [line.replace('4096', '8192')]):
                with self.assertRaises(ValueError):
                    V['capacity']({'capacity': {'raw_lines': raw}})

    def test_no_rounding_or_masking_by_hits(self):
        before, after = rows(100., 8.), rows(102., 7.)
        self.assertFalse(V['decision'](before, after)[1])
        after[0]['ttft'] += .000065
        after[1]['ttft'] += .000065
        after[3]['ttft'] += .000065
        after[5]['latency'] = 8.
        self.assertEqual(V['decision'](before, after)[1], [
            (1024, 'uncached first token'), (4096, 'uncached first token'),
            (4096, 'subsequent total')])

    def test_decode_threshold(self):
        before, after = rows(100., 8.), rows(101.999999, 7.)
        self.assertEqual(V['decision'](before, after)[1], [(1024, 'decode'), (4096, 'decode')])
