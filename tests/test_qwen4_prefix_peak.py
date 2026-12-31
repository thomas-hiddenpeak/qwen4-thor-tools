"""Negative controls for the ordinary BF16 projection peak pilot."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-prefix-peak-20261231/verify.py'))


class PrefixPeak(unittest.TestCase):
    def test_later_stages_are_absent(self):
        names = {name for name in V['PINS'] if not name.startswith('pilot-burst')}
        V['check_scope'](names | {'README.md', 'verify.py'})
        for change in ('full-peakguard.json', 'natural.json', 'numeric-peakguard.json'):
            with self.assertRaises(ValueError):
                V['check_scope'](names ^ {change})

    def test_cancel_and_recover(self):
        V['check_ties'](16)
        with self.assertRaises(ValueError):
            V['check_ties'](64)
        cycle = [1] * 16 + [2**-20] * 32 + [-1] * 16
        self.assertEqual(V['cancellation'](cycle, -1, 16), (0, 16))
        self.assertEqual(V['cancellation'](cycle, -1, 64), (0, 0))

    def test_counts(self):
        data = [dict(zip(V['FIELDS'], values, strict=True), missed=0) for values in V['CASES']]
        with redirect_stdout(StringIO()):
            V['check_cases'](data)
        for field in ('redo', 'raw', 'missed', 'final_misses', 'final_redo'):
            other = deepcopy(data)
            other[-1][field] ^= 1
            with self.assertRaises(ValueError):
                V['check_cases'](other)
        with self.assertRaises(ValueError):
            V['check_cases'](data[:-1])

    def test_guarded_commands(self):
        for tag in (V['PILOT'], V['NUMERIC']):
            args = V['expected'](tag, '13257')
            self.assertEqual(args[4], 'Q4T_STUDY_PREFIX_PEAK=1')
            self.assertEqual(args[-2:], ['--port', '13257'])
            if tag == V['PILOT']:
                self.assertIn('/burst/.q4t-work/pilot-burst/', args[-3])
                self.assertEqual(args[args.index('--perf-lengths') + 1], '1024,4096')
            else:
                self.assertTrue(args[-3].endswith('/peakguard-numeric.py'))

    def test_short_hits_cannot_replace_first_cold(self):
        before = [dict(length=t, ttft=1, latency=9, decode_tps=30, output_sha256='same')
                  for t in (1024, 4096) for _ in range(3)]
        after = [dict(row, latency=10) for row in before]
        for row in after[4:]:
            row.update(ttft=.1, latency=8)
        with redirect_stdout(StringIO()):
            self.assertIn((4096, 'TTFT'), V['decision'](before, after))
            for i, change in [(3, dict(ttft=.95)), (1, dict(output_sha256='other')),
                              (1, dict(decode_tps=29)), (5, dict(latency=10))]:
                other = deepcopy(after)
                other[i].update(change)
                if i == 1 and 'decode_tps' in change:
                    other[2].update(change)
                with self.assertRaises(ValueError):
                    V['decision'](before, other)


if __name__ == '__main__':
    unittest.main()
