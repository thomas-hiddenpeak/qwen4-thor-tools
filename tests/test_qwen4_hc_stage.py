"""Check the ordinary HC staging schedule and instrumented sample split."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-hc-stage-20261231/verify.py'))


def example():
    chunks = [4095, 1]
    row = dict(chunks=chunks, prefill_ms={}, decode_mean_ms={})
    lines = []
    for group in ('layer-timing', 'sub-timing', 'hc-mix-subtiming',
                  'qsa-subtiming', 'moe-subtiming'):
        if group == 'qsa-subtiming':
            row['prefill_ms'][group] = [dict(T=4095, valid=1, layers=10)]
            lines.append('[qsa-subtiming] T=4095 valid=1 layers=10')
            continue
        if group != 'moe-subtiming':
            row['prefill_ms'][group] = [dict(T=n, total=4) for n in chunks]
            lines.extend(f'[{group}] T={n} total=4' for n in chunks)
        row['decode_mean_ms'][group] = dict(T=1, total=2)
        lines.extend([f'[{group}] T=1 total=2'] * 255)
    return lines, [row]


class HcStage(unittest.TestCase):
    def test_drain_and_writes(self):
        self.assertEqual(V['ring'](), (1024, 260))
        for change in (dict(distance=4), dict(distance=2), dict(wait=4),
                       dict(wait=2), dict(blocks=64), dict(blocks=66)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                V['ring'](**change)

    def test_decode_split(self):
        lines, rows = example()
        V['timings'](lines, rows)
        for changed in (lines[:-1], lines + lines[-1:], lines[:1] + lines[2:],
                        lines[:1] + [lines[2], lines[1]] + lines[3:]):
            with self.assertRaises(ValueError):
                V['timings'](changed, rows)
        rows[0]['decode_mean_ms']['layer-timing']['total'] = 3
        with self.assertRaises(ValueError):
            V['timings'](lines, rows)


if __name__ == '__main__':
    unittest.main()
