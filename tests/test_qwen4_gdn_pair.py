"""Protect the paired projection study's ordinary HTTP and repair checks."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-pair-20270101/verify.py'))


def samples(cold, total):
    return [dict(length=n, prompt_sha256='a' * 64, output_sha256='f' * 64,
                 decode_tps=36., latency=total, ttft=cold if n == 1024 or i == 0 else .1)
            for n in (1024, 4096) for i in range(3)]


def cases():
    rows = [('random', m) for m in (128, 129, 257, 512)]
    rows += [(n, 128) for n in ('half_ulp', 'signed', 'grouped', 'shifted', 'repeated', 'inside')]
    for label, m in rows:
        total = [m * 8192, m * 4096]
        tiles = 96 * ((m + 127) // 128)
        yield dict(label=label, m=m, k=2048, widths=[8192, 4096], guards=True,
                   scratch=(12288 + m + m % 2) * 4 + m * 1536, flags=0, trace=0,
                   missed=[0, 0], raw=total, redo=total, multi=tiles, batches=8 * tiles)


class GdnPair(unittest.TestCase):
    def setUp(self):
        self.base = samples(1., 10.)
        self.after = samples(.95, 9.)

    def failures(self):
        return V['compare'](self.base, self.after)[1]

    def test_cold_selection(self):
        self.after[0]['ttft'] = 2.
        self.assertEqual(self.failures(), [])
        self.after[1]['ttft'] = self.after[3]['ttft'] = .950001
        self.assertEqual(self.failures(), [(1024, 'cold'), (4096, 'cold')])

    def test_no_trade(self):
        self.after[0]['latency'] = 10.
        for row in self.after[4:]:
            row.update(decode_tps=35.999, latency=10.)
        self.assertEqual(self.failures(), [(1024, 'first'), (4096, 'decode'), (4096, 'median')])

    def test_text_and_counts(self):
        self.after[-1]['output_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            self.failures()
        self.after.pop()
        with self.assertRaises(ValueError):
            self.failures()

    def test_two_widths_and_guards(self):
        self.assertEqual(V['check_cases'](list(cases())), 22044672)
        for i, key, value in [(1, 'scratch', 247815), (1, 'guards', False),
                              (2, 'widths', [4096, 8192]), (3, 'flags', 1),
                              (4, 'trace', 1), (5, 'missed', [0, 1]), (6, 'batches', 767),
                              (7, 'raw', [1, 1]), (8, 'multi', 0), (9, 'redo', [1])]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                items = list(cases())
                items[i][key] = value
                V['check_cases'](items)
