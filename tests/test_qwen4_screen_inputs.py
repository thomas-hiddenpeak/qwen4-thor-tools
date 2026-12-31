"""Negative controls for the two ordinary 35B prefill projections."""

from pathlib import Path
import runpy
import unittest


V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-screen-inputs-20270101/verify.py'))


def events():
    return [f'[single-check] layer={layer} rows=4074 cols={n} selected=1 '
            'diff=0 selected_diff=0 nonfinite=0 first=-1'
            for layer in range(40)
            for n in ((8192, 1024) if layer in range(3, 40, 4) else (1024,))]


def cases():
    records = [dict(label='random', m=128) for _ in range(10)]
    records[1]['label'] = 'grouped'
    for n in (8192, 1024):
        for sample in records[:10]:
            dense = sample['label'] == 'grouped'
            count = 128 * n if dense else 1
            blocks = n // 128
            records.append(dict(**sample, widths=[n, 0], k=2048, guards=True, trace=0,
                                flags=0, missed=[0, 0], scratch=(128 + n) * 4 + n * 16,
                                raw=[count, 0], redo=[count, 0],
                                batches=8 * blocks if dense else 1,
                                multi=blocks if dense else 0))
    return records


class ScreenInputs(unittest.TestCase):
    def test_separate_timing_from_comparison(self):
        check = V['single_modes']
        markers = [f'[single-screen] k=2048 width={n} tile=128x128' for n in (8192, 1024)]
        check(dict(single=markers, single_check=[]))
        check(dict(single=markers, single_check=events()), audit=True)
        for lines in (markers[:1], markers[1:] * 2, markers + ['extra']):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                check(dict(single=lines, single_check=[]))
        with self.assertRaises(ValueError):
            check(dict(single=markers, single_check=events()))
        with self.assertRaises(ValueError):
            check(dict(single=markers, single_check=[]), audit=True)

    def test_order_and_coverage(self):
        check = V['check_single']
        rows = events()
        self.assertEqual(check(rows), {8192: 10, 1024: 40})
        for bad in (rows[:-1], rows + rows[:1], rows[:3] + rows[4:],
                    rows[:3] + [rows[4]] + rows[4:], rows[::-1]):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                check(bad)

    def test_strict_output_and_repair_count(self):
        for old, new in [('rows=4074', 'rows=4075'), ('selected=1', 'selected=0'),
                         ('selected=1', 'selected=33374208'), (' diff=0', ' diff=1'),
                         ('selected_diff=0', 'selected_diff=1'), ('first=-1', 'first=0'),
                         ('nonfinite=0', 'nonfinite=1'), ('cols=8192', 'cols=1024')]:
            rows = events()
            rows[3] = rows[3].replace(old, new)
            with self.subTest(change=old), self.assertRaises(ValueError):
                V['check_single'](rows)

    def test_column_widths_padding_and_masks(self):
        check = V['single_cases']
        self.assertEqual(check(cases()), 1280 * (8192 + 1024))
        for index, field, value in [(10, 'widths', [8192, 4096]), (20, 'guards', False),
                                    (20, 'trace', 1), (11, 'scratch', 0), (21, 'flags', 1),
                                    (10, 'missed', [0, 1]), (20, 'raw', [2, 0]),
                                    (20, 'redo', [1, 1]), (11, 'batches', 511),
                                    (21, 'multi', 9), (11, 'raw', [1, 0])]:
            records = cases()
            records[index][field] = value
            with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                check(records)

    def test_same_ordinary_controls_and_step_cost(self):
        def table(first, rate, total):
            current = dict(first_s=first, decode_tps=rate, elapsed_s=total)
            reference = dict(first_s=1, decode_tps=50, elapsed_s=7)
            return {n: dict(previous_q4t=dict(current, first_s=3, decode_tps=20, elapsed_s=16),
                            candidate_q4t=current, vllm_without_speculation=reference)
                    for n in ('1024', '4096', '16384')}

        delta = V['ordinary_deltas']
        old, new = table(2, 25, 13), table(1.5, 25, 12.5)
        self.assertEqual(delta(old, new)['16384'],
                         ((-500, 0, -500), (500, 20, 5500)))
        for key in ('previous_q4t', 'vllm_without_speculation'):
            bad = table(1.5, 25, 12.5)
            bad['16384'][key] = dict(bad['16384'][key], decode_tps=100)
            with self.assertRaises(ValueError):
                delta(old, bad)
        del new['4096']
        with self.assertRaises(ValueError):
            delta(old, new)
