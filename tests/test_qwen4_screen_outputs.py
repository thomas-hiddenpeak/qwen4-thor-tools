"""Negative controls for the 35B output projection experiment."""

from pathlib import Path
import runpy
import unittest


V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-screen-outputs-20270101/verify.py'))


def checks():
    return [f'[output-check] layer={layer} rows=4074 k=4096 cols=2048 selected=4096 '
            'diff=0 selected_diff=0 nonfinite=0 first=-1 four=2 seven=2'
            for layer in range(40)]


def samples():
    controls = [dict(label='signed' if i == 0 else 'random', m=128) for i in range(10)]
    outputs = []
    for i, control in enumerate(controls):
        count = 1 if i else 128 * 2048
        outputs.append(dict(**control, widths=[2048, 0], k=4096, guards=True, trace=0,
                            flags=0, missed=[0, 0], scratch=41472, raw=[count, 0],
                            redo=[count, 0], batches=1 if i else 80, multi=0 if i else 16))
    return controls, outputs


class ScreenOutputs(unittest.TestCase):
    def test_timing_and_diagnostic_modes(self):
        check = V['check_modes']
        flag = '[output-screen] k=4096 width=2048 tile=128x128 group=7'
        single = [f'[single-screen] k=2048 width={n} tile=128x128' for n in (8192, 1024)]
        meta = dict(single=single, single_check=[], output=[flag], output_check=[])
        check(meta)
        audit = dict(meta, single_check=['control'], output_check=checks())
        check(audit, audit=True)
        for flags in ([], [flag, flag], [flag[:-1] + '4']):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                check(dict(meta, output=flags))
        with self.assertRaises(ValueError):
            check(dict(meta, output_check=checks()))
        with self.assertRaises(ValueError):
            check(dict(audit, output_check=[]), audit=True)

    def test_each_output_once_in_layer_order(self):
        check = V['output_counts']
        rows = checks()
        self.assertEqual(check(rows), {'GDN': [122880, 60, 60], 'QSA': [40960, 20, 20]})
        for bad in (rows[1:], rows * 2, rows[::-1], rows[:1] + rows[:-1]):
            with self.assertRaises(ValueError):
                check(bad)

    def test_ordered_values_and_queue_capacity(self):
        for old, new in [('k=4096', 'k=2048'), ('cols=2048', 'cols=4096'),
                         ('rows=4074', 'rows=4075'), ('selected=4096', 'selected=0'),
                         (' diff=0', ' diff=1'), ('selected_diff=0', 'selected_diff=1'),
                         ('nonfinite=0', 'nonfinite=1'), ('first=-1', 'first=0'),
                         ('four=2', 'four=5'), ('seven=2', 'seven=3'),
                         ('seven=2', 'seven=1'), ('selected=4096', 'selected=4097')]:
            rows = checks()
            rows[39] = rows[39].replace(old, new)
            with self.subTest(new=new), self.assertRaises(ValueError):
                V['output_counts'](rows)

    def test_partial_tile_limits(self):
        self.assertEqual(V['batch_limits'](4074, 4), (4080, 512))
        self.assertEqual(V['batch_limits'](4074, 7), (2544, 512))
        self.assertEqual(V['batch_limits'](129, 7), (96, 16))
        for four, seven in [(4081, 2544), (4080, 2545)]:
            rows = checks()
            rows[0] = rows[0].replace('four=2 seven=2', f'four={four} seven={seven}')
            with self.subTest(four=four, seven=seven), self.assertRaises(ValueError):
                V['output_counts'](rows)
        controls, outputs = samples()
        controls[1]['m'] = 129
        outputs[1].update(m=129, scratch=41736, redo=[129 * 2048, 0], multi=16, batches=96)
        V['check_queue'](controls, outputs)
        for multi, batches in [(17, 96), (16, 97)]:
            outputs[1].update(multi=multi, batches=batches)
            with self.subTest(multi=multi, batches=batches), self.assertRaises(ValueError):
                V['check_queue'](controls, outputs)

    def test_dense_tail_and_scratch(self):
        check = V['check_queue']
        self.assertEqual(check(*samples()), 10 * 128 * 2048)
        for index, field, value in [(0, 'm', 127), (0, 'batches', 79), (0, 'multi', 15),
                                    (0, 'raw', [1, 0]), (0, 'scratch', 41471),
                                    (1, 'widths', [2048, 1]), (1, 'k', 2048),
                                    (1, 'flags', 1), (1, 'missed', [0, 1]),
                                    (1, 'guards', False), (1, 'trace', 1),
                                    (1, 'redo', [1, 1]), (1, 'batches', 2)]:
            controls, outputs = samples()
            outputs[index][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(controls, outputs)


if __name__ == '__main__':
    unittest.main()
