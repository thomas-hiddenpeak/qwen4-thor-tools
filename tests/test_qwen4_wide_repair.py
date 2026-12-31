"""Negative controls for the 35B paired-mask prefill study."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-wide-repair-20261231/verify.py'))


class WideRepair(unittest.TestCase):
    def test_join_both_halves_on_the_same_row(self):
        case = dict(m=2, n=128, k=2048, population='03000001', redo=4,
                    tiles=[[3, 1], [1, 1]])
        self.assertEqual(V['batches'](case), (2, [1], 0))
        case['population'] = '03000100'
        self.assertEqual(V['batches'](case), (2, [1], 1))

    def test_dense_batches_and_partial_last_row(self):
        for m, sweeps in [(16, [1]), (17, [2]), (128, [8]), (129, [8, 1])]:
            tiles = [[64 * min(64, m - r), 16 * min(64, m - r)]
                     for r in range(0, m, 64) for _ in range(2)]
            case = dict(k=2048, m=m, n=128, population='40' * (2 * m), redo=m * 128, tiles=tiles)
            self.assertEqual(V['batches'](case)[1], sweeps)

    def test_invalid_counts_and_original_tiles(self):
        case = dict(m=1, n=128, k=2048, population='0100', redo=1, tiles=[[1, 1], [0, 0]])
        for change in (dict(population='4100', redo=65), dict(population='0001'), dict(redo=0),
                       dict(population='01'), dict(tiles=[[1, 0], [0, 0]]), dict(k=4096)):
            with self.assertRaises(ValueError):
                V['batches'](dict(case, **change))

    def test_decode_uses_post_first_token_interval(self):
        row = dict(ttft=3., latency=13., actual_output=256, decode_tps=25.5)
        V['client_timing']([row])
        for speed in (256 / 10, 255 / 13, float('nan')):
            with self.assertRaises(ValueError):
                V['client_timing']([dict(row, decode_tps=speed)])

    def test_no_hit_can_mask_slow_first_request(self):
        rows = [dict(length=n, ttft=t, latency=10., decode_tps=30., output_sha256='same')
                for n in [1024, 4096] for t in [4., 2., 2.]]
        fast = [dict(r, ttft=r['ttft'] / 2, latency=9.) for r in rows]
        fast[3]['ttft'] = 4.1
        fast[2]['decode_tps'] = fast[1]['decode_tps'] = 29.99
        self.assertEqual(V['AREA']['decide'](rows, fast), [(4096, 'TTFT'), (1024, 'decode')])

    def test_exact_command(self):
        args = V['expected_command'](V['PILOT'], '5050')
        self.assertIn('Q4T_STUDY_PREFIX_AREA=1', args)
        self.assertIn('1024,4096', args)
        self.assertTrue(args[args.index('--reference') + 1].endswith(
            '/readpipe/.q4t-work/readpipe-validation/performance/results.json'))
        self.assertNotIn('--model-dir', V['expected_command'](V['PROBE'], '5050'))
