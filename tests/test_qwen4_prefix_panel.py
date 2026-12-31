"""Offline panel loads, lease command and no-speculation safeguards."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-panel-20261231/verify.py'))


class PrefixPanel(unittest.TestCase):
    def test_pairs_boundaries_and_distinct_column_tiles(self):
        # Column zero has 257 groups in the first half, only one in the
        # second. Column one needs one pass in both halves.
        tiles = [[0, 0]] * 32
        tiles[0], tiles[16] = [1028, 257], [1, 1]
        tiles[1] = tiles[17] = [1024, 256]
        case = dict(k=2048, n=1024, m=128, tiles=tiles, redo=3077)
        size = 2048 * 2
        self.assertEqual(V['reads'](case), (128 * (32 + 5) * size, 192 * (16 + 3) * size))
        for invalid in [dict(case, redo=1), dict(case, tiles=tiles[:-1]),
                        dict(case, tiles=[[1028, 256]] + tiles[1:])]:
            with self.assertRaises(ValueError):
                V['reads'](invalid)

    def test_padded_half_and_resident_up(self):
        for m, old, new in [(1, 1, 1), (65, 2, 1), (128, 2, 1), (129, 3, 2)]:
            case = dict(k=4096, n=2048, m=m, tiles=[[0, 0]] * (32 * old), redo=0)
            self.assertEqual(V['reads'](case), (old * 32 * 128 * 8192, new * 32 * 192 * 8192))
        resident = dict(k=256, n=8192, m=32, tiles=[[1024, 256]] * 256, redo=1024 * 256)
        self.assertEqual(V['reads'](resident), (256 * 64 * 512,) * 2)

    def test_gate_requires_both_cold_tiers_and_decode(self):
        def rows():
            return [dict(length=t, ttft=1., latency=4., output_sha256='x', decode_tps=30.)
                    for t in (1024, 4096) for _ in range(3)]

        pilot = [dict(r, ttft=.9, latency=3.) for r in rows()]
        pilot[3]['ttft'] = .96
        pilot[0]['decode_tps'] = pilot[1]['decode_tps'] = 29.
        with redirect_stdout(io.StringIO()):
            misses = V['AREA']['decide'](rows(), pilot)
        self.assertEqual(misses, [(4096, 'TTFT'), (1024, 'decode')])

    def test_isolated_commands(self):
        pilot = V['expect_command']('pilot-panel', '10001')
        probe = V['expect_command']('probe-panel', '10002')
        self.assertIn(V['FLAG'] + '=1', pilot)
        self.assertIn('1024,4096', pilot)
        self.assertTrue(probe[-3].endswith('/panel-program/probe'))
        self.assertNotIn('--model-dir', probe)
        self.assertNotIn('regarea', ' '.join(probe + pilot))

    def test_reject_trace_or_stack_aliasing(self):
        kernels = {}
        for k in ('256', '2048', '4096'):
            short = k == '256'
            row = dict(HMMA=32 if short else 16, SHARED=36100 if short else 40968,
                       LOCAL=0, REG=99 if short else 122, STACK=0, STL=0, LDL=0)
            kernels[k] = row
            kernels[k + '-trace'] = row if short else dict(row, REG=128, STACK=120, STL=49, LDL=29)
        V['check_resources'](kernels)
        with self.assertRaises(ValueError):
            V['check_resources']({**kernels, '2048': kernels['2048-trace']})
        with self.assertRaises(ValueError):
            V['check_resources']({**kernels, '4096': dict(kernels['4096'], LDL=1)})
