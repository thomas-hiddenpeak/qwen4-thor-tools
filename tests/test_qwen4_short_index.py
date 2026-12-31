"""Host invariants for short-context, non-speculative 35B scoring."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-short-index-20261231/verify.py'))


class ShortIndex(unittest.TestCase):
    def test_complete_groups_and_partial_tails(self):
        V['check_boundary']()
        for p in (-1, True, 4.0):
            with self.assertRaises(ValueError):
                V['classify'](p)
        self.assertEqual(V['selected_slots'](2050, None), list(range(2051)))
        self.assertEqual(V['classify'](2051), 'ranked')
        self.assertEqual(V['classify'](8194), 'ranked')
        self.assertEqual(V['classify'](8195), 'long')

    def test_ranked_blocks_and_mask(self):
        slots = V['selected_slots'](2054, [512, *range(511)])
        self.assertEqual(slots[:4], list(range(2048, 2052)))
        self.assertEqual(slots[-3:], [2052, 2053, 2054])
        for invalid in [list(range(511)), [513, *range(511)], [0, *range(511)]]:
            with self.assertRaises(ValueError):
                V['selected_slots'](2054, invalid)
        self.assertEqual(V['score_slots'](513)[512:514], [(512, True), (513, False)])
        self.assertEqual(V['score_slots'](2048)[-1], (2047, True))
        for invalid in (512, 2049, 1024.0):
            with self.assertRaises(ValueError):
                V['score_slots'](invalid)

    def test_lane_reorder_duplicate_and_wrong_warp(self):
        lanes = list(V['output_lanes']())
        for bad in [lanes[:-1], [lanes[1], lanes[0], *lanes[2:]],
                    [lanes[1], *lanes[1:]], [(0, 0, -1, 64), *lanes[1:]]]:
            with self.assertRaises(ValueError):
                V['check_lanes'](bad)

    def test_higher_decode_does_not_override_cold_wait(self):
        base = [dict(length=4096, latency=12., decode_tps=30., ttft=3.)] * 3
        rows = [dict(length=4096, latency=t, decode_tps=31., ttft=f)
                for t, f in [(12.1, 4.), (10., .25), (10., .25)]]
        verdict = V['PREV']['verdict'](4096, base, rows)
        self.assertEqual(verdict['misses'], ['uncached first token', 'first total'])
        with self.assertRaises(ValueError):
            V['PREV']['verdict'](4096, base, rows[1:])

    def test_swapped_source_or_workspace_fails(self):
        source, ws, binary = V['CANDIDATE']
        for actual in [(ws, source, binary), (source, ws, 'x' * 64)]:
            a, b, c = actual
            with self.assertRaises(ValueError):
                V['CHECK'].ordinary('idx35', dict(workspace=b, binary=c), dict(source=a, workspace=b))

    def test_lease_requires_the_expected_owner(self):
        def owners(*pids):
            return [dict(monotonic=i + 1, device_count=1, pids=[p] if p else [])
                    for i, p in enumerate(pids)]

        verify = V['TILES']['GDN']['ordered_pids']
        verify(owners(0, 7, 7, 0), 0, 5, [7])
        for seq in [(0, 8, 0), (0, 7, 9, 0), (7, 0), (0, 7)]:
            with self.assertRaises(ValueError):
                verify(owners(*seq), 0, 5, [7])


if __name__ == '__main__':
    unittest.main()
