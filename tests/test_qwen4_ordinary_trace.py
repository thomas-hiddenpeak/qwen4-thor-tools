"""Check the 16K trace boundaries using small synthetic activity records."""

from collections import Counter, defaultdict
from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[1]
TRACE = runpy.run_path(str(ROOT / "tools/qwen4_ordinary_trace.py"))


class OrdinaryTraceTest(unittest.TestCase):
    def test_synchronous_transfers(self):
        intervals = TRACE["copy_intervals"]
        blocks = [(2, 6, 0, 9, 4096), (20, 24, 15, 25, 4097)]
        self.assertEqual(
            intervals(blocks),
            dict(
                blocks=2,
                copy_ns=8,
                gaps_ns=14,
                between_calls_ns=6,
                raw_bytes=8193,
                aligned_bytes=12288,
            ),
        )
        for invalid in ([], blocks[::-1], [(1, 2, 1, 1, 1)], [blocks[0], (9, 11, 8, 12, 1)]):
            with self.subTest(invalid=invalid), self.assertRaises(AssertionError):
                intervals(invalid)

    def test_projection_overlap_and_drain(self):
        account = TRACE["projection_budget"]
        rows = [
            (0, 15, "Screen"),
            (1, 4, "Repair"),
            (5, 10, "outside"),
            (8, 18, "outside"),
            (21, 24, "ProjectStored"),
            (27, 33, "decode"),
        ]
        budget = account(rows)
        self.assertEqual(budget["elapsed_ns"], 24)
        self.assertEqual(budget["projection_ns"], 15)
        self.assertEqual(budget["remaining_ns"], 16)
        self.assertEqual(budget["intersection_ns"], 10)
        self.assertEqual(budget["gaps_ns"], {"outside to ProjectStored": 3})
        self.assertNotIn("decode", budget["kernels"])
        with self.assertRaises(AssertionError):
            account([(0, 25, "Repair"), *rows])
        with self.assertRaises(AssertionError):
            account([rows[2], *rows])

    def test_active_sets_group_families_and_split_partial_overlap(self):
        intervals = TRACE["active_sets"]
        rows = [(1, 6), (2, 4), (3, 7), (6, 9), (9, 10), (11, 12)]
        tags = ["moe.in", "moe.out", "hc.up", "hc.down", "chunk.vocab", "restore.output"]
        bins = intervals(0, 13, rows, tags)
        self.assertEqual(bins, {"gap": 3, "moe": 2, "hc+moe": 3, "hc": 3, "other": 2})
        record = TRACE["check_bins"](bins, [[13, 10, 3, 0, 5]])
        self.assertEqual(dict(record["union_ns"]), {"moe": 5, "hc": 6, "other": 2})
        self.assertEqual(record["alone_ns"], {"moe": 2, "hc": 3, "other": 2})
        for bad in ([12, 9, 3, 0, 5], [13, 9, 4, 0, 5], [13, 10, 3, 0, 6]):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                TRACE["check_bins"](bins, [bad])

    def test_invalid_active_set_intervals(self):
        for row, tag in (((1, 1), "hc.up"), ((0, 3), "other"), ((0, 2), "gap"),
                         ((0, 2), "hc+moe"), ((-1, 1), "ple")):
            with self.subTest(row=row, tag=tag), self.assertRaises(AssertionError):
                TRACE["active_sets"](0, 2, [row], [tag])

    def test_nested_and_concurrent_work(self):
        rows = [(0, 40), (2, 21), (36, 50), (53, 57)]
        labels = ["moe.in", "moe.core", "moe.out", "vocab"]
        window, ns, count = TRACE["window"](0, 57, rows, labels)
        self.assertEqual(window, [57, 54, 3, 0])
        self.assertEqual(sum(ns.values()), 77)
        self.assertEqual(sum(count.values()), 4)

    def test_invalid_boundaries(self):
        for rows, tags in (
            ([(1, 10)], ["other"]),
            ([(0, 5), (6, 10)], ["vocab", "vocab"]),
            ([(0, 9), (4, 10)], ["vocab", "other"]),
            ([(0, 11), (6, 10)], ["other", "vocab"]),
            ([(3, 6), (0, 10)], ["other", "vocab"]),
        ):
            with self.subTest(rows=rows), self.assertRaises(AssertionError):
                TRACE["window"](0, 10, rows, tags)

    def test_interim_scores_and_expert_union(self):
        # Five ignored scores remain in the first interval. Two expert
        # kernels overlap for two ns in each decode window.
        rows = [(i, i + 1, "chunk", 1, 1, 1, 0, 0) for i in range(5)]
        for i in range(256):
            start = 5 + 10 * i
            rows.extend(
                [
                    (start, start + 6, "moe.in", 1, 1, 1, 0, 0),
                    (start + 4, start + 8, "moe.core", 1, 1, 1, 0, 1),
                    (start + 8, start + 10, "vocab", 1, 1, 1, 0, 0),
                ]
            )

        def anchor(name, *_):
            return name in ("vocab", "chunk")

        def label(items, _):
            return [row[2] for row in items]

        split = TRACE["split"]
        intervals = defaultdict(Counter)
        run = split(rows, anchor, label, discarded=5, intervals=intervals)
        self.assertEqual(dict(intervals["first"]), {"chunk": 5, "moe": 8, "vocab": 2})
        self.assertEqual(dict(intervals["steady"]), {"moe": 1800, "vocab": 450})
        self.assertNotIn("build", intervals)
        self.assertEqual(run["windows"][0], [15, 15, 0, 0, 8])
        self.assertEqual(run["stages"]["build"]["vocab"][0], 30)
        self.assertEqual(run["stages"]["steady"]["vocab"][0], 225)
        self.assertAlmostEqual(TRACE["summarize"](run, "steady")["overlap"], 2e-6)
        with self.assertRaises(AssertionError):
            split(rows[:-1], anchor, label, discarded=5)
        run["windows"][20][4] = 11
        with self.assertRaises(AssertionError):
            TRACE["summarize"](run, "build")

    def test_reject_foreign_trace(self):
        with self.assertRaises(AssertionError):
            TRACE["reconstruct"](Path(__file__), Path(__file__))

    def test_packed_projection_order(self):
        outputs = {"gdn.out", "qsa.out"}
        positions = list(TRACE["wide"]())
        rows = [
            (i, i + 1, "Output" if name in outputs else "ProjectWide", x, 1, 1, 0, 7)
            for i, (name, x) in enumerate(positions)
        ]
        label = TRACE["packed_group"]
        self.assertEqual(list(label(rows, "steady")), [name for name, _ in positions])
        misplaced = list(rows)
        # Equal grid dimensions must not hide a swap with the PLE projection.
        first = positions.index(("gdn.out", 64))
        other = positions.index(("ple", 64))
        for i, j in [(first, other), (other, first)]:
            misplaced[i] = (*rows[i][:2], rows[j][2], *rows[i][3:])
        for bad in [misplaced, rows[2:], [(*rows[0][:3], 1, *rows[0][4:]), *rows[1:]]]:
            with self.assertRaises(AssertionError):
                list(label(bad, "steady"))
        with self.assertRaises(AssertionError):
            list(label(rows, "first"))

    def test_expert_timing_and_streams(self):
        offsets = TRACE["expert_offsets"]
        main = [
            (0, 2, "ProjectMoe", 7),
            (2, 4, "RouterTopkKernel", 7),
            (4, 6, "PrepareMoEDecodeKernel", 7),
            (6, 12, "nvjet_sm110_ootst_256x128_test", 7),
            (12, 14, "PrepareMoEDecodeKernel", 7),
            (14, 18, "nvjet_sm110_ootst_128x128_test", 7),
            (18, 19, "CombineMoEDecodeKernel", 7),
            (24, 26, "MoECombineKernel", 7),
        ]

        def example(start, stream=13):
            shared = [
                (start - 1, start, "SwiGLUKernel", stream),
                (start, start + 3, "ProjectRow", stream),
            ]
            return sorted(main + shared)

        for start, name in [
            (4, "before_up"),
            (6, "up_active"),
            (12, "between"),
            (14, "down"),
            (18, "after"),
        ]:
            self.assertEqual(offsets(example(start)), (name, (start - 6, 3, 6, 4, 26)))
        self.assertEqual(offsets(example(20, 7))[0], "after")
        overlap = example(20, 7)
        overlap[2] = (4, 9, "PrepareMoEDecodeKernel", 7)
        self.assertEqual(offsets(overlap), ("after", (14, 3, 6, 4, 26)))
        for invalid in [main, example(10, 7), example(22), example(10)[::-1]]:
            with self.subTest(rows=invalid), self.assertRaises(AssertionError):
                offsets(invalid)

    def test_missing_expert_steps(self):
        rows = [(i, i + 1, "ProjectStored", 7) for i in range(256)]
        for incomplete in [rows, rows[:-1]]:
            with self.assertRaises(AssertionError):
                TRACE["expert_order"](incomplete)


if __name__ == "__main__":
    unittest.main()
