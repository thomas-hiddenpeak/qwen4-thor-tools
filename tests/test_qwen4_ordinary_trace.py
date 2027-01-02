"""Check the 16K trace boundaries using small synthetic activity records."""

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
        run = split(rows, anchor, label, discarded=5)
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


if __name__ == "__main__":
    unittest.main()
