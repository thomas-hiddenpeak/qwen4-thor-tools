"""Regression controls for the 35B row-grouped corrections."""

from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-prefix-queue-20261231/verify.py'))


class PrefixQueue(unittest.TestCase):
    def test_group_tails(self):
        V['mask_coverage']()
        self.assertEqual(V['unpack_row'](0, 31), [0, 1, 2, 3, 4])
        self.assertEqual(V['unpack_row'](63, 31 << 59), list(range(59, 64)))
        for row, mask in [(64, 0), (-1, 1), (0, -1), (0, 1 << 64)]:
            with self.assertRaises(ValueError):
                V['unpack_row'](row, mask)

    def test_batch_transition(self):
        case = dict(m=65, n=64, tiles=[[4096, 1024], [64, 16]], redo=4160)
        self.assertEqual(V['schedule'](case), (1040, 9, 5))
        one = dict(m=64, n=64, tiles=[[1024, 256]], redo=1024)
        self.assertEqual(V['schedule'](one), (256, 2, 1))
        for tiles in ([[4096, 1024]], [[4096, 1024], [65, 16]], [[4096, 1023], [64, 16]],
                      [[4096, 1024], [63, 16]], [[4096, 1024], [64, 17]]):
            with self.assertRaises(ValueError):
                V['schedule'](dict(case, tiles=tiles))

    def test_failure_preserved(self):
        a = dict(length=1024, prompt_sha256='same', output_sha256='wrong')
        b = dict(a, output_sha256='right')
        V['check_outputs'](V['BEFORE'], [a] * 3, [b] * 3)
        V['check_outputs'](V['AFTER'], [b] * 6, [b] * 6)
        for tag, rows in [(V['BEFORE'], [b] * 3), (V['BEFORE'], [a] * 6),
                          (V['AFTER'], [a] * 6), (V['AFTER'], [dict(b, prompt_sha256='other')] * 6)]:
            with self.assertRaises(ValueError):
                V['check_outputs'](tag, rows, [b] * 6)

    def test_lease_commands(self):
        for tag in (V['BEFORE'], V['AFTER'], V['PROBE']):
            args = V['expected'](tag, '8001')
            self.assertEqual(args[4], 'Q4T_STUDY_PREFIX_PEAK=1')
            self.assertIn('/' + tag + '/', args[1])
            self.assertEqual(args[-2:], ['--port', '8001'])
            if tag == V['PROBE']:
                self.assertTrue(args[5].endswith('/peakfixed-program/probe'))
            else:
                self.assertTrue(args[-3].endswith('/burst/.q4t-work/pilot-burst/http/results.json'))


if __name__ == '__main__':
    unittest.main()
