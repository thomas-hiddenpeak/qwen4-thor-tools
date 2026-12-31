"""Reject incomplete scan disassembly and preserve the ordinary gates."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-scan-20261231/verify.py'))
SAMPLE = """Function : Gdn35PrefillScan
/*0000*/ LDG.E.64 R2, [R10] ;
/*0010*/ @!P0 LDG.E.64 R6, [R12] ;
/*0020*/ FFMA R3, R4, R5, R6 ;
/*0030*/ BRA.U UP0, 0x10 ;
/*0040*/ EXIT ;
"""


class GdnScan(unittest.TestCase):
    def test_recurrence(self):
        result = V['scan_summary'](SAMPLE)
        self.assertEqual(result['counts'], {'FFMA': 1, 'LDG.E.64': 1, 'BRA.U': 1})
        self.assertEqual((result['loop_begin'], result['loop_end']), (16, 48))
        self.assertEqual(result['instructions'], 3)
        self.assertNotEqual(result['digest'],
                            V['scan_summary'](SAMPLE.replace('R4', 'R2'))['digest'])

    def test_reject_ambiguous_or_truncated(self):
        for s in (SAMPLE * 2, SAMPLE.replace('Gdn35', 'Other'),
                  SAMPLE.replace('0020', '0010'), SAMPLE.replace('0x10', '0x50'),
                  SAMPLE.replace('0020', '0060'),
                  SAMPLE.replace('EXIT', 'BRA 0x10')):
            with self.subTest(s=s), self.assertRaises(ValueError):
                V['scan_summary'](s)

    def test_first_token_still_required(self):
        for length in (1024, 4096):
            before = [dict(length=length, ttft=1., latency=10., decode_tps=30.)] * 3
            after = [dict(length=length, ttft=1.001, latency=9., decode_tps=32.)] * 3
            result = V['STORAGE']['verdict'](length, before, after)
            self.assertEqual(result['misses'], ['uncached first token'])


if __name__ == '__main__':
    unittest.main()
