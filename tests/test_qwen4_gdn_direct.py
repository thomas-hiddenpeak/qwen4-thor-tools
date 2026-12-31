"""Check direct tile ownership, eligible shapes and independent pilot gates."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-direct-20261231/verify.py'))


class DirectProjection(unittest.TestCase):
    def test_instruction_padding(self):
        body = '/*0000*/  BRA 0x20;\n/*0010*/  NOP ;\n/*0020*/  EXIT;\n'
        tail = '/*0030*/  BRA 0x30 ;\n/*0040*/  NOP;\n'
        self.assertEqual(V['instructions'](body + tail), ['BRA 0x20', 'NOP', 'EXIT'])
        with self.assertRaises(ValueError):
            V['instructions'](body + tail.replace('0x30', '0x10'))

    def test_shared_mapping(self):
        self.assertEqual(V['tile_mapping'](), 4096)
        for shape in [(64, 32), (128, 16), (256, 32)]:
            with self.assertRaises(ValueError):
                V['tile_mapping'](*shape)

    def test_group_coverage(self):
        for n, k, expected in [(8192, 2048, 65536), (4096, 2048, 32768),
                               (2048, 4096, 32768)]:
            with self.subTest(n=n, k=k):
                self.assertEqual(V['coverage'](n, k), expected)
        for other in [(8192, 4096), (2048, 2048), (4096, 2040)]:
            with self.assertRaises(ValueError):
                V['coverage'](*other)

    def test_first_token_is_independent_of_decode_gain(self):
        for length in (1024, 4096):
            before = [dict(length=length, ttft=1., latency=10., decode_tps=30.)] * 3
            after = [dict(length=length, ttft=1.001, latency=9., decode_tps=33.)] * 3
            result = V['STORAGE']['verdict'](length, before, after)
            self.assertEqual(result['misses'], ['uncached first token'])


if __name__ == '__main__':
    unittest.main()
