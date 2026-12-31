"""Check 35B save observations independently of the private traces."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-save-latency-20261231/verify.py'))


class SaveLatency(unittest.TestCase):
    def test_clip_and_bin(self):
        # Clipping the left and right crossing intervals gives distinct totals.
        line = ' '.join(f'{i * 10 - 2}' + ('W12' if i >= 16 else 'H')
                        for i in range(31))
        self.assertEqual(V['endpoints'](line, 291, 1 << 30), (133, 143, 10, 133))
        for wrong in (line.replace('158W12', '158W16'),
                      line.replace('168W12', '168W1'),
                      line.replace('158W12', '148W12')):
            with self.assertRaises(ValueError):
                V['endpoints'](wrong, 291, 1 << 30)

    def test_limit_and_attribution(self):
        classify = V['classify']
        self.assertEqual(classify(1911205, 1911205, 1911205), 'within save limit')
        self.assertIn('without consistent', classify(1911206, 955604, 955603))
        self.assertIn('both endpoints', classify(1911206, 955604, 955604))
        with self.assertRaises(ValueError):
            classify(1911206, 2000000, 0)

    def test_hash_is_nested(self):
        save = {name + suffix: 0 for name in
                'model_lock ranges cache_lock metadata open copy_api padding sha256 '
                'pwrite publish cleanup residual'.split() for suffix in ('_ms', '_cpu_ms')}
        save.update(wall_ms=56, cpu_ms=7, pwrite_ms=56, pwrite_cpu_ms=7,
                    in_write_sha256_ms=8, in_write_sha256_cpu_ms=6,
                    max_write_ms=52, slow_writes=1)
        V['accounting'](save)
        for wrong in [dict(wall_ms=64), dict(in_write_sha256_cpu_ms=8), dict(slow_writes=0)]:
            with self.assertRaises(ValueError):
                V['accounting'](save | wrong)


if __name__ == '__main__':
    unittest.main()
