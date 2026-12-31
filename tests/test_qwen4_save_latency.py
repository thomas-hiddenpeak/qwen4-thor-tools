"""Check 35B save observations independently of the private traces."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-save-latency-20261231/verify.py'))


class SaveLatency(unittest.TestCase):
    def test_staging_keeps_all_bytes_and_both_times(self):
        line = ('[prefix-kv] request=q prefix=45049 ready=24576 blocks=60 '
                'early_bytes=503316480 tail_bytes=628563968 early_ms=351.000 '
                'tail_ms=1600.000 saved=1')
        save = dict(event='save', prefix=45049, layout='target', source='shared',
                    disk_bytes=1131884544, error='none', ms=1951.)
        row = dict(response_id='q', actual_input=45050, cache=[save])
        self.assertEqual(V['medium_transfer'](row, line),
                         (503316480, 628563968, 351., 1600.))
        for old, new in [('24576', '28672'), ('blocks=60', 'blocks=59'),
                         ('628563968', '628563967'), ('request=q', 'request=p'),
                         ('saved=1', 'saved=0')]:
            with self.assertRaises(ValueError):
                V['medium_transfer'](row, line.replace(old, new))
        with self.assertRaises(ValueError):
            V['medium_transfer'](row | dict(cache=[save | dict(ms=1600.)]), line)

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
