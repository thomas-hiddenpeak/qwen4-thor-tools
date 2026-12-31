"""Negative cases for the offline 35B worker observation."""
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-waits-20261231/verify.py'))


class PrefixWaits(unittest.TestCase):
    def setUp(self):
        self.ranges = [(i * 4096, 4096) for i in range(93)]
        self.ranges.append((93 * 4096, V['SPAN'] - 93 * 4096))
        self.rows = []
        for offset, size in self.ranges:
            for leg in (0, 1):
                row = dict.fromkeys(V['FIELDS'], 0)
                row.update(offset=offset, size=size, leg=leg, before=offset + leg * size,
                           after=offset + size, wall_ns=100, cpu_ns=10, writes=1, wsect=size // 512)
                self.rows.append(row)

    def parse(self, rows, paired=True):
        lines = [' '.join(V['FIELDS'])]
        lines.extend(' '.join(str(row[key]) for key in V['FIELDS']) for row in rows)
        return V['windows']('\n'.join(lines), paired, self.ranges)

    def test_unregistered_run_or_missing_file(self):
        expected = {'observer.cpp.in', 'host.json'} | {
            f'{run}-{part}.txt' for run in V['RUNS'] for part in ('windows', 'timing')}
        self.assertEqual(V['inventory'](expected | {'verify.py', 'README.md'}), expected)
        for files in (expected | {'A3-windows.txt'}, expected - {'B2-timing.txt'}):
            with self.assertRaises(ValueError):
                V['inventory'](files)

    def test_coverage_and_legs(self):
        self.assertEqual(self.parse(self.rows), self.rows)
        self.assertEqual(self.parse(self.rows[::2], False), self.rows[::2])
        for rows in (self.rows[:-1], self.rows * 2, self.rows[::-1], self.rows[::2]):
            with self.assertRaises(ValueError):
                self.parse(rows)

    def test_rewrite_and_accounting(self):
        for mutation in (dict(before=0), dict(offset=1), dict(leg=0), dict(after=0),
                         dict(polls=1, active=2, peak=2), dict(peak=3),
                         dict(wms=-1), dict(cpu_ns=200), dict(wall_ns=0)):
            with self.assertRaises(ValueError):
                self.parse([self.rows[0], self.rows[1] | mutation, *self.rows[2:]])

    def test_busy_windows_kept_and_classified(self):
        self.assertTrue(V['matched'](self.rows[0]))
        for mutation in (dict(reads=1), dict(initial_queue=1), dict(final_queue=1),
                         dict(flushes=1), dict(discards=1), dict(wsect=9), dict(writes=0)):
            row = self.rows[0] | mutation
            result = self.parse([row, *self.rows[1:]])
            self.assertEqual(len(result), 188)
            self.assertFalse(V['matched'](result[0]))

    def test_restore_and_worker_times(self):
        text = ('[session-save-timing] request=fixture pool=shared success=1 valid=1 '
                'data_bytes=161056504 disk_bytes=161087488 file_span=161087488 '
                'incremental=0 reused_bytes=0 pwrite_calls=94 in_write_sha256_calls=94 '
                'copy_api_calls=94 publish_calls=1 wall_ms=2 pwrite_ms=1\n'
                'fixture 4074 ranges 94 digests 134 restore exact')
        self.assertEqual(V['timing'](text, self.rows), 2.)
        for old, new in (('success=1', 'success=0'), ('134', '133'), ('exact', 'failed'),
                         ('94', '188'), ('wall_ms=2', 'wall_ms=nan'),
                         ('pwrite_ms=1', 'pwrite_ms=0'), ('publish_calls=1', 'publish_calls=0')):
            with self.assertRaises(ValueError):
                V['timing'](text.replace(old, new), self.rows)


if __name__ == '__main__':
    unittest.main()
