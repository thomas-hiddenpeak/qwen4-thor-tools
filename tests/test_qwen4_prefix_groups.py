"""Offline guards for the shared target prefix study."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-groups-20261231/verify.py'))


class PrefixGroups(unittest.TestCase):
    def test_layout_keeps_logical_checksums(self):
        for rows, expected in [(4074, (94, 21, 161087488, 134)),
                               (8158, (104, 40, 257843200, 164)),
                               (45049, (204, 140, 1131880448, 374))]:
            self.assertEqual(V['groups'](rows), expected)
            for parts in V['layout'](rows):
                self.assertTrue(0 < len(parts) <= 16 and sum(parts) <= 8 << 20)
                self.assertTrue(all(p > 0 and p % 4096 == 0 for p in parts))
        for n in (True, 0, 4.0, 262145):
            with self.assertRaises(ValueError):
                V['layout'](n)

    def test_single_save_and_original_bytes(self):
        line = '[prefix-group] blocks=94 writes=21 bytes=161087488 hashes=134'
        save = dict(event='save', prefix=4074, disk_bytes=161091584)

        def check(lines, events):
            V['check_groups'](dict(groups=lines), [dict(cache=events)], 4074)

        check([line], [save])
        for bad in [[], [line] * 2, [line.replace('21', '20')], [line.replace('134', '21')]]:
            with self.assertRaises(ValueError):
                check(bad, [save])
        for bad in [[], [save] * 2, [dict(save, disk_bytes=161087487)], [dict(save, prefix=4073)]]:
            with self.assertRaises(ValueError):
                check([line], bad)

    def test_worker_offsets_and_times(self):
        for grouped, count in [(False, 94), (True, 21)]:
            sizes = V['layout'](4074)
            prefix = '[prefix-group] blocks=94 writes=21 bytes=161087488 hashes=134\n' if grouped else ''
            lengths = list(map(sum, sizes)) if grouped else [n for group in sizes for n in group]
            calls = f'span=161087488 allocated=161091584 extents=18 calls={count}\n'
            offset = 0
            for length in lengths:
                calls += f'{offset} {length} 1000000 50000\n'
                offset += length
            timing = (prefix + '[session-save-timing] request=fixture pool=shared success=1 valid=1 '
                      'data_bytes=161056504 disk_bytes=161087488 file_span=161087488 '
                      f'allocated_bytes=161091584 copy_api_calls=94 in_write_sha256_calls={count} '
                      f'pwrite_calls={count} pwrite_ms=100 wall_ms=120 in_write_sha256_ms=70\n'
                      'fixture 4074 ranges 94 digests 134 restore exact\n')
            _, wall, cpu = V['worker'](calls, timing, grouped)
            self.assertEqual((wall, cpu), (count, count / 20))
            for bad in [calls.replace('\n0 ', '\n1 '), calls.replace(' 50000', ' 0'),
                        calls.replace(' 1000000 ', ' 10000000 '), calls.rsplit('\n', 2)[0]]:
                with self.assertRaises(ValueError):
                    V['worker'](bad, timing, grouped)
            for bad in ['success=1', 'restore exact', 'disk_bytes=161087488']:
                with self.assertRaises(ValueError):
                    V['worker'](calls, timing.replace(bad, bad + '0'), grouped)

    def test_faster_decode_does_not_mask_cold_failure(self):
        result = {'1024': dict(misses=[], total_ms=[-1.] * 3),
                  '4096': dict(misses=['uncached first token', 'first total'],
                               total_ms=[1095., -482., -527.])}
        V['decision'](V['PRIOR']['misses'](result, True))
        with self.assertRaises(ValueError):
            V['decision'](V['PRIOR']['misses'](result, False))


if __name__ == '__main__':
    unittest.main()
