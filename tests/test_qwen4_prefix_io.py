"""Check worker sampling, cumulative allocation and overlap accounting."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-io-20261231/verify.py'))


class PrefixIo(unittest.TestCase):
    def test_fractional_endpoints_and_order(self):
        line = ' '.join(f'{i}W' for i in range(-5, 270, 10))
        times, count = V['estimate'](line, 261)
        self.assertEqual(times, {'pwrite': 261})
        self.assertEqual(count, 27)
        for corrupted in (line.replace('15W ', '15! '), line.replace('15W ', '5W '),
                          line.replace('-5W', '1W'), line + ' 275R', line[:-5]):
            with self.assertRaises(ValueError):
                V['estimate'](corrupted, 261)

    def test_overlap_and_actual_charge(self):
        logical = V['CHECK'].RULES['aligned_bytes'](45049)
        previous = 418934784
        allocated = logical + 4096
        data = dict(success=1, valid=1, incremental=0, data_bytes=logical - 256,
                    disk_bytes=logical, file_span=logical, allocated_bytes=allocated,
                    reused_bytes=0, reused_blocks=0, copy_api_calls=204,
                    padding_calls=204, in_write_sha256_calls=204, pwrite_calls=204,
                    sha256_calls=0, sha256_ms=0, slow_writes=0, pwrite_ms=1000,
                    copy_api_ms=20, wall_ms=1021, in_write_sha256_ms=900,
                    max_write_ms=32)
        event = dict(prefix=45049, ms=1022, disk_bytes=previous + allocated)
        self.assertEqual(V['save'](data, event, previous), event['disk_bytes'])
        for key, bad in [('allocated_bytes', logical), ('in_write_sha256_ms', 1001),
                         ('in_write_sha256_calls', 203), ('copy_api_ms', 25),
                         ('file_span', logical + 4096), ('valid', 0),
                         ('wall_ms', float('nan')), ('max_write_ms', 1002)]:
            with self.assertRaises(ValueError):
                V['save'](dict(data, **{key: bad}), event, previous)
        with self.assertRaises(ValueError):
            V['save'](data, dict(event, disk_bytes=allocated), previous)

    def test_whole_blocks_and_full_time(self):
        rows = [dict(length=45056, response_id='abc',
                     cache=[dict(event='save', prefix=45049, ms=923.123)])]
        line = ('[prefix-kv] request=abc prefix=45049 ready=40960 blocks=100 '
                'early_ms=708.112 tail_ms=215.012 saved=1')
        V['prepared'](rows, [line])
        for lines in [[], [line, line], [line.replace('40960', '45056')],
                      [line.replace('100 ', '99 ')], [line.replace('abc', 'xyz')],
                      [line.replace('708.112', '0.000')], [line.replace('saved=1', 'saved=0')]]:
            with self.assertRaises(ValueError):
                V['prepared'](rows, lines)

    def test_cold_guard(self):
        guard = V['first_tokens']
        for size in (45056, 204800):
            for time, fail in ((-0.1, False), (0, True), (0.1, True)):
                result = dict(changes={str(size): dict(first_ms=[time, -2.0, -3.0])})
                self.assertEqual(bool(guard(result)), fail)

    def test_entire_cache_window(self):
        check = V['cache_times']
        def rows(first):
            return [dict(ttft=4.01647, cache=[dict(ms=first), dict(ms=160.749)])]
        check(rows(.002))
        for bad in (5000, 3900, -1, float('nan'), True):
            with self.assertRaises(ValueError):
                check(rows(bad))


if __name__ == '__main__':
    unittest.main()
