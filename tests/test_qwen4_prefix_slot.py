"""Negative and positive checks for the non-speculative prefix transport."""
from pathlib import Path
import runpy
import unittest


V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-slot-20261231/verify.py'))


class PrefixSlot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = V['load_control']()

    def test_inputs_and_slot_counts(self):
        for prefix, writes, count in [(4074, 94, 150683648), (45049, 194, 1016578048),
                                      (204788, 584, 4392124416)]:
            self.assertEqual(V['blocks'](prefix), writes)
            self.assertEqual(self.api.coverage(prefix)[1], count)
        for n in (4096, 8192, 32768, 65536, 163840):
            self.assertEqual(V['blocks'](n + 1) - V['blocks'](n), 20)

    def test_write_counts_detect_transport_fallback(self):
        rows = [dict(response_id='cold', cache=[dict(event='save', prefix=45049)])]
        record = '[prefix-slot] request=cold prefix=45049 generation=3 writes=194 bytes=1016578048'
        check = V['check_slot']
        self.assertEqual(check(self.api, rows, [record]), (194, 1016578048))
        for records in ([], [record] * 2):
            with self.assertRaises(ValueError):
                check(self.api, rows, records)
        for field in ('request', 'prefix', 'writes', 'bytes', 'generation'):
            for word in record.split():
                if word.startswith(field + '='):
                    with self.assertRaises(ValueError):
                        check(self.api, rows, [record.replace(word, field + '=0')])

    def test_cumulative_writes_exclude_cache_hits(self):
        rows = [dict(response_id='a', cache=[dict(event='save', prefix=4074)]),
                dict(response_id='b', cache=[dict(event='restore', prefix=4074)]),
                dict(response_id='c', cache=[dict(event='save', prefix=45049)])]
        a = '[prefix-slot] request=a prefix=4074 generation=2 writes=94 bytes=150683648'
        b = '[prefix-slot] request=c prefix=45049 generation=2 writes=288 bytes=1167261696'
        check = V['check_slot']
        self.assertEqual(check(self.api, rows, [a, b]), (288, 1167261696))
        for x in [b.replace('generation=2', 'generation=3'), b.replace('288', '194'),
                  b.replace('1167261696', '1016578048'), b.replace('=c ', '=b ')]:
            with self.assertRaises(ValueError):
                check(self.api, rows, [a, x])

    def test_ordinary_save_protection(self):
        old = [dict(length=45056, ttft=41., latency=49., decode_tps=31.)] * 3
        data = [dict(length=45056, ttft=40., latency=47., decode_tps=36.,
                     cache=[dict(ms=1911.206)])] * 3
        self.assertEqual(self.api.PREV['verdict'](45056, old, data)['misses'], ['save'])
        data[0]['cache'][0]['ms'] = 1911.205
        self.assertEqual(self.api.PREV['verdict'](45056, old, data)['misses'], [])

    def test_arbitrary_pass_names_cannot_replace_isolation_cases(self):
        lines = [f'[PASS] test{i}' for i in range(35)]
        lines.append('35 tests, 35 passed, 0 failed, 0 skipped')
        with self.assertRaisesRegex(ValueError, 'transport isolation'):
            V['host'](self.api, lines)


if __name__ == '__main__':
    unittest.main()
