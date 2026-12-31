"""Lossless GDN view lifetime, layout and ordinary HTTP checks."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-gdn-shadow-20261231/verify.py'))


class GdnShadow(unittest.TestCase):
    def test_control_substitution(self):
        from hashlib import sha256
        from unittest.mock import patch

        check = V['check_control']
        expected = {'pilot-burst.json', 'pilot-burst-modes.json', 'cold-burst.json',
                    'cold-burst-modes.json', 'numeric-burst.json', 'row-mix.cu.in',
                    'contracts.txt', 'small.json', 'long.json', 'performance.json'}
        pins = V['CONTROL_PINS']
        self.assertEqual(set(pins), expected)
        payload = {key: key.encode() for key in expected}
        with patch.dict(pins, {k: sha256(v).hexdigest() for k, v in payload.items()}):
            check(payload.__getitem__)
            for key in expected:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    check(lambda name: b'replaced' if name == key else payload[name])

    def test_all_codes(self):
        V['check_layout']()
        V['XOR']['check_order']()

    def test_bad_layout(self):
        for change in (dict(stride=255), dict(stride=257), dict(order=(7, 0)), dict(bits=3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                V['check_layout'](**change)

    def test_last_raw_group(self):
        size, slot, front = V['capacity'], V['SLOT'], V['FRONT']
        self.assertEqual(size(front + slot - 1, front), 0)
        self.assertEqual(size(front + slot, front), 1)
        self.assertEqual(size(front + slot * 30 - 1, front), 29)
        self.assertEqual(size(V['TOTAL'], front), 30)
        for begin, width in ((front + 1, slot), (front, slot - 128), (front, slot - 256)):
            with self.assertRaises(ValueError):
                size(V['TOTAL'], begin, width)

    def test_invalidation(self):
        step = (True, 0, True)
        self.assertEqual(V['simulate']([step] * 32), list(range(1, 31)) + [30, 30])
        for barrier in ((False, 0, True), (True, 0, False), (True, 1, True)):
            self.assertEqual(V['simulate']([step, step, barrier, step])[-1], 1)
        self.assertEqual(V['simulate']([step] * 5, 2), [1, 2, 2, 2, 2])

    def test_log(self):
        line = '[35b] gdn_decode_views layers=30 front=134435072 slot=50725120 workspace=1783234560'
        V['check_views']([line] * 6, 6)
        for markers in ([line] * 5, [line.replace('30 ', '29 ')] * 6, [line] * 7):
            with self.assertRaisesRegex(ValueError, 'stale'):
                V['check_views'](markers, 6)

    def test_cold_save(self):
        def rows(save):
            return [dict(length=45056, ttft=3., latency=9., decode_tps=32.,
                         cache=[dict(ms=save)]) for _ in range(3)]

        parent = [dict(r, decode_tps=30., latency=10.) for r in rows(1700.)]
        self.assertEqual(V['verdict'](45056, parent, rows(1911.2056))['misses'], [])
        self.assertEqual(V['verdict'](45056, parent, rows(1911.2057))['misses'], ['save'])

    def test_decisions(self):
        for n in (1024, 4096):
            before = [dict(length=n, ttft=1., latency=10., decode_tps=30.)] * 3
            after = [dict(r, latency=9., decode_tps=31.) for r in before]
            verdict = V['verdict']
            self.assertFalse(verdict(n, before, after)['misses'])
            slower = [dict(after[0], ttft=1.001)] + after[1:]
            self.assertEqual(verdict(n, before, slower)['misses'],
                             [] if n == 1024 else ['uncached first token'])
            for change, expected in (
                    (dict(ttft=1.001), ['uncached first token']),
                    (dict(latency=10.), ['first total', 'median total']),
                    (dict(decode_tps=30.59), ['decode'])):
                slow = [dict(row, **change) for row in after]
                self.assertEqual(verdict(n, before, slow)['misses'], expected)


if __name__ == '__main__':
    unittest.main()
