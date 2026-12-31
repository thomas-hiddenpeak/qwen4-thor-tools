"""Guard the cold/restore split, decode floor and static tile analysis."""

from copy import deepcopy
from math import nextafter
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-operand-order-20270101/verify.py'))


def group(cold, total):
    return [dict(length=n, ttft=cold, decode_tps=35, latency=total)
            for n in [1024] * 3 + [4096] * 3]


def tiles():
    tile = dict(instructions={'FFMA': 2048, 'LDS.128': 132, 'STS': 32,
                              'LDGSTS.E.BYPASS.128': 8},
                reuse=[512, 1024, 512, 0], stack=0, shared=50176, local=0,
                registers=128, schedule='a')
    candidate = dict(tile, reuse=[511, 1024, 512, 1], schedule='b')
    return {'ordered35': {'0': deepcopy(tile), '1': tile},
            'op35': {'0': dict(candidate, registers=126), '1': candidate}}


class OperandOrder(unittest.TestCase):
    def setUp(self):
        self.a, self.b = group(100, 200), group(95, 199)

    def test_cold_exact_threshold_and_restore_exclusion(self):
        self.b[0]['ttft'] = 120
        self.b[4]['ttft'] = self.b[5]['ttft'] = 120
        self.assertEqual(V['decide'](self.a, self.b), [])
        self.b[1]['ttft'] = self.b[3]['ttft'] = nextafter(95, 96)
        self.b[4]['ttft'] = self.b[5]['ttft'] = 1
        self.assertEqual(V['decide'](self.a, self.b),
                         [(1024, 'cold TTFT'), (4096, 'cold TTFT')])

    def test_decode_unrounded_and_strict_totals(self):
        self.b[1]['decode_tps'] = self.b[2]['decode_tps'] = nextafter(35, 34)
        for i in (0, 4, 5):
            self.b[i]['latency'] = 200
        self.assertEqual(V['decide'](self.a, self.b),
                         [(1024, 'decode'), (1024, 'first total'), (4096, 'median total')])

    def test_partial_or_nonfinite(self):
        for rows in (self.b[:-1], list(reversed(self.b)),
                     [dict(self.b[0], latency=float('nan')), *self.b[1:]]):
            with self.assertRaises(ValueError):
                V['decide'](self.a, rows)

    def test_no_speculation(self):
        ordinary = V['V']['HC']['ordinary']
        lines = V['V']['HC']['PRIOR']['OLD']['MODES']
        ordinary(lines, ['--no-mtp'])
        for args in ([], ['--mtp'], ['--no-mtp', '--mtp-k']):
            with self.assertRaises(ValueError):
                ordinary(lines, args)
        for i in (0, 1):
            changed = list(lines)
            changed[i] = changed[i].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                ordinary(changed, ['--no-mtp'])

    def test_resource_and_hint_drift(self):
        V['schedules'](tiles())
        for field, value in [('reuse', [0, 0, 0, 2047]), ('reuse', [0, 2048, 0, 0]),
                             ('schedule', 'a'), ('local', 8), ('registers', 129)]:
            data = tiles()
            data['op35']['1'][field] = value
            with self.assertRaises(ValueError):
                V['schedules'](data)

    def test_mask_and_incomplete_disassembly(self):
        issue = ''.join(f'/*0010*/ FFMA R97, R24{x}, R28{y}, R40 ;' + '\n'
                        for x, y in (('', ''), ('.reuse', ''), ('.reuse', '.reuse'),
                                     ('.reuse', '.reuse')))
        self.assertEqual(V['summarize'](issue * 512)['reuse'], [512, 512, 0, 1024])
        with self.assertRaises(ValueError):
            V['summarize'](issue * 511)
        with self.assertRaises(ValueError):
            V['summarize']((issue * 512).replace('R40', 'R40.reuse', 1))
