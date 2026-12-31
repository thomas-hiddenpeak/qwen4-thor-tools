"""Offline negative cases for ordinary prefill checkpoint reports."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-waves-20261231/verify.py'))


class PrefixTransfers(unittest.TestCase):
    def test_early_state_excludes_last_qsa_and_positions(self):
        line = ('[prefix-waves] request=r prefix=4074 events=5 early_bytes=151360512 '
                'disk_bytes=161087488 wait_ms=1792.575 committed=1 saved=1')
        row = dict(actual_input=4075, response_id='r', ttft=3.660)
        save = dict(prefix=4074, disk_bytes=161091584, ms=2191.812, error='none')

        def check(lines, request=row, result=save):
            V['checkpoint'](dict(waves=lines), request, result, False)

        check([line])
        for attr, bad in [('events=5', 'events=4'), ('151360512', '161007616'),
                          ('committed=1', 'committed=0'), ('161087488', '161056504'),
                          ('1792.575', '2200.000'), ('saved=1', 'saved=0')]:
            with self.assertRaises(ValueError):
                check([line.replace(attr, bad)])
        for lines in [[], [line, line]]:
            with self.assertRaises(ValueError):
                check(lines)
        with self.assertRaises(ValueError):
            check([line], dict(row, response_id='another'))
        with self.assertRaises(ValueError):
            check([line], result=dict(save, disk_bytes=161087487))

    def test_cold_continuation_requires_an_event_only_on_revised_path(self):
        line = ('[prefix-waves] request=r prefix=45049 events=5 first_layer=24 '
                'producer_ms=595.847 early_bytes=1024620288 disk_bytes=1131880448 '
                'wait_ms=118.268 committed=1 saved=1')
        row = dict(actual_input=45050, response_id='r', ttft=40.750)
        save = dict(prefix=45049, disk_bytes=1131884544, ms=2109.972, error='none')

        def check(lines, later):
            V['checkpoint'](dict(waves=lines), row, save, later)

        check([], False)
        check([line], True)
        with self.assertRaises(ValueError):
            check([line], False)
        for lines in [[], [line.replace('layer=24', 'layer=12')],
                      [line.replace('595.847', '40000.000')],
                      [line.replace('1024620288', '1024620289')]]:
            with self.assertRaises(ValueError):
                check(lines, True)

    def test_early_stop_decisions_do_not_transfer_between_builds(self):
        short = {'1024': [], '4096': []}
        cold = {'45056': ['uncached first token']}
        changed = {'45056': ['save']}
        V['decision'](short, cold, changed)
        for args in [(short, changed, cold), (short, cold, {'45056': []}),
                     ({'1024': [], '4096': ['individual total']}, cold, changed)]:
            with self.assertRaises(ValueError):
                V['decision'](*args)

    def test_gate_uses_full_save_even_when_first_and_total_improve(self):
        def rows(first, total, speed, ms):
            return [dict(length=45056, ttft=first, latency=total,
                         decode_tps=speed, cache=[dict(ms=ms)]) for _ in range(3)]

        base = rows(41.245, 49.42, 31.49, 622.170)
        for ms, misses in [(1911.2056, []), (1911.206, ['save']), (2109.972, ['save'])]:
            result = V['PREV']['verdict'](45056, base, rows(40.750, 48.31, 33.71, ms))
            self.assertEqual(result['misses'], misses)


if __name__ == '__main__':
    unittest.main()
