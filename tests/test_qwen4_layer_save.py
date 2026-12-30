"""Negative cases for the ordinary layer-save decision."""

from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-layer-save-20261231/verify.py'))


class LayerSave(unittest.TestCase):
    def test_proof_before_copying_the_tail(self):
        row = dict(response_id='request-A', actual_input=4075, ttft=3.78,
                   cache=[dict(event='restore'), dict(event='save', ms=767.977, prefix=4074,
                                                      error='none', layout='target', source='shared')])
        stamp = ('[layer-save] request=request-A prefix=4074 layers=32 '
                 'ranges=73 bytes=128835584 committed=1 tail_wait_ms=458.455')
        check = V['layer_write']
        self.assertEqual(check(row, stamp), 767.977)
        for change in [dict(actual_input=4074), dict(ttft=.1)]:
            with self.assertRaises(ValueError):
                check(dict(row, **change), stamp)
        for target, value in [
            ('request-A', 'request-B'), ('4074', '4075'), ('layers=32', 'layers=31'),
            ('ranges=73', 'ranges=74'), ('128835584', '128835585'),
            ('committed=1', 'committed=0'), ('458.455', '-0.001'),
            ('458.455', 'nan'), ('458.455', '767.978'), ('458.455', '2.0000'),
        ]:
            with self.subTest(target=target, value=value), self.assertRaises(ValueError):
                check(row, stamp.replace(target, value))

    def test_one_record_per_new_snapshot_in_order(self):
        def record(name):
            return dict(response_id=name, actual_input=4075, ttft=3.78,
                        cache=[dict(event='save', ms=767.977, prefix=4074,
                                    error='none', layout='target', source='shared')])

        records = [record('a'), dict(cache=[dict(event='restore')]), record('b')]
        a, b = [f'[layer-save] request={n} prefix=4074 layers=32 ranges=73 '
                'bytes=128835584 committed=1 tail_wait_ms=458.455' for n in 'ab']
        check = V['layer_writes']
        self.assertEqual(check(records, [a, b]), [767.977, 767.977])
        for stamps in ([a, a], [b, a], [a], [a, b, b]):
            with self.assertRaises(ValueError):
                check(records, stamps)

    def test_additional_gates_keep_prior_failures_and_full_wait(self):
        for n, ttft, save, reason in [
            (4096, 4., 1900., 'previous candidate TTFT'),
            (4096, 3.99, 1900., None),
            (45056, 41., 1911.2056, None),
            (45056, 41., 1911.2057, 'save duration'),
        ]:
            failures = [[n, 'decode']]
            V['additional_gate'](failures, dict(length=n, ttft=ttft), save, 4.)
            self.assertEqual(failures, [[n, 'decode']] + ([[n, reason]] if reason else []))
        with self.assertRaises(ValueError):
            V['additional_gate']([], dict(length=1024), 100., 1.)

    def test_do_not_run_long_after_a_missed_short_gate(self):
        check = V['pilots']
        tags = {V['SHORT']: (), V['LONG']: ()}
        calls = []

        def short(tag, *args):
            calls.append(tag)
            return [[4096, 'previous candidate TTFT']], 123.

        with patch.object(V['CHECK'], 'control', return_value={}), \
             patch.object(V['CHECK'], 'scope'), \
             patch.dict(check.__globals__, RAW=tags, pilot=short):
            with self.assertRaisesRegex(ValueError, 'continued after stop'):
                check()
        self.assertEqual(calls, [V['SHORT']])


if __name__ == '__main__':
    unittest.main()
