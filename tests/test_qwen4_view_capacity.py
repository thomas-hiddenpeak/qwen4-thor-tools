"""Negative controls for the ordinary GDN capacity comparison."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-view-capacity-20261231/verify.py'))


def matrix(tiers, tps, latency):
    return [dict(length=t, ttft=1. if i and t != 1024 else 5.,
                 latency=latency, decode_tps=tps,
                 prompt_sha256='a' * 64, output_sha256='b' * 64,
                 cache=[dict(event='save', prefix=45049, ms=1911.2056)])
            for t in tiers for i in range(3)]


class Capacity(unittest.TestCase):
    def test_no_rounding_across_pilot_threshold(self):
        tiers = [1024, 4096]
        before = matrix(tiers, 100., 10.)
        after = matrix(tiers, 102., 9.)
        self.assertFalse(V['decide'](before, after, tiers)[1])
        after[0]['decode_tps'] = after[1]['decode_tps'] = 101.99999999
        after[0]['ttft'] = after[3]['ttft'] = 5.1
        self.assertEqual(V['decide'](before, after, tiers)[1],
                         [(1024, 'decode'), (4096, 'uncached first token')])

    def test_no_substitution_of_cache_hits_or_other_tiers(self):
        tiers = V['TIERS']
        before = matrix(tiers, 100., 10.)
        after = matrix(tiers, 103., 9.)
        self.assertFalse(V['decide'](before, after, tiers)[1])
        after[2]['latency'] = after[5]['latency'] = after[-1]['latency'] = 10.
        after[6]['latency'] = after[7]['latency'] = 11.
        after[9]['cache'][0]['ms'] += .0001
        self.assertEqual(V['decide'](before, after, tiers)[1], [
            (1024, 'subsequent total'), (4096, 'subsequent total'), (8192, 'first total'),
            (8192, 'median total'), (45056, '44K prefix save'), (204800, 'subsequent total')])
        after[4]['output_sha256'] = 'c' * 64
        with self.assertRaises(ValueError):
            V['decide'](before, after, tiers)

    def test_both_fallback_boundaries_and_full_layout_required(self):
        pairs = [(0, 0), (4095, 2047), (4096, 2048), (4097, 2048),
                 (4096, 2049), (4097, 2049), (65536, 32768)]
        cases = [dict(qkv_raw=q, z_raw=z, compared=12352, mismatch=0, bytes=38928640)
                 for q, z in (pairs * 5)[:30]]
        cases.append(dict(cases[6], bytes=50725120))
        V['check_cases']('viewall', cases)
        for index, field in [(3, 'qkv_raw'), (4, 'z_raw'), (15, 'compared'),
                             (21, 'mismatch'), (30, 'bytes')]:
            broken = [dict(c) for c in cases]
            broken[index][field] += 1
            with self.assertRaises(ValueError):
                V['check_cases']('viewall', broken)

    def test_slot_size_does_not_identify_depth(self):
        self.assertIn('layers=16 front=134435072 slot=50725120', V['marker']('viewbase'))
        self.assertIn('layers=26 front=134435072 slot=38928640', V['marker']('viewcap'))
        self.assertIn('layers=30 front=134435072 slot=38928640', V['marker']('viewall'))

    def test_ordered_pair_and_explicit_capacity(self):
        cmd = V['expected_command']('pilot-viewall', '4000')
        self.assertEqual(cmd[cmd.index('--max-prefill') + 1], '4096')
        self.assertTrue(cmd[cmd.index('--reference') + 1].endswith(
            'viewbase/.q4t-work/pilot-viewbase/http/results.json'))
        pair = V['expected_command'](V['MATRIX'], '4000')
        self.assertEqual(pair[-4:], [V['CAPS']['viewall'][2], V['CAPS']['viewbase'][2],
                                     '--port', '4000'])
        with self.assertRaises(ValueError):
            V['expected_command']('probe-viewbase', '4000')

    def test_4096_prefix_boundary_and_tail(self):
        line = ('[prefix-kv] request=q prefix=204799 ready=200704 blocks=490 '
                'early_bytes=4110417920 tail_bytes=806240256 early_ms=1.500 '
                'tail_ms=1.000 saved=1')
        event = dict(event='save', prefix=204799, layout='target', source='shared',
                     disk_bytes=4916658176, error='none', ms=2.5)
        row = dict(length=204800, actual_input=204800, response_id='q', cache=[event])
        test = V['check_early_write']
        self.assertEqual(test([line], [row], 'long')[:2], (4110417920, 806240256))
        for change in (line.replace('200704', '196608'), line.replace('490 ', '480 '),
                       line.replace('256 early', '255 early'), line.replace('1.500', '1.000'),
                       line.replace('request=q', 'request=r'), line.replace('saved=1', 'saved=0')):
            with self.assertRaises(ValueError):
                test([change], [row], 'long')

    def test_4096_budget_cannot_be_inferred(self):
        limits = dict(max_prefill=4096, max_len=208896, max_seq=1)
        cap = dict(requested=limits, reported_requested=limits, effective=limits,
                   source='server effective capacity report', matches_requested=True,
                   budget_enabled='1', budget_feasible='true')
        for change in (dict(effective=dict(limits, max_prefill=8192)),
                       dict(reported_requested=None), dict(budget_feasible='false'),
                       dict(matches_requested=False), dict(source='assumed')):
            with self.assertRaisesRegex(ValueError, 'capacity'):
                V['check_capacity'](dict(capacity=dict(cap, **change)))
