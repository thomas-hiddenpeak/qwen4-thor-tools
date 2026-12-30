"""Regression tests for the strictly ordered single-token HC pilot."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-hc-row-20261231/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


def identity():
    data = dict(workspace=V['WORKSPACE'], binary=V['PROGRAM'], server_log_sha256='d'*64,
                server=dict(argv=['q4t', 'serve', '--no-mtp'], effective_q4t_environment={}))
    fields = dict(source=V['SOURCE'], workspace=data['workspace'], server_log_sha256='d'*64,
                  lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                         '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'],
                  projections=V['PARENT']['ARENA']['PROJECTIONS'])
    return data, fields


class OrdinaryHC(unittest.TestCase):
    def test_no_speculation_or_environment_switch(self):
        data, fields = identity()
        V['check_mode'](data, fields)
        for index in range(2):
            bad = deepcopy(fields)
            bad['lines'][index] = bad['lines'][index].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                V['check_mode'](data, bad)
        for change in [dict(effective_q4t_environment={'Q4T_ABLATE_HC_T1': '1'}),
                       dict(argv=['q4t', 'serve'])]:
            with self.assertRaises(ValueError):
                V['check_mode'](dict(data, server=dict(data['server'], **change)), fields)

    def test_mixed_binary_or_projection(self):
        data, fields = identity()
        with self.assertRaises(ValueError):
            V['check_mode'](dict(data, binary=V['PARENT']['PROGRAM']), fields)
        with self.assertRaises(ValueError):
            V['check_mode'](data, dict(fields, projections=[]))

    def test_decode_gate_is_per_tier(self):
        before = series(1., 10.)[:6]
        after = series(.8, 9.)[:6]
        for old, new in zip(before, after, strict=True):
            if old['length'] == 4096:
                new.update(latency=new['ttft'] + 9.93, decode_tps=255 / 9.93)
                new['timing']['end_monotonic_seconds'] = (
                    new['timing']['start_monotonic_seconds'] + new['latency'])
        result = V['CHECK']['decode_decision'](before, after, [1024, 4096])
        self.assertEqual(result['misses'], [(4096, 'decode')])

    def test_faster_median_does_not_hide_slower_first_total(self):
        before = series(1., 10.)[:6]
        after = series(1., 9.)[:6]
        r = after[0]
        r.update(ttft=2.1, latency=11.1)
        r['timing']['end_monotonic_seconds'] = r['timing']['start_monotonic_seconds'] + r['latency']
        result = V['CHECK']['decode_decision'](before, after, [1024, 4096])
        self.assertIn((1024, 'first total'), result['misses'])


if __name__ == '__main__':
    unittest.main()
