"""Offline controls for the ordinary 35B cross-projection trial."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-projection-band-20261231/verify.py'))


class ProjectionBand(unittest.TestCase):
    def test_only_paired_models_and_layers(self):
        data = dict(revision='b5e5f103d', dtype='BF16',
                    config='a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7',
                    index='d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c',
                    layout=V['expected_layout']())
        self.assertEqual(V['workload'](data), (1781268480, 1006632960))
        for name in ('index', 'config', 'revision', 'dtype'):
            with self.assertRaises(ValueError):
                V['workload']({**data, name: 'other'})
        for name in data['layout']:
            for field in ('layers', 'shape'):
                other = deepcopy(data)
                other['layout'][name][field][0] += 1
                with self.assertRaises(ValueError):
                    V['workload'](other)

    def test_ordered_ties(self):
        case = dict(index=0, estimate=16.0861816, expected=16, observed=16.125)
        V['counterexample'](case)
        for k in case:
            with self.assertRaises(ValueError):
                V['counterexample']({**case, k: case[k] + 1})

    def test_fixed_cases(self):
        cases = [dict(label=label, m=m, n=n, raw=raw, redo=redo, missed=missed, broad=broad)
                 for label, m, n, raw, redo, missed, broad in [
                     ('short', 5, 8192, 40, 2254, 0, 40496),
                     ('tail', 257, 4096, 959, 59382, 0, 1040902),
                     ('tile', 512, 8192, 3795, 237011, 0, 4147323),
                     ('half_ulp', 128, 4096, 114688, 245760, 0, 524288),
                     ('narrow', 65, 1024, 64, 3798, 0, 65841),
                     ('signed', 64, 1024, 65536, 65536, 0, 65536),
                     ('grouped', 64, 1024, 65536, 0, 65536, 65536),
                 ]]
        cases[-1].update(index=0, estimate=16.0861816, expected=16, observed=16.125)
        V['check_cases'](cases)
        for i, case in enumerate(cases):
            for field in ('raw', 'redo', 'missed', 'broad'):
                other = deepcopy(cases)
                other[i][field] ^= 1
                with self.assertRaises(ValueError):
                    V['check_cases'](other)
        with self.assertRaises(ValueError):
            V['check_cases'](cases[:-1])

    def test_only_ordinary_engine(self):
        server = dict(argv=['--no-mtp'], effective_q4t_environment={V['FLAG']: '1'})
        data = dict(server=server, binary=V['PROGRAM'], workspace=V['WORKSPACE'],
                    server_log_sha256='6234ea7cda34cf89df063281fddd2812501776fe2c4497ab587fdb7e56836ae3',
                    results_sha256='fa291719a1a0a330120de5a8c64e306e6a315e2dce89ada1d5edb3f2d99e07f1')
        log = dict(source=V['SOURCE'], workspace=V['WORKSPACE'], study=[V['MARKER']],
                   server_log_sha256=data['server_log_sha256'],
                   projections=V['BASE']['ARENA']['PROJECTIONS'], lines=[
                       '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                       '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
                   ])
        V['mode'](data, log)
        for field in ('workspace', 'binary', 'results_sha256'):
            with self.assertRaises(ValueError):
                V['mode']({**data, field: 'wrong'}, log)
        for i in range(2):
            other = deepcopy(log)
            other['lines'][i] = other['lines'][i].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                V['mode'](data, other)
        for change in (dict(argv=[]), dict(effective_q4t_environment={})):
            with self.assertRaises(ValueError):
                V['mode'](dict(data, server={**server, **change}), log)

    def test_first_token_alone_insufficient(self):
        before = [dict(length=tier, latency=10., ttft=1., decode_tps=30., output_sha256='same')
                  for tier in (1024, 4096) for _ in range(3)]
        after = [dict(r, ttft=.9, decode_tps=29., latency=9. if i < 4 else 11.)
                 for i, r in enumerate(before)]
        with redirect_stdout(StringIO()):
            V['decision'](before, after)
            for change in (dict(latency=9.), dict(decode_tps=31.), dict(output_sha256='wrong'),
                           dict(ttft=.96)):
                with self.assertRaises(ValueError):
                    V['decision'](before, [dict(r, **change) for r in after])

    def test_numeric_command_is_separate(self):
        for tag in (V['PILOT'], V['NUMERIC']):
            cmd = V['expected'](tag, '8123')
            self.assertIn('Q4T_STUDY_PROJECTION_BAND=1', cmd)
            self.assertIn('/projband/.q4t-work/' + tag + '/', cmd[1])
            self.assertEqual('tools/evalscope/run_acceptance.py' in cmd, tag == V['PILOT'])
            self.assertEqual(cmd[-3].endswith('/projband-numeric.py'), tag == V['NUMERIC'])


if __name__ == '__main__':
    unittest.main()
