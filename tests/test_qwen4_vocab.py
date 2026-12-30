"""Offline regression checks for ordinary full-vocabulary 35B storage."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-vocab-20261231/verify.py'))


class Vocab(unittest.TestCase):
    def test_storage_accounting(self):
        dense = V['DENSE'] // 2
        layout = dict(key='lm_head.weight', shape=[248320, 2048],
                      index='d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c',
                      sha256='a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3',
                      histogram={'116': 451529 * 1024, '0': dense - 451529 * 1024},
                      chunks={})
        for i in range(5, 12):
            fits = {str(n): 451529 * 1024 // 2**i for n in range(104, 116)}
            layout['chunks'][str(2**i)] = dict(total=dense // 2**i, fits=fits)
        self.assertEqual(V['storage'](layout), 786929152)
        for change in (dict(key='draft'), dict(shape=[1, 2]), dict(sha256='x'), dict(index='x'),
                       dict(histogram={'116': dense}), dict(chunks={})):
            with self.assertRaises(ValueError):
                V['storage'](dict(layout, **change))
        for field in (-1, 451528, 451530, 451529.0):
            with patch.dict(layout['chunks']['1024']['fits'], {'108': field}):
                with self.assertRaises(ValueError):
                    V['storage'](layout)

    def test_two_instruction_records(self):
        common = dict(stack=0, local=0, reg=39, ffma=64, shared=5120, shuffle=5)
        both = {v: dict(binary=V['IDENTITY'][v][2], kernels={
            name: common.copy() for name in ['Store', 'Restore', 'ProjectStored', 'Classify', 'Layout']
        }) for v in ['vocabpack', 'vocabdual']}
        V['code'](both)
        for v in both:
            with patch.dict(both[v], binary='x'), self.assertRaises(ValueError):
                V['code'](both)
            altered = deepcopy(both)
            del altered[v]['kernels']['Classify']
            with self.assertRaises(ValueError):
                V['code'](altered)
        for key in common:
            changed = deepcopy(both)
            for v in both:
                changed[v]['kernels']['ProjectStored'][key] += 1
            with self.assertRaises(ValueError):
                V['code'](changed)
        both['vocabdual']['kernels']['Restore']['digest'] = 'altered'
        with self.assertRaises(ValueError):
            V['code'](both)

    def test_all_candidates_must_disable_speculation(self):
        lines = ['requested mtp=0', 'effective mtp=0']
        with patch.dict(V['TIMING'], read=lambda tag: dict(lines=lines)):
            for name, (source, workspace, program) in V['IDENTITY'].items():
                info = dict(workspace=workspace, source=source, server_log_sha256='x',
                            lines=lines, projections=V['PARENT']['ARENA']['PROJECTIONS'])
                if name != 'vocab':
                    msg = '[35b] stored_vocab rows=248320 bytes=786929152 dense=1017118720'
                    info['storage'] = [msg + (' split=0' if name == 'vocabdual' else '')]
                data = dict(workspace=workspace, binary=program, server_log_sha256='x',
                            server=dict(argv=['--no-mtp'], effective_q4t_environment={},
                                        removed_environment={}))
                V['check_mode'](data, info, name)
                with self.assertRaises(ValueError):
                    V['check_mode'](data, dict(info, storage=['split=1']), name)
                for key in ('source', 'workspace', 'server_log_sha256', 'lines', 'projections'):
                    with self.assertRaises(ValueError):
                        V['check_mode'](data, dict(info, **{key: []}), name)
                with self.assertRaises(ValueError):
                    V['check_mode'](data, info, 'vocabpack' if name == 'vocab' else 'vocab')
                for change in [dict(argv=[]), dict(effective_q4t_environment={'Q4T_MTP': '1'})]:
                    with self.assertRaises(ValueError):
                        V['check_mode'](dict(data, server=dict(data['server'], **change)), info, name)

    def test_failed_cold_gate_cannot_be_waived(self):
        for tag, expected in V['EXPECTED'].items():
            V['outcome'](tag, expected)
            with self.assertRaises(ValueError):
                V['outcome'](tag, [] if expected else [(1024, 'decode')])
        with self.assertRaises(ValueError):
            V['outcome']('cold-vocabdual', [(45056, 'decode')])

    def test_shared_save_and_two_restores(self):
        hit = dict(event='restore', ms=1000, source='shared', prefix=45049, layout='target',
                   error='none')
        event = dict(hit, event='save', disk_bytes=1131884544, ms=2217.653)
        data = dict(rows=[dict(ttft=4.0, cache=[dict(hit, prefix=0, source='session', ms=1), event]),
                          dict(ttft=4.0, cache=[hit]), dict(ttft=4.0, cache=[hit.copy()])])
        self.assertEqual(V['save_ms'](data), 2217.653)
        for row, time in zip(data['rows'], (2.218, 1.0, 0.5), strict=True):
            with patch.dict(row, ttft=time), self.assertRaises(ValueError):
                V['save_ms'](data)
        for change in (dict(ms=0), dict(error='eio'), dict(prefix=0), dict(source='session'),
                       dict(layout='other'), dict(disk_bytes=1131884543)):
            with patch.dict(event, change), self.assertRaises(ValueError):
                V['save_ms'](data)
        for change in (dict(prefix=0), dict(event='save'), dict(ms=0), dict(error='timeout')):
            with patch.dict(hit, change), self.assertRaises(ValueError):
                V['save_ms'](data)


if __name__ == '__main__':
    unittest.main()
