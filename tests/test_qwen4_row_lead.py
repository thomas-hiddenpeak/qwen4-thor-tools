"""Offline tests for the no-MTP single-row and combined candidates."""

from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-row-lead-20261231/verify.py'))


class RowLead(unittest.TestCase):
    def test_each_generated_kernel(self):
        regs = dict(Gdn=144, Moe=140, Qsa=142, Wide=144)
        meta = dict(binary=V['IDENTITY']['rowlead'][2], kernels={
            key: dict(reg=r, local=0, stack=0, shared=10240, ffma=64,
                      refill=list(range(20, 28)), commit=29, first_fma=30)
            for key, r in regs.items()
        })
        V['check_code'](meta, 'rowlead')
        with self.assertRaises(ValueError):
            V['check_code'](meta, 'rowmix')
        for name in regs:
            copy = deepcopy(meta)
            del copy['kernels'][name]
            with self.assertRaises(ValueError):
                V['check_code'](copy, 'rowlead')
            for change in [dict(local=4), dict(stack=16), dict(shared=5120), dict(reg=41),
                           dict(commit=30), dict(refill=[20] * 8), dict(ffma=63),
                           dict(refill=list(range(22, 30)))]:
                with patch.dict(meta['kernels'][name], change), self.assertRaises(ValueError):
                    V['check_code'](meta, 'rowlead')

    def test_both_candidates_must_disable_speculation(self):
        lines = ['requested mtp=0', 'effective mtp=0']
        with patch.dict(V['TIMING'], read=lambda tag: dict(lines=lines)):
            for name, (source, workspace, program) in V['IDENTITY'].items():
                info = dict(workspace=workspace, source=source, server_log_sha256='x',
                            lines=lines, projections=V['PARENT']['ARENA']['PROJECTIONS'])
                data = dict(workspace=workspace, binary=program, server_log_sha256='x',
                            server=dict(argv=['--no-mtp'], effective_q4t_environment={},
                                        removed_environment={}))
                V['check_mode'](data, info, name)
                for key in ('source', 'workspace', 'server_log_sha256', 'lines', 'projections'):
                    with self.assertRaises(ValueError):
                        V['check_mode'](data, dict(info, **{key: []}), name)
                with self.assertRaises(ValueError):
                    V['check_mode'](data, info, 'rowmix' if name == 'rowlead' else 'rowlead')
                for change in [dict(argv=[]), dict(effective_q4t_environment={'Q4T_MTP': '1'})]:
                    with self.assertRaises(ValueError):
                        V['check_mode'](dict(data, server=dict(data['server'], **change)), info, name)

    def test_single_stops_even_if_combination_passes(self):
        misses = [(1024, 'decode'), (4096, 'decode')]
        V['outcome'](V['TAG'], misses)
        V['outcome'](V['MIX'], [])
        for tag, wrong in [(V['TAG'], []), (V['TAG'], misses[:1]), (V['MIX'], misses)]:
            with self.assertRaises(ValueError):
                V['outcome'](tag, wrong)

    def test_stage_order(self):
        windows = {'a-window': [{'monotonic': 1}, {'monotonic': 4}],
                   'b-window': [{'monotonic': 5}, {'monotonic': 7}]}
        with patch.dict(V['check_order'].__globals__, read=windows.__getitem__):
            V['check_order'](['a', 'b'])
            with self.assertRaises(ValueError):
                V['check_order'](['b', 'a'])
            windows['b-window'][0]['monotonic'] = 4
            with self.assertRaises(ValueError):
                V['check_order'](['a', 'b'])

    def test_control_cannot_be_replaced_by_candidate(self):
        parent = V['PARENT']
        data = dict(binary=parent['PROGRAM'], workspace=parent['WORKSPACE'],
                    server_log_sha256='b' * 64)
        info = dict(source=parent['SOURCE'], workspace=parent['WORKSPACE'],
                    server_log_sha256='b' * 64, projections=parent['ARENA']['PROJECTIONS'],
                    lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                           '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'])
        records = {parent['PILOT']: data, 'capabilities': {parent['PILOT']: info}}
        with patch.object(V['RUN'], 'read', side_effect=records.__getitem__):
            self.assertIs(V['control'](), data)
            for _, workspace, binary in V['IDENTITY'].values():
                for change in [dict(binary=binary), dict(workspace=workspace)]:
                    with patch.dict(data, change), self.assertRaises(ValueError):
                        V['control']()

    def test_cold_gate_and_no_extra_stage(self):
        V['outcome']('cold-rowmix', [(45056, 'decode')])
        with self.assertRaises(ValueError):
            V['outcome']('cold-rowmix', [])
        with TemporaryDirectory() as folder:
            p = Path(folder)
            for variant in V['SCHEDULES']:
                (p / (variant + '-instructions.json')).touch()
            for name in [V['TAG'], V['MIX'], 'cold-rowmix']:
                for suffix in ['.json', '-modes.json', '-window.json', '-queries.jsonl',
                               '-lease.json', '-result.json']:
                    (p / (name + suffix)).touch()
            V['scope'](p)
            (p / 'natural.json').touch()
            with self.assertRaises(ValueError):
                V['scope'](p)
            (p / 'natural.json').unlink()
            (p / 'cold-rowmix-queries.jsonl').unlink()
            with self.assertRaises(ValueError):
                V['scope'](p)


if __name__ == '__main__':
    unittest.main()
