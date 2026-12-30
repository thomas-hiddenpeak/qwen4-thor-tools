"""Offline regression tests for ordered single-token GDN reads."""

from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-gdn-sector-20261231/verify.py'))


def row(value, step):
    return dict(length=1024, index=2, chunks=[1024], entry='prompt',
                source_sha256='x', input_sha256='a',
                q4t=dict(input_sha256='a', output_sha256='b', prompt_tokens=1024,
                         completion_tokens=256, finish='length'),
                prefill_ms={'sub-timing': [dict(T=1024, lin_inproj=value, lin_outproj=10)]},
                component_ms=dict(gdn_input=value, gdn_output=10),
                decode_mean_ms={'sub-timing': dict(T=1, lin_inproj=step, lin_outproj=2)})


class GdnSector(unittest.TestCase):
    def test_tradeoff_kept_separate(self):
        self.assertEqual(V['matched'](row(10, 4), row(13, 3)), (3, -1))
        for after in (row(7, 3), row(11, 5)):
            with self.assertRaises(ValueError):
                V['matched'](row(10, 4), after)

    def test_match_requires_same_request_and_full_answer(self):
        a = row(10, 4)
        b = row(13, 3)
        for change in [dict(index=1), dict(length=512), dict(chunks=[512, 512]),
                       dict(source_sha256='f'), dict(input_sha256='c')]:
            with self.assertRaises(ValueError):
                V['matched'](a, dict(b, **change))
        for change in [dict(finish='stop'), dict(output_sha256='c'),
                       dict(prompt_tokens=768), dict(completion_tokens=255)]:
            with self.assertRaises(ValueError):
                V['matched'](a, dict(b, q4t=dict(b['q4t'], **change)))

    def test_projection_breakdown(self):
        a = row(10, 4)
        self.assertEqual(V['projection_cost'](a), (20, 6))
        for key, value in [('T', 512), ('lin_inproj', 12), ('lin_outproj', 12)]:
            changed = deepcopy(a)
            changed['prefill_ms']['sub-timing'][0][key] = value
            with self.assertRaises(ValueError):
                V['projection_cost'](changed)

    def test_stop_requires_each_miss(self):
        misses = [(n, why) for n in (1024, 4096)
                  for why in ('decode', 'first total', 'median total')]
        V['stop'](misses)
        for i in range(len(misses)):
            with self.assertRaises(ValueError):
                V['stop'](misses[:i] + misses[i+1:])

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
            for field in ['binary', 'workspace']:
                with patch.dict(data, {field: V['PROGRAM' if field == 'binary' else 'WORKSPACE']}):
                    with self.assertRaises(ValueError):
                        V['control']()

    def test_no_speculation(self):
        lines = ['requested mtp=0', 'effective mtp=0']
        info = dict(workspace=V['WORKSPACE'], source=V['SOURCE'], server_log_sha256='b',
                    lines=lines, projections=V['PARENT']['ARENA']['PROJECTIONS'])
        data = dict(workspace=V['WORKSPACE'], binary=V['PROGRAM'], server_log_sha256='b',
                    server=dict(argv=['--no-mtp'], effective_q4t_environment={},
                                removed_environment={}))
        with patch.dict(V['TIMING'], read=lambda tag: dict(lines=lines)):
            V['check_mode'](data, info)
            for key in ('source', 'workspace', 'server_log_sha256', 'lines', 'projections'):
                with self.assertRaises(ValueError):
                    V['check_mode'](data, dict(info, **{key: []}))
            for change in [dict(argv=[]), dict(effective_q4t_environment={'Q4T_DEBUG': '1'})]:
                with self.assertRaises(ValueError):
                    V['check_mode'](dict(data, server=dict(data['server'], **change)), info)

    def test_new_binary_is_bound_to_sector_loads(self):
        meta = dict(binary=V['PROGRAM'], scalar_ffma=64, ldg256=4, instructions=344,
                    digest='e25afe4afc4b95cee0eb06bf966bb45b99423772e97548a2d832ca920d3e671e')
        V['check_code'](meta)
        for key in meta:
            with self.assertRaises(ValueError):
                V['check_code'](dict(meta, **{key: 0}))

    def test_missing_profile_or_extra_measurement(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            for name in [V['PROFILE'], V['TAG']]:
                for suffix in ['.json', '-modes.json', '-window.json', '-queries.jsonl']:
                    (p / (name + suffix)).touch()
            for path in ['instructions.json', V['TAG'] + '-lease.json', V['TAG'] + '-result.json']:
                (p / path).touch()
            V['scope'](p)
            (p / 'natural.json').touch()
            with self.assertRaises(ValueError):
                V['scope'](p)
            (p / 'natural.json').unlink()
            (p / (V['PROFILE'] + '-modes.json')).unlink()
            with self.assertRaises(ValueError):
                V['scope'](p)


if __name__ == '__main__':
    unittest.main()
