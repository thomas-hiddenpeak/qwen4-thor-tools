"""Adversarial checks for the ordinary GDN long-prefill pilot."""

from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-gdn-tiles-20261231/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


def cold(first, seconds):
    return [r for r in series(first, seconds) if r['length'] == 45056]


def compare(a, b):
    return V['RULES']['decode_decision'](a, b, [45056])['misses']


def identity(name):
    source, workspace, program = V['PROGRAM'][name]
    data = dict(workspace=workspace, binary=program, server_log_sha256='d'*64,
                results_sha256='c'*64, server=dict(argv=['q4t', 'serve', '--no-mtp'],
                effective_q4t_environment={}, removed_environment={}))
    fields = dict(source=source, workspace=workspace, server_log_sha256='d'*64, server_pid=27,
                  lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                         '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'],
                  projections=V['BASE']['ARENA']['PROJECTIONS'])
    return data, fields


class GdnTiles(unittest.TestCase):
    def test_cold_latency_can_veto_an_improved_median(self):
        before = cold(40, 10)
        self.assertEqual(compare(before, cold(39, 9)), [])
        self.assertEqual(compare(before, cold(42, 9)), [(45056, 'first total')])
        self.assertEqual(compare(before, cold(41, 9)), [(45056, 'first total')])
        self.assertEqual(compare(before, cold(39, 9.9)), [(45056, 'decode')])

    def test_hit_at_start_or_mixed_prompt(self):
        for field, value in [('output_sha256', 'e'*64), ('prompt_sha256', '1'*64),
                             ('cache', cold(39, 9)[1]['cache'])]:
            after = cold(39, 9)
            after[0][field] = value
            with self.assertRaises(ValueError):
                compare(cold(40, 10), after)

    def test_control_and_candidate_are_not_interchangeable(self):
        for name in V['PROGRAM']:
            data, log = identity(name)
            V['check_identity'](name, data, log)
            for other in set(V['PROGRAM']) - {name}:
                with self.assertRaises(ValueError):
                    V['check_identity'](name, identity(other)[0], log)
            for change in [dict(argv=['q4t', 'serve']), dict(removed_environment={'Q4T_TEST': '1'}),
                           dict(effective_q4t_environment={'Q4T_LAYER_TIMING': '1'})]:
                with self.assertRaises(ValueError):
                    V['check_identity'](name, dict(data, server=dict(data['server'], **change)), log)
            for index in [0, 1]:
                altered = deepcopy(log)
                altered['lines'][index] = altered['lines'][index].replace('mtp=0', 'mtp=1')
                with self.assertRaises(ValueError):
                    V['check_identity'](name, data, altered)

    def test_cold_requires_the_isolated_control(self):
        control = V['pilot_command'](V['CONTROL'])
        cold_cmd = V['pilot_command']('cold-gdntile')
        short = V['pilot_command']('pilot-gdntile')
        self.assertTrue(control[-2].endswith('/validation/performance/results.json'))
        self.assertTrue(cold_cmd[-2].endswith('/gdnhost/.q4t-work/cold-gdnhost/http/results.json'))
        self.assertTrue(short[-2].endswith('/balance/.q4t-work/pilot-balance/http/results.json'))
        self.assertIn('45056', cold_cmd)
        self.assertIn('1024,4096', short)
        self.assertIn('gdntile/.q4t-work/cold-gdntile/', cold_cmd[1])
        self.assertNotEqual(control[control.index('--binary') + 1],
                            cold_cmd[cold_cmd.index('--binary') + 1])

    def test_matched_client_protocol(self):
        template = dict(plan=dict(client_protocol='one_evalscope_process_per_request'),
                        exit=dict(completed=2), build_cache='a', evalscope=1, runner=2, capacity=3)
        data = dict(template, exit=dict(completed=1),
                    plan=dict(template['plan'], lengths=[45056],
                              requests=[dict(input_tokens=45056, max_tokens=256,
                                             total_tokens=45312, repeats=3)]))
        V['check_plan'](data, template, True)
        for change in (dict(client_protocol='tier'), dict(lengths=[1024]), dict(requests=[])):
            with self.assertRaises(ValueError):
                V['check_plan'](dict(data, plan=dict(data['plan'], **change)), template, True)

    def test_nonoverlapping_stage_order_and_unique_ids(self):
        def window(start):
            return [dict(monotonic=start), dict(monotonic=start + 2)]

        def group(n):
            return dict(results_sha256=str(n), server_log_sha256=str(n),
                        rows=[dict(response_id=str(n))])

        records = {'a-window': window(1), 'b-window': window(4), 'a': group(1), 'b': group(2)}
        with patch.dict(V['distinct'].__globals__, read=records.__getitem__):
            V['distinct'](['a', 'b'])
            for name, value in [('b-window', window(3)), ('b', group(1)),
                                ('b', dict(group(2), rows=group(1)['rows']))]:
                with patch.dict(records, {name: value}), self.assertRaises(ValueError):
                    V['distinct'](['a', 'b'])

    def test_instruction_count_and_digest_must_match_the_program(self):
        for name, (count, digest) in V['INSTRUCTIONS'].items():
            info = dict(binary=V['PROGRAM'][name][2], scalar_ffma=512, instructions=count,
                        instruction_sha256=digest)
            V['check_instructions'](name, info)
            for other in set(V['INSTRUCTIONS']) - {name}:
                altered = V['INSTRUCTIONS'][other][1]
                with self.assertRaises(ValueError):
                    V['check_instructions'](name, dict(info, instruction_sha256=altered))
            with self.assertRaises(ValueError):
                V['check_instructions'](name, dict(info, instructions=count + 1))

    def test_missing_or_extra_study(self):
        with TemporaryDirectory() as name:
            path = Path(name)
            for suffix in ('.json', '-lease.json', '-window.json', '-queries.jsonl', '-modes.json'):
                (path / (V['CONTROL'] + suffix)).touch()
            V['check_scope'](path, [V['CONTROL']])
            with self.assertRaises(ValueError):
                V['check_scope'](path, [V['CONTROL'], 'cold-gdntile'])
            (path / 'natural.json').touch()
            with self.assertRaises(ValueError):
                V['check_scope'](path, [V['CONTROL']])


if __name__ == '__main__':
    unittest.main()
