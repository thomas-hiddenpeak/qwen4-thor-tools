"""Mutation checks independent of the engine, weights and device."""
import json
from pathlib import Path
import runpy
import unittest

VERIFY = Path(__file__).resolve().parents[1] / (
    'engine/docs/evidence/flash-nvfp4-20261229/verify.py')
MODULE = runpy.run_path(str(VERIFY))


class FlashEvidenceTest(unittest.TestCase):
    def test_requires_a_completed_lease_for_the_named_modes(self):
        check = MODULE['check_lease']
        nvml = dict(status='OK', worker_reaped=True, worker_returncode=0,
                    completed_queries=2, queries=2)
        record = dict(status='COMPLETED', child_returncode=0, compute_backend='nvml',
                      lease_inherited_by_child=True, nvml_session=nvml,
                      command=['python3', '-IB', 'driver', 'run1', 'plain'])
        check(record, 'run1', ['plain'])
        for other in [dict(status='ENV_ABORT'), dict(child_returncode=1),
                      dict(lease_inherited_by_child=False),
                      dict(nvml_session=dict(nvml, completed_queries=1))]:
            with self.assertRaises(ValueError):
                check({**record, **other}, 'run1', ['plain'])
        with self.assertRaises(ValueError):
            check(record, 'run1', ['standard'])

    def test_tool_call_and_stream_must_match(self):
        check = MODULE['tool_loop']
        tool = dict(id='t', type='function',
                    function=dict(name='lookup', arguments='{"code":"THOR"}'))
        assistant = dict(role='assistant', tool_calls=[tool])
        output = dict(role='tool', tool_call_id='t', content='7319')
        request = dict(tool=dict(messages=[]),
                       followup=dict(messages=[assistant, output], stream=True))
        choice = dict(message=assistant, finish_reason='tool_calls')
        delta = dict(delta=dict(content='7319'), finish_reason='stop')
        text = 'data: ' + json.dumps(dict(choices=[delta])) + '\r\n\r\n'
        done = 'data: [DONE]\r\n\r\n'
        reply = dict(tool=json.dumps(dict(choices=[choice])), followup=text+done)
        check(request, reply)
        for bad in [text, text+done+done, text.replace('7319', '73')+done]:
            with self.assertRaises(ValueError):
                check(request, dict(reply, followup=bad))
        output['tool_call_id'] = 'wrong'
        with self.assertRaises(ValueError):
            check(request, reply)

    def test_draft_counts_belong_to_the_two_greedy_requests(self):
        check = MODULE['draft_counts']
        log = ('[mtp-accept] request=a draft_counts=0,1,0,0\n'
               '[mtp-accept] request=b draft_counts=0,1,0,2')
        self.assertEqual(check(log, ['a', 'b']), [[0, 1, 0, 0], [0, 1, 0, 2]])
        for ids in [['other', 'b'], ['b', 'a'], ['a', 'a'], []]:
            with self.assertRaises(ValueError):
                check(log, ids)
