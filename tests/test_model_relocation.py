"""Regression checks for the recorded two-generation Chat exchange."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


SOURCE = (Path(__file__).resolve().parents[1] /
          'engine/docs/evidence/managed-model-binding-20261229/verify.py')
VERIFIER = runpy.run_path(str(SOURCE))


def observation():
    generations = []
    for number in (1, 2):
        chat = []
        for i, (question, answer) in enumerate(VERIFIER['QUESTIONS']):
            model = VERIFIER['MODEL']
            request = dict(model=model, temperature=0, reasoning_effort='none',
                           max_tokens=32, messages=[dict(role='user', content=question)])
            choice = dict(message=dict(role='assistant', content=answer), finish_reason='stop')
            reply = dict(id=f'chat-{number}-{i}', created=number, model=model,
                         object='chat.completion', usage=dict(completion_tokens=3),
                         choices=[choice])
            chat.append(dict(request=request, response=reply))
        generations.append(dict(generation=number, program_and_location_verified=True,
                                chat=chat))
    stop = dict(desired='STOPPED', quarantine=None, revision=17,
                generations=dict(controller=2, model=2))
    ledger = dict(stop, last_failure=1, active=dict(controller=None, model=None))
    stop.update(state='STOPPED', live_control=False, business_ready=False,
                stop_durable=True, cleanup_confirmed=True)
    return dict(engine='engine', online_refused=True, new_process=True,
                isolated_fault='SIGKILL', before=dict(controller=0, model=0),
                generations=generations, port_closed=True, exit=0,
                stop=stop, final=deepcopy(stop), ledger=ledger)


class ModelRelocation(unittest.TestCase):
    def test_generation_is_fresh(self):
        run = observation()
        verify = VERIFIER['check_business']
        verify(run, 'engine')
        prior, recovered = run['generations']
        recovered['chat'] = deepcopy(prior['chat'])
        with self.assertRaisesRegex(ValueError, 'response ID'):
            verify(run, 'engine')
        for i, item in enumerate(recovered['chat']):
            item['response']['id'] = f'new-{i}'
        with self.assertRaisesRegex(ValueError, 'out of order'):
            verify(run, 'engine')

    def test_terminal_state_agrees(self):
        for key, value in [('live_control', True), ('revision', 18)]:
            with self.subTest(key=key):
                run = observation()
                run['final'][key] = value
                with self.assertRaisesRegex(ValueError, 'stop not confirmed'):
                    VERIFIER['check_business'](run, 'engine')
