"""Exercise the extracted package from an empty, private application tree."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from tools.examples import response_project_receipt as lookup
from tools.project_tasks import store

RECORD = 'docs/evidence/sample/issued.json'
DATA = b'''{
  "stage": "issued",
  "status": "PASS",
  "publication": {
    "status": "PASS",
    "publication_revision": 17,
    "desired": "STOPPED"
  }
}
'''


class LookupReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Refuse to use an existing project or operation directory.
        if store.ROOT != ROOT:
            raise RuntimeError('Expected a self-contained archive')
        (ROOT / 'docs').mkdir()
        (ROOT / RECORD).parent.mkdir(parents=True)
        (ROOT / '.q4t-work').mkdir(mode=0o700)

    def setUp(self):
        self.source = ROOT / RECORD
        self.source.write_bytes(DATA)
        self.directory = ROOT / '.q4t-work' / self._testMethodName
        self.options = dict(model='sample', scope='https://example.invalid/v1 | sample',
                            record=RECORD, sha256=sha256(DATA).hexdigest())
        self.call = lookup.prepare(self.directory, **self.options)
        echo = ('model', 'background', 'store', 'metadata', 'temperature', 'max_output_tokens',
                'instructions', 'reasoning', 'tool_choice', 'parallel_tool_calls', 'tools')
        item = dict(type='function_call', name='read_release_record', arguments='{}',
                    status='completed', id='fc_one', call_id='call_one')
        self.reply = dict(object='response', id='resp_one', status='completed', output=[item],
                          **{k: self.call['body'][k] for k in echo})

    def dispatch(self):
        return lookup.answer_request(self.directory, scope=self.options['scope'], resource=self.reply)

    def test_automatic_progress_survives_reopen(self):
        root = self.directory.with_name(self.directory.name + '-auto')
        api = SimpleNamespace(api_key='sample', base_url='https://example.invalid/v1/')
        caps = dict(responses=dict(creation_receipt=dict(
            header='Idempotency-Key', requires_store=True, lookup_field='q4t_replay_only',
            lookup_value=True, recovery='retrieve_original_resource_or_stream',
            missing_receipt='stored_write_outcome_unknown')))

        def reopen(start):
            job = lookup.ResponsesReleaseLookup(
                root, api, tenant='sample', model='sample', record=RECORD,
                sha256=self.options['sha256'])
            return job._steps(caps, start=start)

        first = reopen(True)
        body = next(first)['options']['extra_body']
        pending = dict(self.reply, metadata=body['metadata'], output=[], status='in_progress')
        with self.assertRaises(lookup.responses.ResponsePending):
            first.send(pending)
        before = {p.name: p.read_bytes() for p in root.iterdir()}
        self.assertIn('poll-key', before)
        self.assertIn('call-poll-history', before)
        # An interrupted first append must not have any predecessor.
        staged = root / 'call-poll-tip.next'
        store.write_new(staged, before['call-poll-tip'])
        with self.assertRaises(lookup.UnresolvedRead):
            next(reopen(False))
        self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()},
                         {**before, staged.name: before['call-poll-tip']})
        staged.unlink()
        second = reopen(False)
        self.assertEqual(next(second)['id'], 'resp_one')
        with self.assertRaises(lookup.responses.ResponseStreamProtocolError):
            second.send(dict(pending, status='queued'))
        self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, before)
        self.assertFalse((root / 'claim').exists())

    def test_read_once_and_reopen(self):
        with store.lock(self.directory / 'intent'), self.assertRaises(BlockingIOError):
            self.dispatch()
        self.assertFalse((self.directory / 'claim').exists())
        answer, proof, fresh = self.dispatch()
        self.assertTrue(fresh)
        self.assertEqual(proof, dict(publication_revision=17, citation=f'[{RECORD}:L4-L6]',
                                     sha256=self.options['sha256']))
        self.assertEqual(answer['body']['input'][0]['call_id'], 'call_one')
        self.assertNotEqual(answer['key'], self.call['key'])
        self.source.unlink()
        self.assertEqual(self.dispatch(), (answer, proof, False))
        (self.directory / 'result').unlink()
        with self.assertRaises(lookup.UnresolvedRead):
            self.dispatch()

    def test_scope_and_catalog_checked_before_claim(self):
        with self.assertRaises(lookup.ReleaseLookupError):
            lookup.answer_request(self.directory, scope='other', resource=self.reply)
        self.reply.pop('tools')
        with self.assertRaises(lookup.ReleaseLookupError):
            self.dispatch()
        self.assertFalse((self.directory / 'claim').exists())
        self.assertEqual(lookup.original(self.directory, scope=self.options['scope']), self.call)

    def test_changed_record_cannot_be_retried_after_claim(self):
        self.source.write_bytes(DATA.replace(b'17', b'18'))
        with self.assertRaises(lookup.ReleaseLookupError):
            self.dispatch()
        self.source.write_bytes(DATA)
        with self.assertRaises(lookup.UnresolvedRead):
            self.dispatch()
        self.assertFalse((self.directory / 'result').exists())

    def test_private_directory_required(self):
        self.directory.chmod(0o755)
        with self.assertRaises(store.ContractError) as error:
            self.dispatch()
        self.assertEqual(error.exception.code, 'unsafe_path')
        self.assertFalse((self.directory / 'claim').exists())


if __name__ == '__main__':
    unittest.main()
