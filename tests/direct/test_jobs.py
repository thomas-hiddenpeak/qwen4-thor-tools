"""Verify the standalone Batch and Evals sources against small synthetic jobs."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from tools.serve_responses.batch_results import index_batch_results


ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / 'tests/fixtures/jobs.json').read_bytes())


def line(value):
    return (json.dumps(value) + '\n').encode()


class JobClients(unittest.TestCase):
    def test_source_set(self):
        paths = set()
        for entry in (ROOT / 'batch-evals.sha256').read_text().splitlines():
            expected, name = entry.split('  ')
            self.assertNotIn(name, paths)
            paths.add(name)
            self.assertEqual(sha256((ROOT / name).read_bytes()).hexdigest(), expected, name)
        self.assertEqual(len(paths), 18)

    def test_index_checks_input_and_delivered_bytes(self):
        request = DATA['request']
        batch = dict(DATA['batch'], **request)
        raw, result = line(DATA['input']), line(DATA['row'])
        meta = dict(id=batch['output_file_id'], object='file', purpose='batch_output',
                    created_at=103, expires_at=2592103, status='processed', bytes=len(result),
                    filename=batch['id'] + '_output.jsonl')
        pin = sha256(result).hexdigest()

        def read(source=raw, output=result):
            return index_batch_results(batch, request=request, batch_id=batch['id'],
                input_bytes=source, input_sha256=sha256(raw).hexdigest(),
                files=[dict(file=meta, chunks=[output[:7], output[7:]], sha256=pin)])

        ref, = read()
        self.assertEqual((ref['custom_id'], ref['sha256']), ('example', pin))
        with self.assertRaises(ValueError):
            read(source=raw.replace(b'blue', b'pink'))
        with self.assertRaises(ValueError):
            read(output=result.replace(b'[1]', b'[2]'))
        with self.assertRaises(ValueError):
            read(output=result[:-1])

    @unittest.skipUnless(find_spec('openai'), 'requires an installed OpenAI SDK')
    def test_eval_lookup_only(self):
        from tools.serve_responses.eval_client import recover_eval_write
        original = {'name': 'Example'}
        options = dict(key='unit', capabilities=DATA['capabilities'])
        client = Mock()
        with self.assertRaises(ValueError):
            recover_eval_write(client, '/v1/evals', original, **options)
        client.with_options.assert_not_called()

        import importlib
        import openai
        http = importlib.import_module(openai.DefaultHttpxClient.__mro__[1].__module__.split('.')[0])
        sent = []

        def answer(request):
            self.assertEqual(request.method, 'POST')
            self.assertEqual(request.url.path, '/v1/evals/eval_sample')
            self.assertEqual(request.headers['Idempotency-Key'], 'unit')
            sent.append(json.loads(request.content))
            return http.Response(200, json=dict(DATA['eval'], id=identity))

        transport = openai.DefaultHttpxClient(transport=http.MockTransport(answer), trust_env=False)
        with openai.OpenAI(api_key='fixture', http_client=transport,
                           base_url='https://fixture.invalid/v1') as client:
            identity = 'eval_sample'
            found = recover_eval_write(client, '/v1/evals/eval_sample', original, **options)
            self.assertEqual(found.id, identity)
            identity = 'eval_other'
            with self.assertRaises(ValueError):
                recover_eval_write(client, '/v1/evals/eval_sample', original, **options)
        self.assertEqual(sent, [dict(original, q4t_replay_only=True)] * 2)
        self.assertEqual(original, {'name': 'Example'})
