"""Check the plain Qwen4-35B profiler before opening any model or session."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/tools/evalscope/profile_http.py'))
NAME = V['QWEN4']


class Profile(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / 'model'
        self.tokenizer = self.model / 'tokenizer-compat'
        self.tokenizer.mkdir(parents=True)
        (self.tokenizer / 'tokenizer.json').write_text('{}')
        self.ready = f'[q4t] serving on port 1234 (host 127.0.0.1, model {NAME})'
        self.log = '\n'.join([*V['PLAIN'], self.ready])
        (self.root / 'server.log').write_text(self.log)
        self.serve = ['q4t', 'serve', '--model-dir', str(self.model), '--port', '1234',
                      '--max-seq', '1', '--max-prefill', '8192', '--max-len', '208896',
                      '--max-tokens', '256', '--no-mtp', '--request-deadline-ms', '5400000']
        self.digest = sha256(b'prompt').hexdigest()
        self.refs = [dict(length=n, deterministic=True, outputs=[self.digest] * 3)
                     for n in V['LENGTHS']]

    def source(self, argv, env=None, complete=True):
        (self.root / 'server-command.json').write_text(json.dumps(
            dict(argv=argv, effective_q4t_environment=env or {})))
        return V['qwen4_source'](self.root, self.model,
                                 dict(full_five_tier_completed=complete), self.refs)

    def test_recorded_client_matches_interpreter(self):
        exe = self.root / 'evalscope'
        version = b'1.12.0\n'
        with patch('subprocess.check_output', return_value=version) as probe:
            client, actual = V['checked_client'](exe, version, {})
            self.assertEqual(client, [probe.call_args.args[0][0], str(exe)])
            self.assertEqual(actual, version)
            with self.assertRaises(ValueError):
                V['checked_client'](exe, b'1.11.0', {})

    def test_no_export_after_failed_launcher(self):
        V['check_shutdown'](0, 0)
        for pair in ((1, 0), (0, 2), (0, -9), (0, None)):
            with self.assertRaises(RuntimeError):
                V['check_shutdown'](*pair)

    def test_plain_server_only(self):
        self.assertEqual(self.source(self.serve), (self.tokenizer, self.serve[-2:]))
        self.assertEqual(self.source(self.serve[:-2]), (self.tokenizer, []))
        for argv in (self.serve + ['--mtp'], self.serve[:-3],
                     self.serve[:-1] + ['0'], self.serve + ['--port', '1234']):
            with self.assertRaises(ValueError):
                self.source(argv)
        with self.assertRaises(ValueError):
            self.source(self.serve, {'Q4T_TEST': 'yes'})
        with self.assertRaises(ValueError):
            self.source(self.serve, complete=False)
        (self.tokenizer / 'tokenizer.json').unlink()
        with self.assertRaises(ValueError):
            self.source(self.serve)

    def test_actual_modes(self):
        check = V['check_plain']
        check(self.log, 1234)
        for bad in (self.log.replace(NAME, 'other'), self.log.replace('mtp=0', 'mtp=1'),
                    self.log + '\n' + V['PLAIN'][0], self.ready):
            with self.assertRaises(ValueError):
                check(bad, 1234)

    def test_client_and_original_outputs(self):
        command = ['evalscope', 'perf', '--model', NAME, '--tokenizer-path',
                   str(self.tokenizer), '--min-prompt-length', '4048',
                   '--max-prompt-length', '4096', '--max-tokens', '256',
                   '--seed', '20260920', '--temperature', '0', '--parallel', '1',
                   '--number', '3', '--stream', '--no-apply-chat-template']
        row = dict(text='prompt', response_id_valid=True, success=1, request_stream=True,
                   requested_max_tokens=256, actual_input=4075, actual_output=256,
                   finish=['length'])
        def check(argv, item=row):
            V['check_case'](argv, 4096, self.tokenizer, [item] * 3, self.refs[1])
        check(command)
        for field in ('--model', '--tokenizer-path', '--seed', '--min-prompt-length'):
            wrong = command.copy()
            wrong[wrong.index(field) + 1] = '4096'
            with self.assertRaises(ValueError):
                check(wrong)
        for change in (dict(actual_input=4047), dict(text='changed'), dict(actual_output=255)):
            with self.assertRaises(ValueError):
                check(command, dict(row, **change))

    def test_wire_and_stream_identity(self):
        request = dict(model=NAME, prompt='prompt', stream=True, seed=20260920,
                       stream_options=dict(include_usage=True), max_tokens=256, temperature=0.)
        first = dict(model=NAME, id='one', choices=[{}])
        check = V['check_wire']
        self.assertEqual(check(request, [first], self.digest), 'one')
        for change in (dict(model='other'), dict(prompt='wrong'), dict(stream=False),
                       dict(seed=1), dict(temperature=True), dict(max_tokens=255)):
            with self.assertRaises(ValueError):
                check(dict(request, **change), [first], self.digest)
        for second in (dict(first, id='two'), dict(first, model='other')):
            with self.assertRaises(ValueError):
                check(request, [first, second], self.digest)


if __name__ == '__main__':
    unittest.main()
