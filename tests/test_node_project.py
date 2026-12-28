"""Exercise the Python journal and the Node bridge with an in-memory transport."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures'
sys.path.insert(0, str(ROOT))
from chat_fixtures import capabilities
from tools.examples import project_query
from tools.examples.chat_client import ProtocolError
from tools.examples.tool_recovery import inspect_recovery
from tools.serve_protocol import js_client, query_project
from tools.serve_protocol.js_client import JsSdkClient, JsSdkError


class NodeProject(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.root = Path(self.tmp.name)
        self.enterContext(patch.object(project_query, 'ROOT', root))
        self.journal = root / '.q4t-work/query'
        self.calls = root / 'calls.jsonl'
        self.config = root / 'fixture.json'
        self.record = root / 'docs/release.md'
        self.record.parent.mkdir()
        self.record.write_text('release\n版本 123\naccepted\n')
        self.version = os.environ.get('Q4T_PROJECT_TEST_VERSION', '7.47.0')
        if 'Q4T_PROJECT_TEST_SDK' in os.environ:
            self.sdk = Path(os.environ['Q4T_PROJECT_TEST_SDK']).resolve(strict=True)
        else:
            self.sdk = root / 'stub'
            self.sdk.mkdir()
            (self.sdk / 'package.json').write_text(json.dumps(
                dict(name='openai', main='index.cjs', version=self.version)))
            shutil.copyfile(FIXTURES / 'project_peer.cjs', self.sdk / 'index.cjs')
        self.mode()
        self.client = JsSdkClient('http://127.0.0.1:1', self.sdk,
                                  sdk_version=self.version, timeout=4)
        popen = subprocess.Popen

        def launch(argv, **options):
            self.assertEqual(argv, ['node', str(js_client.BRIDGE)])
            for name in ['NODE_OPTIONS', 'NODE_PATH', 'OPENAI_API_KEY', 'OPENAI_PROJECT_ID']:
                self.assertNotIn(name, options['env'])
            options['env']['Q4T_PROJECT_FIXTURE'] = str(self.config)
            return popen(['node', '--import', str(FIXTURES / 'project_preload.mjs'),
                          *argv[1:]], **options)

        self.launch = self.enterContext(patch.object(js_client.subprocess, 'Popen',
                                                     side_effect=launch))

    def mode(self, mode='normal', paths=None):
        caps = capabilities()
        caps['template']['message_profile'] = 'qwen3.8-openai-v4'
        caps['chat']['refusal_output'] = dict(profile='q4t-refusal-v1', chat_json=True, chat_sse=True)
        self.config.write_text(json.dumps(dict(
            calls=str(self.calls), capabilities=caps, mode=mode,
            paths=paths or ['docs/release.md'])))

    def requests(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()]

    def query(self, stream=True):
        return project_query.run(self.journal, self.client.base_url, '核实版本', stream=stream,
                                 client=self.client, max_rounds=2)

    def test_json_reads_source_and_retains_complete_receipt(self):
        with patch.dict(os.environ, dict(NODE_OPTIONS='--invalid', NODE_PATH='/unused',
                                         OPENAI_API_KEY='unused', OPENAI_PROJECT_ID='unused')):
            self.assertIn('[docs/release.md:L1-L3]', self.query(False))
        self.assertEqual(len(self.requests()), 3)
        self.assertEqual(self.launch.call_count, 3)
        state = inspect_recovery(self.journal)
        self.assertEqual((state['state'], state['completed_tool_calls']), ('COMPLETED', 1))
        result = json.loads(next(m['content'] for m in state['messages'] if m['role'] == 'tool'))
        self.assertEqual(result['source']['sha256'], sha256(self.record.read_bytes()).hexdigest())
        self.assertIn('版本 123', result['source']['text'])
        with self.assertRaises(FileExistsError):
            self.query(False)
        self.assertEqual(len(self.requests()), 3)

    def test_stream_cli_orders_the_full_batch(self):
        (self.root / 'docs/notes.md').write_text('notes\n')
        self.mode(paths=['docs/notes.md', 'docs/release.md'])
        args = ['query_project.py', '--base-url', self.client.base_url,
                '--directory', str(self.journal), '--sdk-directory', str(self.sdk),
                '--question', '核实两份资料', '--sdk-version', self.version,
                '--max-rounds', '2', '--max-tokens', '128', '--protocol-sha256', 'a' * 64]
        with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()) as out:
            query_project.main()
        self.assertIn('[docs/release.md:L1-L3]', out.getvalue())
        self.assertIn('[docs/notes.md:L1-L1]', out.getvalue())
        state = inspect_recovery(self.journal)
        self.assertEqual((state['state'], state['completed_tool_calls']), ('COMPLETED', 2))
        final = self.requests()[-1]['request']
        self.assertTrue(final['stream'])
        self.assertEqual(final['max_tokens'], 128)
        self.assertEqual([m['tool_call_id'] for m in final['messages'] if m['role'] == 'tool'],
                         ['call-0', 'call-1'])
        before = self.calls.read_bytes()
        record = self.journal / 'round-00-tool-000-result.json'
        record.write_text(json.dumps(dict(json.loads(record.read_bytes()), tool_call_id='other')))
        self.assertEqual(inspect_recovery(self.journal)['state'], 'RECORDS_INVALID')
        self.assertEqual(self.calls.read_bytes(), before)

    def test_failed_capture_stops_before_the_tool_plan(self):
        from tools.examples.chat_client import make_request
        from tools.examples.project_records import TOOLS
        request = make_request([dict(role='user', content='read')], TOOLS, stream=True)

        def fail(chunk):
            self.assertTrue(chunk)
            raise OSError('fixture sink closed')

        with self.assertRaisesRegex(OSError, 'fixture sink closed'):
            self.client.complete(request, sink=fail)
        self.assertEqual(len(self.requests()), 1)
        self.assertEqual(self.launch.call_count, 1)

    def test_preflight_rejects_an_unexpected_protocol_before_chat(self):
        self.client.protocol_sha256 = 'b' * 64
        with self.assertRaises(JsSdkError):
            self.query()
        self.assertEqual(len(self.requests()), 1)
        self.assertFalse((self.journal / 'round-00-submitted.json').exists())

    def test_version_mismatch_fails_before_io(self):
        version = '6.34.0' if self.version == '7.47.0' else '7.47.0'
        client = JsSdkClient(self.client.base_url, self.sdk, sdk_version=version)
        with self.assertRaises(JsSdkError):
            client.capabilities()
        self.assertFalse(self.calls.exists())

    def capability_body(self, change):
        config = json.loads(self.config.read_bytes())
        config['capabilityBody'] = change(config['capabilities'])
        self.config.write_text(json.dumps(config))

    def rejected_preflight(self, reason):
        with self.assertRaisesRegex(ProtocolError, reason):
            self.query()
        self.assertEqual(len(self.requests()), 1)
        self.assertTrue(self.requests()[0]['url'].endswith('/v1/capabilities'))
        self.assertFalse((self.journal / 'round-00-submitted.json').exists())

    def test_fractional_schema_version_does_not_become_integer(self):
        self.capability_body(lambda caps: json.dumps(dict(caps, schema_version=1.0)))
        self.rejected_preflight('unsupported capability document')

    def test_oversized_capabilities_stop_before_chat(self):
        self.capability_body(lambda caps: json.dumps(caps).ljust(70 * 1024))
        self.rejected_preflight('oversized capability response')

    def test_capability_limit_preserves_alias_allowance(self):
        self.capability_body(lambda caps: json.dumps(dict(caps, model_aliases=['alias'])).ljust(65537))
        self.assertEqual(self.client.capabilities()['model_aliases'], ['alias'])

    def test_capability_reader_disagreement_stops_before_chat(self):
        original = self.client._call

        def conflict(*args, **kwargs):
            report, wire = original(*args, **kwargs)
            report['result']['model'] = 'other'
            return report, wire

        with patch.object(self.client, '_call', side_effect=conflict):
            self.rejected_preflight('capability disagreement')

    def test_local_errors_never_launch_a_child(self):
        for base in ['http://user@host/v1', 'http://host/v1?private=value']:
            with self.assertRaises(ProtocolError):
                JsSdkClient(base, self.sdk)
        with self.assertRaises(ProtocolError):
            JsSdkClient(self.client.base_url, self.sdk, sdk_version='latest')
        with self.assertRaises(ProtocolError):
            self.client.complete(dict(model='test', request_id='absent_token'))
        self.launch.assert_not_called()

    def failed(self, mode):
        self.mode(mode, paths=['docs/release.md', 'docs/notes.md'])
        with self.assertRaises(JsSdkError) as caught:
            self.query()
        self.assertEqual(len(self.requests()), 2)
        self.assertEqual(self.launch.call_count, 2)
        state = inspect_recovery(self.journal)
        self.assertEqual((state['state'], state['attempted_tool_calls']),
                         ('REQUEST_OUTCOME_UNKNOWN', 0))
        self.assertFalse(state['automatic_retry'])
        self.assertGreater((self.journal / 'round-00-wire.bin').stat().st_size, 0)
        for name in ('plan', 'response', 'history'):
            self.assertFalse((self.journal / ('round-00-' + name + '.json')).exists())
        self.assertFalse(list(self.journal.glob('*-tool-*-started.json')))
        return caught.exception.details

    def test_invalid_second_call_stops_the_entire_batch(self):
        self.failed('unknown-tool')

    def test_missing_terminal(self):
        self.failed('missing-done')

    def test_disconnect(self):
        self.failed('disconnect')

    def test_cut_after_tool_execution_does_not_repeat_the_read(self):
        self.mode('followup-cut')
        with self.assertRaises(JsSdkError):
            self.query()
        before = self.calls.read_bytes()
        self.assertEqual(len(self.requests()), 3)
        self.assertEqual(len(list(self.journal.glob('*-tool-*-started.json'))), 1)
        self.assertEqual(len(list(self.journal.glob('*-tool-*-result.json'))), 1)
        self.assertGreater((self.journal / 'round-01-wire.bin').stat().st_size, 0)
        for _ in range(2):
            state = inspect_recovery(self.journal)
            self.assertEqual(state['state'], 'REQUEST_OUTCOME_UNKNOWN')
            self.assertFalse(state['automatic_retry'])
            self.assertEqual((state['attempted_tool_calls'], state['completed_tool_calls']), (1, 1))
        self.assertEqual(self.calls.read_bytes(), before)

    def test_child_exit_preserves_bytes(self):
        self.assertEqual(self.failed('child-crash')['returncode'], 17)

    def test_server_error_no_retry(self):
        details = self.failed('http-error')
        self.assertEqual((details['status'], details['code']), (503, 'overloaded'))

    def test_missing_record_is_a_business_result(self):
        self.mode(paths=['docs/missing.md'])
        self.assertIn('record_not_found', self.query())
        self.assertEqual(inspect_recovery(self.journal)['state'], 'COMPLETED')

    def test_disagreement_never_dispatches(self):
        original = self.client._call

        def conflict(action, *args, **kwargs):
            result, raw = original(action, *args, **kwargs)
            if action == 'chat':
                result['planned'][0]['call_id'] = 'other'
            return result, raw

        with patch.object(self.client, '_call', side_effect=conflict), self.assertRaisesRegex(
                ProtocolError, 'tool plan disagreement'):
            self.query()
        self.assertEqual(inspect_recovery(self.journal)['attempted_tool_calls'], 0)


class IsolatedCommand(unittest.TestCase):
    def test_help_without_sdk_from_a_different_directory(self):
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run([sys.executable, '-IB', ROOT / 'tools/serve_protocol/query_project.py',
                                     '--help'], cwd=cwd, check=True, capture_output=True)
        self.assertIn(b'--sdk-directory', result.stdout)
        self.assertIn(b'--no-stream', result.stdout)
