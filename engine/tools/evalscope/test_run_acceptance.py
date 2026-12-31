"""Runner contracts with synthetic SQLite and mocked processes; no HTTP/GPU."""
import base64
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_acceptance as runner

ROOT = Path(__file__).resolve().parents[2]


class RunnerContractTest(unittest.TestCase):
    def setUp(self):
        (ROOT / '.q4t-work').mkdir(mode=0o700, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='runner-host-', dir=ROOT / '.q4t-work')
        self.root = Path(self.temp.name)
        self.binary = self.root / 'build/q4t'
        self.binary.parent.mkdir()
        self.binary.write_text('synthetic binary; never executed')
        (self.binary.parent / 'CMakeCache.txt').write_text('synthetic cache')
        self.fixtures = self.root / 'fixtures'
        for length in runner.LENGTHS + [261887]:
            directory = self.fixtures / f'context-{length}'
            directory.mkdir(parents=True)
            (directory / 'requests.jsonl').write_text(json.dumps({'prompt': f'prompt-{length}'}) + '\n')
        self.out = self.root / '.q4t-work/result'
        self.clients = []
        self.servers = []
        self.client_rc = 0
        self.http_success = 1
        self.effective_length = None
        self.effective_prefill = None
        self.output_delta = 0
        self.no_database = False
        self.latency = 1.0
        self.quality = False
        self.cleanup_error = False
        self.response_id = "chatcmpl-synthetic"
        self.reply_model = None
        self.sent_model = None
        self.usage_model = None
        self.draft_log = ''

    def tearDown(self):
        self.temp.cleanup()

    def fake_server(self, command, **kwargs):
        length = int(command[command.index('--max-len') + 1])
        prefill = int(command[command.index('--max-prefill') + 1])
        actual = prefill if self.effective_prefill is None else self.effective_prefill
        effective = self.effective_length if self.effective_length is not None else length
        text = (f'[q4t][budget]   => max_len={effective} max_seq=1\n'
                f'[q4t][capacity] requested_max_len={length} requested_max_seq=1 '
                f'requested_max_prefill={prefill} effective_max_len={effective} '
                f'effective_max_seq=1 effective_max_prefill={actual} '
                'budget_enabled=1 budget_feasible=true\n[q4t] serving on port 8000\n')
        text += self.draft_log
        if 'stdout' in kwargs:
            kwargs['stdout'].write(text)
            kwargs['stdout'].flush()
        else:
            kwargs['log_path'].write_text(text)
        snapshots = []
        instance = SimpleNamespace(pid=424242, returncode=None, terminated=False,
                                   closed=False, snapshots=snapshots, kwargs=kwargs)
        instance.poll = lambda: instance.returncode
        def terminate():
            instance.terminated = True
        def wait(timeout=None):
            instance.returncode = 0
            return 0
        def close():
            instance.closed = True
            if self.cleanup_error:
                raise RuntimeError('synthetic cleanup failure')
        instance.terminate = terminate
        instance.kill = terminate
        instance.wait = wait
        instance.close = close
        instance.snapshot = snapshots.append
        self.servers.append(instance)
        return instance

    def fake_client(self, command, **kwargs):
        self.clients.append(command)
        self.assertIn('--no-test-connection', command)
        self.assertEqual(command[command.index('--warmup-num') + 1], '0')
        if self.no_database:
            return SimpleNamespace(returncode=self.client_rc)
        def arg(name):
            return command[command.index(name) + 1]
        start = time.perf_counter()
        inputs = Path(arg('--dataset-path')).read_text().splitlines()
        number, length, tokens = int(arg('--number')), int(arg('--min-prompt-length')), int(arg('--max-tokens'))
        db_path = Path(arg('--outputs-dir')) / 'benchmark_data.db'
        with sqlite3.connect(db_path) as db:
            db.execute('create table result(success integer,prompt_tokens integer,completion_tokens integer,'
                       'response_messages text,first_chunk_latency real,latency real,request text,'
                       'start_time real,completed_time real)')
            for i in range(number):
                prompt = json.loads(inputs[i])['prompt']
                length = int(prompt.split('-')[-1])
                messages = [{'id': self.response_id, 'model': self.reply_model or arg('--model'),
                             'choices': [{'delta': {'content': 'ok'},
                                           'finish_reason': 'stop' if self.quality else 'length'}]}]
                if self.usage_model is not None:
                    messages.append(dict(id=self.response_id, model=self.usage_model,
                                         choices=[], usage={'completion_tokens': tokens}))
                request = {'model': self.sent_model or arg('--model'),
                           'prompt': prompt, 'stream': '--stream' in command, 'max_tokens': tokens}
                encoded = base64.b64encode(pickle.dumps(messages)).decode()
                db.execute('insert into result values (?,?,?,?,?,?,?,?,?)',
                           (self.http_success, length, (2 if self.quality else tokens) + self.output_delta,
                            encoded, .1, self.latency, json.dumps(request), start, time.perf_counter()))
        return SimpleNamespace(returncode=self.client_rc)

    def invoke(self, *extra, mode='performance'):
        argv = ['run_acceptance.py', '--mode', mode, '--binary', str(self.binary),
                '--model-dir', str(self.root / 'model'), '--fixtures', str(self.fixtures),
                '--output', str(self.out), *extra]
        with ExitStack() as stack:
            stack.enter_context(patch.object(runner, 'ROOT', self.root))
            stack.enter_context(patch.object(sys, 'argv', argv))
            stack.enter_context(patch.object(runner.subprocess, 'check_output', return_value=b'synthetic metadata\n'))
            stack.enter_context(patch.object(runner.subprocess, 'Popen', side_effect=self.fake_server))
            stack.enter_context(patch.object(runner.subprocess, 'run', side_effect=self.fake_client))
            stack.enter_context(patch.dict(sys.modules, {'isolated_scope': SimpleNamespace(IsolatedScope=self.fake_server)}))
            stack.enter_context(redirect_stdout(io.StringIO()))
            runner.main()

    def read(self, relative):
        return json.loads((self.out / relative).read_text())

    def qwen4_model(self):
        model = self.root / 'model'
        tokenizer = model / 'tokenizer-compat'
        tokenizer.mkdir(parents=True)
        (tokenizer / 'tokenizer.json').write_text('{}')
        return model, tokenizer

    def test_qwen4_profile_keeps_root_and_selects_client_tokenizer(self):
        model, tokenizer = self.qwen4_model()
        self.invoke('--qwen4-35b', '--perf-lengths', '1024', '--perf-repeats', '1')
        server = self.read('server-command.json')['argv']
        self.assertEqual(server[server.index('--model-dir') + 1], str(model))
        self.assertEqual(server[server.index('--max-prefill') + 1], '8192')
        self.assertIn('--no-mtp', server)
        cmd, = self.clients
        self.assertEqual(cmd[cmd.index('--model') + 1], 'qwen4-35b-a3b')
        self.assertEqual(cmd[cmd.index('--tokenizer-path') + 1], str(tokenizer))

    def test_plain_35b_explicit_prefill(self):
        self.qwen4_model()
        self.invoke('--qwen4-35b', '--max-prefill', '4096',
                    '--perf-lengths', '1024', '--perf-repeats', '1')
        server = self.read('server-command.json')['argv']
        self.assertEqual(server[server.index('--max-prefill') + 1], '4096')
        self.assertIn('--no-mtp', server)
        evidence = self.read('capacity.json')
        self.assertEqual(evidence['effective']['max_prefill'], 4096)
        self.assertTrue(evidence['matches_requested'])
        self.assertEqual(len(self.clients), 1)

    def test_35b_prefill_mismatch_stops_before_http(self):
        self.qwen4_model()
        self.effective_prefill = 8192
        with self.assertRaisesRegex(RuntimeError, 'effective server capacity'):
            self.invoke('--qwen4-35b', '--max-prefill', '4096')
        self.assertFalse(self.clients)
        self.assertFalse(self.read('capacity.json')['matches_requested'])

    def test_4096_is_only_for_plain_35b_performance_and_quality(self):
        self.qwen4_model()
        for flags in ((), ('--qwen4-35b', '--mtp'), ('--qwen4-35b', '--mtp-default'),
                      ('--qwen4-35b', '--mode', 'limits'), ('--qwen4-35b', '--mtp-suffix')):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.invoke('--max-prefill', '4096', *flags)
        self.assertFalse(self.servers)

    def test_qwen4_mismatched_request(self):
        self.qwen4_model()
        self.sent_model = 'qwen3.8-flash-next'
        with self.assertRaisesRegex(RuntimeError, 'unexpected model'):
            self.invoke('--qwen4-35b')
        self.assertFalse(self.read('exit.json')['http_output_checks_passed'])

    def test_qwen4_mismatched_response(self):
        self.qwen4_model()
        self.reply_model = 'qwen3.8-flash-next'
        with self.assertRaisesRegex(RuntimeError, 'unexpected model'):
            self.invoke('--qwen4-35b')
        self.assertFalse(self.read('exit.json')['http_output_checks_passed'])

    def test_qwen4_mismatched_usage_only_frame(self):
        self.qwen4_model()
        self.usage_model = 'qwen3.8-flash-next'
        with self.assertRaisesRegex(RuntimeError, 'unexpected model'):
            self.invoke('--qwen4-35b')
        self.assertFalse(self.read('exit.json')['http_output_checks_passed'])

    def test_qwen4_explicit_full_head_mtp3(self):
        self.qwen4_model()
        self.draft_log = '[mtp-accept] request=chatcmpl-synthetic draft_counts=30,25,11,35\n'
        self.invoke('--qwen4-35b', '--mtp', '--mtp-k', '3',
                    '--perf-lengths', '1024', '--perf-repeats', '1')
        server = self.read('server-command.json')['argv']
        self.assertEqual(server[server.index('--max-seq') + 1], '1')
        self.assertEqual(server[server.index('--mtp-k') + 1], '3')
        self.assertIn('--mtp', server)
        self.assertNotIn('--no-mtp', server)
        self.assertNotIn('--mtp-subset-head', server)
        activity = self.read('context-1024/mtp-activity.json')
        self.assertEqual(activity[self.response_id]['plain_tail'], 3)
        self.assertNotIn('Q4T_MTP_TIMING',
                         self.read('server-command.json')['effective_q4t_environment'])
        cmd, = self.clients
        self.assertEqual(cmd[cmd.index('--model') + 1], 'qwen4-35b-a3b')

    def test_qwen4_timing_limited_to_one_diagnostic(self):
        self.qwen4_model()
        self.draft_log = ('[mtp-accept] request=chatcmpl-synthetic draft_counts=0,0,0,63\n' +
                          '[mtp-timing] B=1 draft=2.1 verify=8.0 extend+accept=0.4 '
                          'ms (k=3 a=[3]) suffix=0\n' * 63)
        for extra in ([], ['--perf-lengths', '1024'],
                      ['--perf-lengths', '1024,4096', '--perf-repeats', '1'],
                      ['--perf-lengths', '1024', '--perf-repeats', '1',
                       '--extra-lengths', '1024', '--target-total', '4096']):
            with self.assertRaises(SystemExit):
                self.invoke('--qwen4-35b', '--mtp', '--mtp-phase-timing', *extra)
        self.assertFalse(self.servers)
        self.invoke('--qwen4-35b', '--mtp', '--mtp-phase-timing',
                    '--perf-lengths', '1024', '--perf-repeats', '1')
        server = self.read('server-command.json')
        self.assertEqual(server['effective_q4t_environment']['Q4T_MTP_TIMING'], '1')
        self.assertEqual(len(self.clients), 1)

    def test_qwen4_rejects_plain_fallback_or_unmatched_histograms(self):
        self.qwen4_model()
        with self.assertRaisesRegex(RuntimeError, 'MTP response identity'):
            self.invoke('--qwen4-35b', '--mtp', '--perf-lengths', '1024',
                        '--perf-repeats', '1')
        self.assertFalse(self.read('exit.json')['http_output_checks_passed'])
        rows = [dict(response_id='a', actual_output=256)]
        log = '[mtp-accept] request=a draft_counts=0,0,0,63\n'
        for bad in [log * 2, log.replace('=a ', '=b '), log.replace('63', '0'),
                    log.replace('63', '64'), log.replace('63', '9'), log.replace('63', '')]:
            with self.assertRaises(RuntimeError):
                runner.mtp3_activity(bad, rows)
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity(log, rows * 2)
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity(log, rows, timed=True)
        with self.assertRaisesRegex(RuntimeError, 'phase record'):
            runner.mtp3_activity(log + '[mtp-timing] invalid\n', rows, timed=True)

    def test_verified_lead_is_distinct_from_the_final_tail(self):
        a = [dict(response_id='a', actual_input=1006, actual_output=256,
                  request_stream=True)]
        lead = '[mtp-lead] request=a prompt=1006 position=1007\n'
        end = '[mtp-accept] request=a draft_counts=29,25,11,35 plain_lead=1\n'
        prior = runner.mtp3_activity(lead + end, a)
        self.assertEqual(prior, {'a': dict(draft_counts=[29, 25, 11, 35],
                                           plain_tail=3, plain_lead=1,
                                           lead_position=1007)})
        b = [dict(response_id='b', actual_output=256)]
        legacy = '[mtp-accept] request=b draft_counts=30,25,11,35\n'
        self.assertEqual(runner.mtp3_activity(lead + end + legacy, b, previous=prior),
                         {'b': dict(draft_counts=[30, 25, 11, 35], plain_tail=3)})
        bad_lead = lead.replace('1006', '1007').replace('position=1007', 'position=1008')
        for bad in [end, lead, lead * 2 + end, end + lead,
                    lead + end.replace(' plain_lead=1', ''),
                    lead + end.replace('lead=1', 'lead=2'),
                    lead.replace('1007', '1008') + end, bad_lead + end,
                    lead + end + lead.replace('=a ', '=b '),
                    lead + end.replace('29,', '32,'),  # no ordinary tail
                    lead + end.replace('29,', '27,'),  # five left
                    lead + end.replace('29,25,11,35', '0,0,0,0')]:
            with self.assertRaises(RuntimeError):
                runner.mtp3_activity(bad, a)
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity(lead + end, [dict(a[0], request_stream=False)])
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity(bad_lead + end + legacy, b, previous=prior)
        # One real four-position step needs both the lead and its final tail.
        single = end.replace('29,25,11,35', '0,0,0,1')
        timing = '[mtp-timing] B=1 draft=1.0 verify=2.0 extend+accept=3.0 ms (k=3 a=[3]) suffix=0\n'
        short = [dict(a[0], actual_output=6)]
        runner.mtp3_activity(lead + timing + single, short, timed=True)
        for bad in [timing + lead + single, lead + single + timing]:
            with self.assertRaisesRegex(RuntimeError, 'phases outside'):
                runner.mtp3_activity(bad, short, timed=True)
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity(lead + timing.replace('[3]', '[2]') + single,
                                 short, timed=True)

    def test_mtp_coverage_cannot_reuse_a_previous_case(self):
        first = '[mtp-accept] request=a draft_counts=0,0,0,63\n'
        second = first.replace('=a ', '=b ')
        a = [dict(response_id='a', actual_output=256)]
        b = [dict(response_id='b', actual_output=256)]
        previous = runner.mtp3_activity(first, a)
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity(first, a, previous=previous)
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity(first + second, a)
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity(second, b, previous=previous)
        self.assertEqual(list(runner.mtp3_activity(first + second, b, previous=previous)), ['b'])
        with self.assertRaises(RuntimeError):
            runner.mtp3_activity('[mtp-accept] request=a draft_counts=255,0,0,0\n', a)
        timing = '[mtp-timing] B=1 draft=2.1 verify=8.0 extend+accept=0.4 ms (k=3 a=[{}]) suffix=0\n'
        log = '[mtp-accept] request=a draft_counts=1,0,0,1\n'
        short = [dict(response_id='a', actual_output=6)]
        with self.assertRaisesRegex(RuntimeError, 'final MTP step'):
            runner.mtp3_activity(log + timing.format(3) + timing.format(0), short, True)
        runner.mtp3_activity(log + timing.format(0) + timing.format(3), short, True)
        malformed = timing.format(3).rstrip() + ' gpu[ draft=0.1 ]\n'
        with self.assertRaisesRegex(RuntimeError, 'phase record'):
            runner.mtp3_activity(log + timing.format(0) + malformed, short, True)
        full = timing.format(3).rstrip() + ' gpu[ draft=0.1 verify=8.0 extend=1.2 ]\n'
        runner.mtp3_activity(log + timing.format(0) + full, short, True)

    def test_qwen4_bad_profile_fails_before_start(self):
        with self.assertRaises(SystemExit):
            self.invoke('--qwen4-35b')
        self.qwen4_model()
        for extra in (['--mtp-default'], ['--mtp', '--mtp-default'],
                      ['--mtp', '--mtp-k', '2'], ['--mtp', '--mtp-suffix'],
                      ['--mtp', '--mtp-subset-head', 'subset'],
                      ['--moe-resident-slots', '8'],
                      ['--moe-trace-dir', 'trace', '--moe-trace-workload', 'workload']):
            with self.assertRaises(SystemExit):
                self.invoke('--qwen4-35b', *extra)
        self.assertEqual(self.servers, [])

    def test_default_five_tiers_keep_batched_three(self):
        self.invoke()
        self.assertEqual(len(self.clients), 5)
        for cmd in self.clients:
            self.assertEqual(cmd[cmd.index('--model') + 1], 'qwen3.8-flash-next')
            self.assertEqual(cmd[cmd.index('--tokenizer-path') + 1], str(self.root / 'model'))
        self.assertEqual([int(c[c.index('--number') + 1]) for c in self.clients], [3] * 5)
        plan = self.read('performance-plan.json')
        self.assertEqual(plan['lengths'], runner.LENGTHS)
        self.assertFalse(plan['partial'])
        status = self.read('exit.json')
        self.assertTrue(status['full_five_tier_completed'])
        self.assertFalse(status['full_offload_matrix_completed'])
        self.assertFalse(status['performance_acceptance'])

    def test_suffix_is_explicit_and_keeps_subset_selection(self):
        artifact = self.root / 'subset'
        self.invoke('--mtp', '--mtp-suffix', '--mtp-subset-head', str(artifact))
        command = self.read('server-command.json')['argv']
        self.assertIn('--mtp-suffix', command)
        self.assertEqual(command[command.index('--mtp-k') + 1], '3')
        self.assertEqual(command[command.index('--mtp-subset-head') + 1],
                         str(artifact))

    def test_suffix_rejects_plain_and_other_k_before_launch(self):
        for options in [('--mtp-suffix',),
                        ('--mtp', '--mtp-suffix', '--mtp-k', '2')]:
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.invoke(*options)
        self.assertFalse(self.servers)

    def test_selected_tier_is_partial_with_per_request_evidence(self):
        self.invoke('--perf-lengths', '45056', '--perf-repeats', '3')
        self.assertEqual(len(self.clients), 3)
        self.assertTrue(all(c[c.index('--number') + 1] == '1' for c in self.clients))
        self.assertTrue(self.read('exit.json')['partial_performance_matrix'])
        self.assertEqual(self.read('performance-plan.json')['scope'], 'partial')
        self.assertEqual((self.out / 'server.pid').read_text().strip(), '424242')
        boundaries = self.read('context-45056/request-boundaries.json')
        self.assertEqual([r['request_index'] for r in boundaries], [1, 2, 3])
        self.assertEqual(len(self.servers[0].snapshots), 6)
        for row in boundaries:
            self.assertTrue(row['http_timing']['within_client_boundaries'])
            self.assertIn('+00:00', row['client_before']['utc'])
            self.assertLessEqual(row['client_before']['monotonic_seconds'], row['client_after']['monotonic_seconds'])
            self.assertEqual(row['actual_input'], 45056)
            self.assertEqual(row['actual_output'], 256)
        events = [json.loads(line) for line in (self.out / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events[0]['event'], 'runner_start')
        self.assertEqual(events[-1]['event'], 'server_after_shutdown')

    def test_fewer_than_three_repeats_remains_partial(self):
        self.invoke('--perf-repeats', '1')
        self.assertTrue(self.read('exit.json')['partial_performance_matrix'])
        self.assertFalse(self.read('exit.json')['full_five_tier_completed'])

    def test_partial_repeat_count_can_use_fixed_deterministic_reference(self):
        reference = self.root / 'reference.json'
        reference.write_text(json.dumps([{'length': 45056,
            'prompt_sha256': hashlib.sha256(b'prompt-45056').hexdigest(),
            'outputs': [hashlib.sha256(b'ok').hexdigest()] * 3}]))
        self.invoke('--perf-lengths', '45056', '--perf-repeats', '1',
                    '--reference', str(reference))
        self.assertTrue(self.read('exit.json')['partial_performance_matrix'])
        self.assertTrue(self.read('exit.json')['http_output_checks_passed'])

    def test_six_tier_target_remains_257(self):
        self.invoke('--extra-lengths', '261887', '--target-total', '262144', '--max-len', '262144')
        self.assertTrue(self.read('exit.json')['full_offload_matrix_completed'])
        self.assertEqual(self.read('context-261887/responses.json')[0]['actual_output'], 257)

    def test_bad_selection_and_requested_capacity_fail_before_server(self):
        for extra in [('--perf-lengths', '45056,45056'), ('--perf-lengths', ''),
                      ('--perf-lengths', '-1'), ('--perf-repeats', '0'),
                      ('--perf-lengths', '45056', '--max-len', '45100'),
                      ('--extra-lengths', '1024'), ('--host-cache-max-bytes', '100')]:
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.invoke(*extra)
        self.assertFalse(self.servers)

    def test_reduced_effective_capacity_rejects_before_client(self):
        self.effective_length = 65536
        with self.assertRaisesRegex(RuntimeError, 'effective server capacity'):
            self.invoke('--perf-lengths', '45056')
        self.assertFalse(self.clients)
        self.assertFalse(self.read('capacity.json')['matches_requested'])
        self.assertFalse(self.read('exit.json')['http_output_checks_passed'])
        self.assertTrue(self.servers[0].closed)

    def test_failed_client_preserves_response_and_stops_bounded_series(self):
        self.client_rc = 7
        with self.assertRaisesRegex(RuntimeError, 'client/database/request count'):
            self.invoke('--perf-lengths', '45056')
        self.assertEqual(len(self.clients), 1)
        self.assertEqual(len(self.read('context-45056/responses.json')), 1)
        self.assertEqual(self.read('context-45056/run-1/client-exit.json')['returncode'], 7)
        self.assertFalse(self.read('exit.json')['http_output_checks_passed'])

    def test_missing_database_preserves_empty_evidence_and_fails(self):
        self.no_database = True
        with self.assertRaisesRegex(RuntimeError, 'databases=0'):
            self.invoke('--perf-lengths', '45056')
        self.assertEqual(self.read('context-45056/responses.json'), [])

    def test_failed_http_preserves_raw_status(self):
        self.http_success = 0
        with self.assertRaisesRegex(RuntimeError, 'HTTP/timing'):
            self.invoke('--perf-lengths', '45056')
        self.assertEqual(self.read('context-45056/responses.json')[0]['success'], 0)
        self.assertEqual(len(self.clients), 1)

    def test_missing_response_id_rejects_before_output_acceptance(self):
        self.response_id = None
        with self.assertRaisesRegex(RuntimeError, 'response IDs'):
            self.invoke('--perf-lengths', '45056')
        self.assertFalse(self.read('exit.json')['http_output_checks_passed'])

    def test_wrong_output_count_fails(self):
        self.output_delta = -1
        with self.assertRaisesRegex(RuntimeError, 'output length/finish'):
            self.invoke('--perf-lengths', '45056')
        self.assertEqual(len(self.clients), 1)
        self.assertFalse(self.read('exit.json')['http_output_checks_passed'])

    def test_nonfinite_metrics_fail(self):
        self.latency = float('nan')
        with self.assertRaisesRegex(RuntimeError, 'invalid HTTP performance metrics'):
            self.invoke('--perf-lengths', '45056')

    def test_systemd_interface_and_close_preserve_exact_pid(self):
        self.invoke('--perf-lengths', '45056', '--systemd-unit', 'q4t-test.scope',
                    '--host-cache-max-bytes', '17179869184')
        service = self.servers[0]
        self.assertEqual(service.kwargs['memory_max'], 17179869184)
        self.assertTrue(service.closed)
        self.assertTrue(service.terminated)
        self.assertEqual((self.out / 'server.pid').read_text().strip(), '424242')
        isolation = self.read('server-command.json')['isolation']
        self.assertEqual(isolation['swap_max_bytes'], 0)
        self.assertFalse(isolation['is_total_physical_ram_limit'])

    def test_cleanup_failure_preserves_exit_and_rejects_successful_requests(self):
        self.cleanup_error = True
        with self.assertRaisesRegex(RuntimeError, 'synthetic cleanup failure'):
            self.invoke('--perf-lengths', '45056')
        status = self.read('exit.json')
        self.assertFalse(status['http_output_checks_passed'])
        self.assertIn('synthetic cleanup failure', status['cleanup_failure'])

    def test_quality_keeps_single_batched_client(self):
        self.quality = True
        prompts = ['prompt-1024', 'prompt-8192']
        manifest = [{'id': str(i), 'prompt_sha256': hashlib.sha256(p.encode()).hexdigest(),
                     'length': int(p.split('-')[-1]), 'expected': 'ok'} for i, p in enumerate(prompts)]
        (self.fixtures / 'manifest.json').write_text(json.dumps(manifest))
        (self.fixtures / 'requests.jsonl').write_text(''.join(json.dumps({'prompt': p}) + '\n' for p in prompts))
        self.invoke(mode='quality')
        self.assertEqual(len(self.clients), 1)
        self.assertEqual(self.clients[0][self.clients[0].index('--number') + 1], '2')
        self.assertIsNone(self.read('exit.json')['partial_performance_matrix'])
        self.assertTrue(self.read('exit.json')['http_output_checks_passed'])


class EvidenceHelpersTest(unittest.TestCase):
    def test_4096_requires_one_complete_unambiguous_report(self):
        legacy = '[q4t][budget]   => max_len=17664 max_seq=1\n'
        line = ('[q4t][capacity] requested_max_len=17664 requested_max_seq=1 '
                'requested_max_prefill=4096 effective_max_len=17664 effective_max_seq=1 '
                'effective_max_prefill=4096 budget_enabled=1 budget_feasible=true\n')
        self.assertTrue(runner.capacity_evidence(line, 17664, 4096)['matches_requested'])
        for report in ('', line * 2, line.replace('requested_max_prefill=4096', ''),
                       line + '[q4t][capacity] \n',
                       line.replace('budget_enabled=1', 'budget_enabled='),
                       line.replace('budget_enabled=1', 'budget_enabled=0'),
                       line.replace('budget_feasible=true', 'budget_feasible=not_evaluated'),
                       line.replace('effective_max_prefill=4096', 'effective_max_prefill=4_096'),
                       line.replace('budget_enabled=1', 'budget_enabled= budget_enabled=1'),
                       line.replace('requested_max_prefill=4096', 'requested_max_prefill=8192'),
                       line.replace(' effective_max_prefill=', ' effective_max_prefill=8192 effective_max_prefill=')):
            with self.subTest(report=report):
                self.assertFalse(runner.capacity_evidence(legacy + report, 17664, 4096)['matches_requested'])

    def test_capacity_unknown_duplicate_or_reduced_is_not_accepted(self):
        for text in ['', '[q4t][budget]   => max_len=1024 max_seq=1',
                     '[q4t][budget]   => max_len=4096 max_seq=1\n' * 2]:
            self.assertFalse(runner.capacity_evidence(text, 4096)['matches_requested'])
        value = runner.capacity_evidence('[q4t][budget]   => max_len=4096 max_seq=1', 4096)
        self.assertTrue(value['matches_requested'])
        self.assertIsNone(value['effective_max_prefill'])

    def test_http_timestamps_keep_clock_domain_and_unknown_boundary(self):
        a = {'monotonic_seconds': 100., 'unix_seconds': 1000000.}
        b = {'monotonic_seconds': 110., 'unix_seconds': 1000010.}
        value = runner.request_timing(101., 109., a, b)
        self.assertTrue(value['within_client_boundaries'])
        self.assertEqual(value['clock_offset_change_seconds'], 0)
        for start, end in [(0., 109.), (101., None), (109., 101.), (101., float('nan'))]:
            value = runner.request_timing(start, end, a, b)
            self.assertFalse(value['within_client_boundaries'])
            self.assertIsNone(value['start_utc_estimate'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
