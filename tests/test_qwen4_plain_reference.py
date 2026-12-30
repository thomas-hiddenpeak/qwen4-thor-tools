"""Standalone client checks. No network, engine checkout, or GPU."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

CLIENT = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'tools/qwen4_plain_reference.py'))


def stream():
    def data(choices, usage=None):
        value = dict(id='chatcmpl-ff33', model=CLIENT['SOURCE']['MODEL'],
                     choices=choices, usage=usage)
        return b'data: ' + json.dumps(value).encode()
    return [
        data([dict(index=0, delta={'reasoning': 'a'})]),
        data([dict(index=0, delta={'content': 'b'})]),
        data([dict(index=0, delta={}, finish_reason='length')]),
        data([], dict(prompt_tokens=1024, completion_tokens=256, total_tokens=1280)),
        b'data: [DONE]',
    ]


class PlainClient(unittest.TestCase):
    def test_counts_each_metric_once_per_label(self):
        lines = [b'vllm:prefix_cache_hits_total{model="a b"} 0',
                 b'vllm:request_success_total{reason="stop"} 0',
                 b'vllm:request_success_total{reason="length"} 1']
        actual = CLIENT['counters'](lines, None)
        self.assertEqual(actual[CLIENT['SUCCESS']], 1)
        for bad in (lines[1:], lines + [b'vllm:prefix_cache_hits_total 1'],
                    lines + [b'vllm:spec_decode_num_drafts_total 2'],
                    lines + [b'vllm:spec_decode_num_draft_tokens_total nan']):
            with self.assertRaises(ValueError):
                CLIENT['counters'](bad, None)

    def test_stream_boundaries(self):
        def parse(lines):
            return CLIENT['stream'](lines, 0, iter(range(1, 10)).__next__)
        row = parse(stream())
        self.assertEqual(row['decode_tps'], 255)
        self.assertEqual(row['elapsed_s'], 6)
        self.assertNotIn('text', row)
        for bad_id in (b'a' * 129, '甲'.encode()):
            with self.assertRaisesRegex(ValueError, 'response ID'):
                parse([x.replace(b'ff33', bad_id) for x in stream()])
        for bad in (b'0', b'false', b'[]'):
            frames = stream()
            frames[1] = frames[1].replace(b'"b"', bad)
            with self.assertRaisesRegex(ValueError, 'invalid output text'):
                parse(frames)
        with self.assertRaisesRegex(ValueError, 'missing DONE'):
            parse(stream()[:-1])
        for i, old, new in [(0, b'ff33', b'ab12'), (2, b'length', b'stop'),
                            (3, b'256', b'255')]:
            lines = stream()
            lines[i] = lines[i].replace(old, new)
            with self.assertRaises(ValueError):
                parse(lines)

    def test_replay_checks_accounting_and_does_not_export_inputs(self):
        source = CLIENT['SOURCE']
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            for length in source['LENGTHS']:
                samples = []
                for i in range(5):
                    ids = [length + i] * length
                    messages = [dict(role='user', content=f'private-{length}-{i}')]
                    body = dict(source['SAMPLING'], messages=messages, add_generation_prompt=True,
                                add_special_tokens=False, ignore_eos=True)
                    samples.append(json.dumps(dict(
                        input_ids=ids, index=i, kind='warmup' if i < 2 else 'measure',
                        request=body, messages=messages, input_ids_sha256=source['fingerprint'](ids),
                        input_tokens=length, output_tokens=256, source_sha256='0'*64,
                        flavor='natural_reading_chat_v1', variant='mtp3_kv6', valid=True,
                        spec_active=True, spec_proposed=3, spec_drafts=1, spec_accepted=1,
                        request_success_delta=1, metrics_pre={CLIENT['HITS']: 0},
                        metrics_post={CLIENT['HITS']: 0}, nonempty_chunks=2,
                        usage=dict(prompt_tokens=length, completion_tokens=256,
                                   total_tokens=length+256),
                        chunks=[dict(elapsed_s=t, text='secret') for t in (1, 2)],
                        client_ttft_ms=1000, e2e_ms=3000, decode_tok_s=255)))
                filename = f'samples_qwen4_mtp3_kv6_qwen4-chat-v1_{length}.jsonl'
                (directory / filename).write_text('\n'.join(samples))
            output = directory / 'out.json'
            for error in ('token', 'busy', 'duplicate', 'usage', None):
                done = []
                def fake(port, path, body, read):
                    if path == '/metrics':
                        return {CLIENT['SUCCESS']: len(done) + (error == 'busy')}
                    _, n, i = body['messages'][0]['content'].split('-')
                    n, i = int(n), int(i)
                    if path == '/tokenize':
                        return dict(count=n, tokens=[n+i+(error == 'token')]*n)
                    done.append(i)
                    return dict(first_s=1, elapsed_s=3, decode_tps=255,
                                request_id=str(0 if error == 'duplicate' else len(done)),
                                prompt_tokens=n+(error == 'usage'))
                with patch.dict(CLIENT['run'].__globals__, request=fake, print=lambda *a, **kw: None):
                    if error:
                        with self.assertRaises(ValueError):
                            CLIENT['run'](directory, output, 5000)
                        self.assertFalse(output.exists())
                    else:
                        CLIENT['run'](directory, output, 5000)
            report = json.loads(output.read_text())
            self.assertEqual(len(report['rows']), 15)
            self.assertNotIn('private', output.read_text())
            self.assertNotIn('secret', output.read_text())
