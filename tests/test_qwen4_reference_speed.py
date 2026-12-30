"""Reject mismatched workload, cache, SSE, and measurement conditions."""
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
CLIENT = runpy.run_path(str(ROOT / 'tools/qwen4_reference_speed.py'))
CHECK = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-speed-20261230/verify.py'))


def sample():
    messages = [{'role': 'user', 'content': 'test'}]
    req = dict(CLIENT['SAMPLING'], add_generation_prompt=True, add_special_tokens=False,
               ignore_eos=True, messages=messages)
    usage = dict(prompt_tokens=1024, completion_tokens=256, total_tokens=1280)
    return dict(input_ids=[7] * 1024, request=req, messages=messages, kind='measure', index=2,
                variant='mtp3_kv6', flavor='natural_reading_chat_v1', valid=True,
                spec_active=True, spec_accepted=2, spec_proposed=6, spec_drafts=2,
                request_success_delta=1, metrics_pre={'vllm:prefix_cache_hits_total': 2},
                metrics_post={'vllm:prefix_cache_hits_total': 2}, usage=usage, input_tokens=1024,
                input_ids_sha256=CLIENT['fingerprint']([7] * 1024), source_sha256='1' * 64,
                output_tokens=256, nonempty_chunks=2, e2e_ms=4000, client_ttft_ms=1000,
                decode_tok_s=127.5, chunks=[dict(text='a', elapsed_s=1), dict(text='b', elapsed_s=3)])


def stream():
    def line(choices, usage=None):
        body = dict(id='chatcmpl-t', model=CLIENT['MODEL'], choices=choices, usage=usage)
        return b'data: ' + json.dumps(body).encode()
    return [line([dict(index=0, delta={'reasoning_content': 'a'})]),
            line([dict(index=0, delta={'content': 'b'})]),
            line([dict(index=0, delta={}, finish_reason='length')]),
            line([], sample()['usage']), b'data: [DONE]']


class ReferenceSpeed(unittest.TestCase):
    def test_reference_is_sanitized(self):
        row = CLIENT['reference'](sample(), 1024, 2)
        self.assertEqual(row['reference']['decode_tps'], 127.5)
        self.assertFalse({'input_ids', 'request', 'messages', 'chunks'} & row.keys())
        self.assertNotIn('test', json.dumps(row))

    def test_reject_reference_drift(self):
        for change in [dict(kind='warmup'), dict(input_ids=[3] * 1024),
                       dict(spec_proposed=3), dict(valid=False), dict(output_tokens=255),
                       dict(client_ttft_ms=990), dict(decode_tok_s=128), dict(e2e_ms=2000),
                       dict(metrics_post={'vllm:prefix_cache_hits_total': 3})]:
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                CLIENT['reference'](dict(sample(), **change), 1024, 2)

    def test_preflight_requires_ids(self):
        prepare = CLIENT['prepare']
        tokenizer = Mock()
        tokenizer.decode.return_value = 'text'
        row = sample()
        tokenizer.encode.return_value.ids = row['input_ids']
        wrong = dict(model=CLIENT['MODEL'], token_ids=[6] * 1024)
        right = dict(model=CLIENT['MODEL'], token_ids=row['input_ids'])
        with patch.dict(prepare.__globals__, post=Mock(side_effect=[wrong, right])):
            mode, body = prepare(12345, row, tokenizer)
        self.assertEqual(mode, 'prompt')
        self.assertNotIn('ignore_eos', body)
        with patch.dict(prepare.__globals__, post=Mock(return_value=wrong)):
            with self.assertRaises(ValueError):
                prepare(12345, row, tokenizer)

    def test_stream_clock(self):
        result = CLIENT['check_stream'](stream(), 0, iter(range(1, 9)).__next__)
        self.assertEqual((result['first_s'], result['last_s'], result['elapsed_s']), (1, 2, 6))
        self.assertEqual(result['decode_tps'], 255)
        self.assertEqual(result['completion_tokens'], 256)

    def test_truncated_or_ambiguous(self):
        lines = stream()
        for bad in [lines[:-1], lines[:-2] + lines[-1:], lines[:2] + lines[3:],
                    lines[:1] + [lines[1].replace(b'chatcmpl-t', b'other')] + lines[2:],
                    lines[:2] + [lines[2].replace(b'length', b'stop')] + lines[3:],
                    lines[:3] + [lines[3].replace(b'256', b'255')] + lines[4:],
                    lines[:4] + lines[3:]]:
            with self.assertRaises(ValueError):
                CLIENT['check_stream'](bad, 0, iter(range(1, 12)).__next__)

    def test_wrong_scope(self):
        with self.assertRaises(ValueError):
            CHECK['reference_report'](dict(rows=[dict(length=1024, kind='measure', index=2)]))
        for t in [(1, 1, 1), (0, 1, 2), (1, 2, 1), (1, 2, float('inf'))]:
            with self.assertRaises(ValueError):
                CLIENT['timing'](*t)


if __name__ == '__main__':
    unittest.main()
