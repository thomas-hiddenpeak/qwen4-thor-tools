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
        body = dict(id='chatcmpl-auto-' + 'f' * 32, model=CLIENT['MODEL'], choices=choices, usage=usage)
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
        for change in [dict(source_sha256='private text'), dict(source_sha256='z' * 64),
                       dict(kind='warmup'), dict(input_ids=[3] * 1024),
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
            mode, body, digest = prepare(12345, row, tokenizer)
        self.assertEqual(digest, row['input_ids_sha256'])
        self.assertEqual(mode, 'prompt')
        self.assertNotIn('ignore_eos', body)
        tokenizer.reset_mock()
        with patch.dict(prepare.__globals__, post=Mock(return_value=right)):
            self.assertEqual(prepare(12345, row, tokenizer)[0], 'messages')
        tokenizer.decode.assert_not_called()
        with patch.dict(prepare.__globals__, post=Mock(return_value=wrong)):
            with self.assertRaises(ValueError):
                prepare(12345, row, tokenizer)

    def test_stream_clock(self):
        result = CLIENT['check_stream'](stream(), 0, iter(range(1, 9)).__next__)
        self.assertEqual((result['first_s'], result['last_s'], result['elapsed_s']), (1, 2, 6))
        self.assertEqual(result['decode_tps'], 255)
        self.assertEqual(result['completion_tokens'], 256)
        self.assertNotIn('second_s', result)

    def test_second_frame_excludes_empty_and_terminal_events(self):
        lines = stream()
        empty = lines[1].replace(b'"b"', b'""')
        frames = [lines[0], empty, b': ping', lines[1], *lines[1:]]
        seconds = [10, 11, 12, 13, 21, 22, 23, 24, 25]
        out = CLIENT['check_stream'](frames, 9, iter(seconds).__next__, frames=True)
        self.assertEqual((out['first_s'], out['second_s'], out['first_gap_s'],
                          out['max_gap_s'], out['last_s']), (1, 4, 3, 8, 12))
        self.assertEqual(out['chunks'], 3)
        self.assertEqual(out['decode_tps'], 255 / 11)

    def test_reference_frames_do_not_change_original_metrics(self):
        row = sample()
        row['chunks'].insert(1, dict(text='private', elapsed_s=1.25))
        row['nonempty_chunks'] = 3
        legacy = CLIENT['reference'](row, 1024, 2)
        timed = CLIENT['reference'](row, 1024, 2, frames=True)
        self.assertNotIn('private', json.dumps(timed))
        for key, value in [('second_s', 1.25), ('first_gap_s', .25), ('max_gap_s', 1.75)]:
            self.assertEqual(timed['reference'].pop(key), value)
        self.assertEqual(timed, legacy)

    def test_reject_nontext_interior_frames(self):
        for invalid in [True, 1, {}, ['a']]:
            row = sample()
            row['chunks'].insert(1, dict(text=invalid, elapsed_s=1.5))
            row['nonempty_chunks'] += 1
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'reference chunks'):
                CLIENT['reference'](row, 1024, 2, frames=True)
            lines = stream()
            event = json.loads(lines[1][6:])
            event['choices'][0]['delta']['content'] = invalid
            lines.insert(1, b'data: ' + json.dumps(event).encode())
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'invalid output'):
                CLIENT['check_stream'](lines, 0, iter(range(1, 9)).__next__, frames=True)

    def test_invalid_frame_times_and_multiple_choices(self):
        for times in [[], [1], [1, 3, 2, 4], [1, float('nan'), 2],
                      [1, float('inf')], [0, 2], [True, 2]]:
            with self.subTest(times=times), self.assertRaises(ValueError):
                CLIENT['frame_metrics'](times)
        self.assertEqual(CLIENT['frame_metrics']([1, 1, 2])['first_gap_s'], 0)
        lines = stream()
        row = json.loads(lines[0][6:])
        row['choices'] *= 2
        lines[0] = b'data: ' + json.dumps(row).encode()
        with self.assertRaisesRegex(ValueError, 'multiple choices'):
            CLIENT['check_stream'](lines, 0, iter(range(1, 9)).__next__, frames=True)

    def test_frame_summary_excludes_warmups_and_uses_per_request_gaps(self):
        rows = []
        for length in CLIENT['LENGTHS']:
            for i, pair in enumerate([(1, 99), (2, 99), (1, 11), (10, 13), (12, 12.5)]):
                data = dict(first_s=pair[0], decode_tps=30, elapsed_s=100,
                            **CLIENT['frame_metrics'](pair))
                rows.append(dict(kind='warmup' if i < 2 else 'measure', length=length,
                                 reference=data, q4t=data))
        for side in ('reference', 'q4t'):
            for summary in CLIENT['summary'](rows, side, frames=True).values():
                self.assertEqual(summary['second_s'], 12.5)
                self.assertEqual(summary['first_gap_s'], 3)
                self.assertEqual(summary['max_gap_s'], 3)
            self.assertNotIn('first_gap_s', CLIENT['summary'](rows, side)['1024'])

    def test_truncated_or_ambiguous(self):
        lines = stream()
        for bad in [lines[:-1], lines[:-2] + lines[-1:], lines[:2] + lines[3:],
                    lines[:1] + [lines[1].replace(b'f' * 32, b'1' * 32)] + lines[2:],
                    [line.replace(b'f' * 32, b'private text') for line in lines],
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

    def test_wrong_client_and_equal_length_input(self):
        row = dict(input_sha256='a' * 64, q4t=dict(input_sha256='a' * 64))
        CHECK['check_preflight'](CHECK['CLIENT_SHA'], [row])
        with self.assertRaises(ValueError):
            CHECK['check_preflight']('c' * 64, [row])
        row['q4t']['input_sha256'] = 'b' * 64
        with self.assertRaises(ValueError):
            CHECK['check_preflight'](CHECK['CLIENT_SHA'], [row])

    def test_flash_abort_cannot_become_a_pass(self):
        with self.assertRaisesRegex(ValueError, 'preserved Flash environment abort'):
            CHECK['flash_regression'](dict(status='COMPLETED', nvml_session={}), {}, {})

    def test_release_requires_a_drained_quota(self):
        events = [dict(event=event, status='PASS', plan_sha256='a' * 64, release_unknown=0,
                       count=16, allocated=16, handed_live=16 if event == 'startup_complete' else 0,
                       freed=16 if event == 'finalized' else 0)
                  for event in ('prepared', 'startup_complete', 'finalized')]
        quota = dict(event='server_destroyed', enabled=True, poisoned=False, entries=0,
                     charged_bytes=0, pending_bytes=0, live_bytes=0, unknown_bytes=0,
                     contract_failures=0, backend_failures=0)
        server = dict(reservation=events, quota=quota)
        CHECK['release'](server)
        with self.assertRaisesRegex(ValueError, 'server quota'):
            CHECK['release'](dict(server, quota=dict(quota, unknown_bytes=8)))
        events[-1]['freed'] = 15
        with self.assertRaisesRegex(ValueError, 'server reservation'):
            CHECK['release'](server)


if __name__ == '__main__':
    unittest.main()
