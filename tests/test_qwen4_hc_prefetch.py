"""Exercise prefetch bounds, ordinary HTTP and the original decision rule."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-hc-prefetch-20270101/verify.py'))


class HcPrefetch(unittest.TestCase):
    def test_reject_missing_or_replaced_model_paths(self):
        args = ['q4t', 'serve', '--model-dir', '/models/snapshot']
        self.assertEqual(V['common_directory']([args] * 8), Path(args[3]))
        for trial in ([], [args + ['--model-dir=/other']], [args[:3] + ['$MODEL']],
                      [args[:3] + ['/other']]):
            with self.subTest(trial=trial), self.assertRaises(ValueError):
                V['common_directory']([args] * 7 + trial)

    def test_full_coverage_excludes_gate_and_rejects_bad_span(self):
        self.assertEqual(V['ranges'](), 4 * 1024 * 1024)
        for kwargs in (dict(blocks=65), dict(rounds=31), dict(size=2047), dict(size=2064),
                       dict(width=8193), dict(depth=255)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                V['ranges'](**kwargs)

    def test_machine_code_shape(self):
        def kernel(hint):
            return dict(usage=[53, 0, 11424, 0], instructions=258 + hint, digest='one',
                        opcodes={'FFMA': 256, 'UBLKPF.L2': hint,
                                 'BAR.SYNC.DEFER_BLOCKING': 1, 'STG.E.U16': 1})
        records = {'ordered35': dict(kernel(0), binary=V['STRICT']['PROGRAM'])}
        for tag, (_, _, binary) in V['SOURCES'].items():
            records[tag[6:]] = dict(kernel(1), binary=binary)
        V['resources'](records)
        for key, value in [('digest', 'two'), ('usage', [53, 4, 11424, 0]),
                           ('opcodes', kernel(0)['opcodes'])]:
            changed = deepcopy(records)
            changed['leadup'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                V['resources'](changed)

    @staticmethod
    def timings():
        return [dict(length=n, decode_tps=25., latency=7., ttft=1.)
                for n in (1024, 4096) for _ in range(3)]

    def test_four_k_cold_and_decode_are_independent(self):
        before = self.timings()
        trial = [dict(row, ttft=.95, decode_tps=25.5, latency=6.) for row in before]
        self.assertEqual(V['verdict'](before, trial, V['PAIR']), [])
        trial[3]['ttft'] = .950001
        for r in trial[4:]:
            r.update(ttft=.10, decode_tps=25.4999)
        self.assertEqual(V['verdict'](before, trial, V['PAIR']),
                         [(4096, 'cold'), (4096, 'decode')])
        self.assertEqual(V['verdict'](before, trial, V['PAIR'], True), [])
        self.assertEqual(V['verdict'](before, trial, V['HINT']), [(4096, 'decode')])

    def test_cannot_hide_first_slow_total_or_invalid_measurement(self):
        before = self.timings()
        trial = [dict(row, ttft=.90, decode_tps=27., latency=6.) for row in before]
        trial[0].update(latency=7., ttft=1.2)
        self.assertEqual(V['verdict'](before, trial, V['PAIR']), [(1024, 'first')])
        for invalid in (False, 0, float('inf'), float('nan')):
            trial[0]['latency'] = invalid
            with self.assertRaises(ValueError):
                V['verdict'](before, trial, V['PAIR'])

    def test_neither_hidden_speculation_nor_partial_coverage(self):
        ordinary = {'mtp_workspace=0 ': 1, '[prediction]': 0, '[mtp-accept]': 0}
        V['COST']['ordinary'](ordinary)
        for k in ordinary:
            with self.assertRaises(ValueError):
                V['COST']['ordinary'](dict(ordinary, **{k: 1 - ordinary[k]}))
        lines = ['[hc-up-check] rows=4074 diff=0 nonfinite=0'] * 80
        self.assertEqual(V['hc_audit'](lines), 2669936640)
        for incomplete in (lines[:-1], lines[:-1] + [lines[0].replace('diff=0', 'diff=1')]):
            with self.assertRaises(ValueError):
                V['hc_audit'](incomplete)

    def test_quota_line_and_final_counters(self):
        counters = ('charged_bytes', 'live_bytes', 'pending_bytes', 'unknown_bytes',
                    'entries', 'byte_rejections', 'entry_rejections', 'stream_rejections',
                    'contract_failures', 'backend_failures')
        q = dict.fromkeys(counters, 0)
        q.update(enabled=True, poisoned=False, event='server_destroyed')
        prefix = '[q4t][cuda-quota] '
        V['clean_exit'](q, prefix + json.dumps(q))
        with self.assertRaises(ValueError):
            V['clean_exit'](q, prefix + json.dumps(dict(q, live_bytes=1)))
        for key in counters + ('poisoned',):
            bad = dict(q, **{key: True if key == 'poisoned' else 1})
            with self.subTest(key=key), self.assertRaises(ValueError):
                V['clean_exit'](bad, prefix + json.dumps(bad))

    def test_only_newline_was_corrected(self):
        bad = rb'assert True\nmarkers=[]'
        good = b'assert True\nmarkers=[]'
        V['correction'](bad, good)
        for old, new in [(good, good), (bad, good + b' or True'),
                         (bad, good.replace(b'True', b'False'))]:
            with self.assertRaises(ValueError):
                V['correction'](old, new)
