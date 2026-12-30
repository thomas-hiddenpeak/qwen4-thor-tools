"""Check the non-speculative decision, including both rejected pilots."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-staging-20261230/verify.py'))
sample = runpy.run_path(str(ROOT / 'tests/test_qwen4_quad.py'))['rows']


def series(first, seconds):
    observations = sample(first)
    for row in observations:
        row['latency'] = row['ttft'] + seconds
        row['decode_tps'] = 255 / seconds
        t = row['timing']
        t['end_monotonic_seconds'] = t['start_monotonic_seconds'] + row['latency']
    return observations


class Staging(unittest.TestCase):
    def test_no_speculation_and_no_warmup_bias(self):
        refs, rows, by_tier = [], [], {}
        for tier in [1024, 4096, 16384]:
            for i in range(5):
                identity = dict(length=tier, index=i, kind='warmup' if i < 2 else 'measure',
                                input_sha256=str((tier, i)), source_sha256='s')
                refs.append(identity)
                first = 3. if i < 2 else 1.
                result = dict(first_s=first, last_s=first+10., elapsed_s=first+11.,
                              decode_tps=25.5, prompt_tokens=tier, completion_tokens=256,
                              finish='length', chunks=120, output_sha256='b'*64,
                              request_id='chatcmpl-' + str(len(rows)))
                pre = {'vllm:request_success_total': len(rows), 'vllm:prefix_cache_hits_total': 0}
                post = dict(pre)
                post['vllm:request_success_total'] += 1
                rows.append(dict(identity, plain=result, before=pre, after=post))
            by_tier[str(tier)] = dict(first_s=1., decode_tps=25.5, elapsed_s=12.)
        parent = dict(files={}, rows=refs, q4t=by_tier)
        data = dict(files={}, rows=rows, plain=deepcopy(by_tier))
        self.assertTrue(V['plain_summary'](data, parent)[1024]['first_s'])
        by_tier['4096'] = dict(first_s=.5, decode_tps=20., elapsed_s=13.25)
        by_tier['16384'] = dict(first_s=1.5, decode_tps=30., elapsed_s=10.)
        targets = V['plain_summary'](data, parent)
        self.assertEqual(targets[4096], dict(first_s=True, decode_tps=False, elapsed_s=False))
        self.assertEqual(targets[16384], dict(first_s=False, decode_tps=True, elapsed_s=True))
        for name in ('vllm:prefix_cache_hits_total', 'vllm:spec_decode_num_drafts_total',
                     'vllm:request_success_total'):
            bad = deepcopy(data)
            bad['rows'][3]['after'][name] = 1
            with self.assertRaises(ValueError):
                V['plain_summary'](bad, parent)
        data['plain']['4096']['first_s'] = 3.
        with self.assertRaises(ValueError):
            V['plain_summary'](data, parent)

    def test_separate_pilots_and_strict_first_request(self):
        before, fixed = series(1, 10), series(.951, 10)
        slots, stage = series(.99, 9.6), series(.94, 9.6)
        stage[0] = series(.951, 9.6)[0]
        args = [before[:3], fixed[:3], before[:6], slots[:6], stage[:6]]
        self.assertAlmostEqual(V['decisions'](*args)[0], .049)
        for i, changed in [(1, series(.949, 10)[:3]),
                           (3, series(.99, 9.9)[:6]),
                           (4, series(.94, 9.6)[:6])]:
            trial = deepcopy(args)
            trial[i] = changed
            with self.assertRaises(ValueError):
                V['decisions'](*trial)

    def test_first_regression_cannot_be_averaged_away(self):
        before, after = series(1, 10), series(.98, 9.7)
        after[0] = series(1.001, 9.7)[0]
        delta, missed = V['compare_tiers'](before, after)
        self.assertEqual(missed, [1024])
        self.assertTrue(all(d > .02 for d in delta.values()))
        trial = deepcopy(after)
        trial[9:11] = series(.99, 9.9)[9:11]
        with self.assertRaises(ValueError):
            V['compare_tiers'](before, trial)
        for index, changed in [(5, dict(after[5], output_sha256='4'*64)),
                               (8, dict(after[8], cache=[]))]:
            trial = deepcopy(after)
            trial[index] = changed
            with self.assertRaises(ValueError):
                V['compare_tiers'](before, trial)

    def test_numeric_identity_and_strict_limit(self):
        values = dict(capture=['ordered_projection=pass cases=14',
                               'expert_decode=pass layers=3 lanes=6144',
                               'layers=40 slots=2 first=11751 second=13 decode_equal=1'],
                      comparison={'logits_l2': .14, 'decode_l2': .15},
                      captures={str(i): 'f' * 64 for i in range(45)})
        qsa = dict(binary='8176fed2d149fe27db628a7bd40fc40c4419dd5a19dafa11bef189d7d4c71d9f',
                   result='35B QSA passed 3 seeds, 25 lengths, single and paired slots')
        current = dict(values, binary='5862fa21807e4d38f3363b2b937797f0139d0e1b1a3411599803868e4900a0bd')
        parent = dict(values, binary=V['QUAD']['CAPTURE'])
        V['numeric'](current, qsa, parent)
        with self.assertRaises(ValueError):
            V['numeric'](current, dict(qsa, result='success'), parent)
        with self.assertRaises(ValueError):
            V['numeric'](dict(current, captures={}), qsa, parent)
        values['comparison']['decode_l2'] = .15001
        with self.assertRaises(ValueError):
            V['numeric'](current, qsa, parent)
