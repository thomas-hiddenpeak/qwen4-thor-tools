"""Reject shifts, missing outputs, state and ordinary-inference regressions."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-conv-window-20270101/verify.py'))


class ConvWindow(unittest.TestCase):
    def test_tail_and_state(self):
        for n in (128, 129, 130, 131, 132, 133, 134, 135, 136, 4075, 8192):
            self.assertEqual(V['windows'](n), (n - 3, n - 2, n - 1))

    def test_chunk_split(self):
        for n in (257, 4075, 8192):
            left, right = V['windows'](129), V['windows'](n - 129)
            self.assertEqual(left, (126, 127, 128))
            self.assertEqual(tuple(t + 129 for t in right), V['windows'](n))

    def test_invalid_schedule(self):
        for changes in [{'history': 2}, {'history': 4}, {'tile': 7},
                        {'step': 7}, {'step': 9}, {'step': 0}]:
            with self.subTest(**changes), self.assertRaises(ValueError):
                V['windows'](129, **changes)
        for n in [0, 127, 8193]:
            with self.assertRaises(ValueError):
                V['windows'](n)

    def test_reject_speculation(self):
        modes = V['PRIOR']['OLD']['MODES']
        for args, lines in [
                ([], modes), (['--no-mtp', '--mtp'], modes),
                (['--no-mtp'], modes[:1]),
                (['--no-mtp'], [modes[0], modes[1].replace('mtp=0', 'mtp=1')])]:
            with self.subTest(args=args, lines=lines), self.assertRaisesRegex(
                    ValueError, 'speculation'):
                V['check_model']({'server': {'argv': args}}, {'lines': lines}, 0)

    def test_only_plain_measurements_can_set_the_target(self):
        def timing(first, decode, elapsed):
            return dict(first_s=first, decode_tps=decode, elapsed_s=elapsed)

        old, new = timing(2, 26, 12), timing(1, 30, 10)
        legacy, plain = timing(3, 40, 11), timing(0.5, 29, 9.5)

        def samples(own):
            return dict(rows=[
                dict(length=n, kind='warmup' if i < 2 else 'measure',
                     q4t=own, reference=legacy, plain=plain)
                for n in (1024, 4096, 16384) for i in range(5)])

        compare = V['READ']['PARENT']['ordinary_comparison']
        source = samples(old)
        result = compare(samples(old), samples(new), source)
        for length in ('1024', '4096', '16384'):
            self.assertEqual(result[length], dict(
                previous_q4t=old, candidate_q4t=new, vllm_without_speculation=plain,
                meets_reference=dict(first_s=False, decode_tps=True, elapsed_s=False)))
        source['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'ordinary sample count'):
            compare(samples(old), samples(new), source)

    def test_reject_reference_drafts_and_prefix_hits(self):
        check = V['READ']['STAGING']['check_counters']
        counters = {'vllm:request_success_total': 3, 'vllm:prefix_cache_hits_total': 0}
        check(counters, 3)
        for changed in [{'vllm:spec_decode_num_drafts_total': 1},
                        {'vllm:spec_decode_num_accepted_tokens_total': 1},
                        {'vllm:prefix_cache_hits_total': 1},
                        {'vllm:request_success_total': 4}]:
            with self.subTest(changed=changed), self.assertRaisesRegex(
                    ValueError, 'speculative draft'):
                check(counters | changed, 3)
