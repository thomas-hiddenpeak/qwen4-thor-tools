"""Regression guards for two cold controls in the same 35B study."""

from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-projection-store-20261231/verify.py'))


class PairedCold(unittest.TestCase):
    def test_neither_control_can_clear_the_other(self):
        def compare(parent, child, tiers):
            self.assertEqual(tiers, [45056])
            return {'misses': [] if child < parent else [[45056, 'first total']]}

        with patch.dict(V['comparison'].__globals__, judge=compare):
            for a, b, labels in [(8, 11, ['historical']), (11, 9, ['paired']),
                                 (10, 10, ['historical', 'paired']), (11, 11, [])]:
                result, failures = V['comparison'](a, b, 10)
                self.assertEqual(list(result), ['historical', 'paired'])
                self.assertEqual(list(failures), labels)

    def test_sequential_lease_and_request_boundaries(self):
        def server(begin, end):
            return (dict(begin=begin, end=end),
                    [dict(timing=dict(start_monotonic_seconds=begin + 1,
                                      end_monotonic_seconds=end - 1))])
        window = [dict(monotonic=t) for t in (10, 30)]
        check, a, b = V['boundaries'], server(11, 19), server(21, 29)
        check(window, [a, b])
        for records in ([b, a], [a, server(18, 26)], [a, server(21, 31)],
                        [server(9, 19), b], [server(17, 18), b]):
            with self.assertRaises(ValueError):
                check(window, records)

    def test_distinct_replies_across_baselines(self):
        def row(name):
            return dict(response_id=name, ttft=1., cache=[dict(ms=2.)])
        ids = set()
        for prefix in ['A', 'B', 'C']:
            V['record_ids']([row(prefix + str(i)) for i in range(3)], ids, 3)
        for duplicate in ['A0', 'B1', 'C2', 'D2']:
            with self.assertRaises(ValueError):
                V['record_ids']([row(duplicate), row('D1'), row('D2')], ids, 3)

    def test_full_control_ids_and_cache_times(self):
        def row(name, ms=1.25):
            return dict(response_id=name, ttft=1., cache=[dict(ms=ms)])

        check = V['paired_ids']
        previous = set()
        check([row('p1')], [row('c1')], previous, 1)
        self.assertEqual(previous, {'p1', 'c1'})
        for p, c in [('p1', 'c2'), ('p2', 'p1'), ('c1', 'c2'), ('p2', 'p2')]:
            with self.assertRaisesRegex(ValueError, 'reused response'):
                check([row(p)], [row(c)], previous.copy(), 1)
        for invalid in (True, False, float('nan'), float('inf'), -1., 1000.):
            with self.assertRaisesRegex(ValueError, 'cache time'):
                check([row('p2', invalid)], [row('c2')], previous.copy(), 1)

    def test_early_stop(self):
        check = V['CHECK']
        env = V['pilots'].__globals__
        raw = dict.fromkeys([*V['PAIR'], 'pilot-outpack'])
        for name in ['historical', 'paired']:
            with patch.object(check, 'scope'), patch.object(check, 'control'), \
                    patch.dict(env, RAW=raw, paired=lambda *_: ({name: ['stop']}, 1)):
                with self.assertRaisesRegex(ValueError, 'continued after stop'):
                    V['pilots']()

    def test_inner_command(self):
        tag = 'cold-storecontrol'
        program = V['ROOT'] + '/balance-program/q4t'
        command = V['TILES']['pilot_command'](tag)[4:] + ['11012']
        command[command.index('--binary') + 1] = program
        data = {'server': {'argv': [program, 'serve', '-m', 'weights', '--port', '11012']}}

        def check(cmd):
            V['invocation'](tag, program, '11012', data, data, dict(command=cmd))

        check(command)
        for attribute in ['--binary', '--reference', '--output', '--perf-lengths', '--port']:
            wrong = command.copy()
            wrong[wrong.index(attribute) + 1] = 'wrong'
            with self.assertRaises(ValueError):
                check(wrong)

    def test_numeric_pid_windows(self):
        events = [dict(monotonic=t) for t in [1., 8.]]
        samples = [dict(monotonic=t, pids=pids, device_count=1) for t, pids in
                   [(1.5, []), (3., [12]), (6., [42]), (7.9, [])]]

        def run(scan=12, capture=42, start=5.):
            V['numeric_processes'](events, samples, [dict(pid=scan, begin=2., end=4.),
                                                    dict(pid=capture, begin=start, end=7.)])
        run()
        for args in [(42, 12), (12, 12), (12, 42, 3.), (12, 42, 6.5)]:
            with self.assertRaises(ValueError):
                run(*args)

        samples[1]['pids'] = []
        with self.assertRaisesRegex(ValueError, 'GPU ownership'):
            run()

    def test_preserved_save_budget(self):
        def rows(ms):
            return [dict(length=45056, cache=[dict(event='save', prefix=45049, ms=ms)])]

        def compare(*args):
            return dict(misses=[[204800, 'first total']])

        five = V['five']
        with patch.dict(five.__globals__, judge=compare):
            for ms, extra in [(1911.2056, []), (1911.206, [[45056, '44K prefix save']])]:
                got = five(rows(1906.247), rows(ms), rows(2389.007))
                self.assertEqual(got['misses'], [[204800, 'first total'], *extra])
            with self.assertRaisesRegex(ValueError, 'save references'):
                five(rows(1906.248), rows(1111), rows(2389.007))

    def test_same_candidate_save_partition(self):
        def row(name, ttft, save):
            return dict(length=4096, actual_input=4075, actual_output=256, prompt_sha256='p',
                        output_sha256='y', response_id=name, ttft=ttft,
                        cache=[dict(event='restore', prefix=0),
                               dict(event='save', prefix=4074, ms=save)])

        a, b = row('a', 4., 120.), row('b', 4.5, 720.)
        self.assertEqual(V['save_delta']([a], [b], 4096), (500., 600., -100.))
        for k, value in [('response_id', 'a'), ('prompt_sha256', 'q'), ('output_sha256', 'z')]:
            with self.assertRaisesRegex(ValueError, 'unmatched pilot'):
                V['save_delta']([a], [dict(b, **{k: value})], 4096)

    def test_correct_uncached_measurement(self):
        ns = [1024, 4096, 45056, 204800]
        before = [dict(length=n, ttft=10.) for n in ns for _ in range(3)]
        after = [dict(row, ttft=t) for row, t in zip(
            before, [11., 9., 9.99, 10., 1., 1., 9.89, 1., 1., 9.91, 1., 1.], strict=True)]

        def compare(a, b, tiers):
            self.assertEqual(tiers, ns)
            return dict(changes={n: dict(decode_gain=g)
                                 for n, g in zip(ns, [.05, .0499, .02, .02], strict=True)},
                        misses=[])

        with patch.dict(V['CHECK'].RULES, decode_decision=compare):
            got = V['judge'](before, after, ns)
            self.assertEqual(got['misses'], [[4096, 'short decode'],
                                             [4096, 'uncached first token'],
                                             [204800, 'uncached first token']])


if __name__ == '__main__':
    unittest.main()
