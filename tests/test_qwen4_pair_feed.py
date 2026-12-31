"""Keep diagnostic evidence separate from ordinary timed inference."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-pair-feed-20270101/verify.py'))


def report():
    for i in range(40):
        if i % 4 == 3:
            continue
        for width, flag in ((8192, 6 if i == 30 else 4), (4096, 0)):
            yield (f'[gdn-pair-check] layer={i} rows=4074 cols={width} '
                   'selected=100 diff=0 selected_diff=0 nonfinite=0 first=-1 '
                   f'witness={flag}')


class PairFeed(unittest.TestCase):
    def test_every_projection(self):
        total, counts, diff, bad, spot = V['verify_audit'](list(report()))
        self.assertEqual((total, counts), (1501839360, {8192: 3000, 4096: 3000}))
        self.assertEqual((diff, bad, spot), (0, 0, 6))

    def test_missing_duplicate_or_reordered(self):
        base = list(report())
        for rows in (base[1:], base + base[:1], base[:2] + base[:-2],
                     [base[1], base[0]] + base[2:]):
            with self.assertRaises(ValueError):
                V['verify_audit'](rows)

    def test_evidence_corruption(self):
        for token, other in [
                ('4074', '4073'), ('cols=8192', 'cols=4096'), ('100', '0'),
                ('100', str(4074 * 8192 + 1)), ('selected_diff=0', 'selected_diff=1'),
                ('nonfinite=0', 'nonfinite=1'), ('first=-1', 'first=2'),
                ('witness=6', 'witness=4'), ('witness=4', 'witness=8'),
                ('witness=0', 'witness=6'), ('witness=6', 'witness=7'),
                ('witness=0', 'witness=0 extra')]:
            with self.subTest(other=other), self.assertRaises(ValueError):
                V['verify_audit']([s.replace(token, other) for s in report()])

    def test_one_difference_is_a_failure(self):
        for marked in (0, 1):
            rows = list(report())
            rows[0] = (rows[0].replace(' diff=0', ' diff=1')
                       .replace('first=-1', 'first=500')
                       .replace('selected_diff=0', f'selected_diff={marked}'))
            self.assertEqual(V['audit_rows'](rows)[2], 1)
            with self.assertRaisesRegex(ValueError, 'strict comparison'):
                V['verify_audit'](rows)

    def test_marker_and_diagnostic_must_match(self):
        for audit in ([], list(report())):
            meta = dict(study=[V['STUDY']], audit=audit)
            V['check_study'](meta, bool(audit))
            with self.assertRaises(ValueError):
                V['check_study'](meta, not audit)
            for marker in ([], ['other'], meta['study'] * 2):
                with self.assertRaises(ValueError):
                    V['check_study'](dict(meta, study=marker), bool(audit))

    def test_fragment_identity(self):
        row = dict(length=1024, prompt_sha256='1' * 64, output_sha256='2' * 64,
                   response_id='r1', finish=['length'], actual_output=256)
        records = [('a', [row]), ('b', [dict(row, response_id='r2')])]
        first = 'a 0 1024 r1 ' + '2' * 64 + ' 256 ' + '3' * 64
        second = 'b 0 1024 r2 ' + '2' * 64 + ' 256 ' + '3' * 64
        V['check_fragments']([first, second], records)
        for bad in ([first], [first, first], [first, second[:-1] + '4'],
                    [first, second.replace('256', '255')]):
            with self.assertRaises(ValueError):
                V['check_fragments'](bad, records)

    def test_ordinary_weight_budget(self):
        total = V['weight_bytes'](68565)
        self.assertEqual(total, 5106565120 - 1509949440 + 1153034880
                         - 1017118720 + 786929152)
        self.assertEqual(V['weight_bytes'](68566) - total, 128)
        for tails in (-1, 30 * (4096 + 2048) + 1):
            with self.assertRaises(ValueError):
                V['weight_bytes'](tails)

    def test_separate_diagnostic(self):
        for name in ('PILOT', 'AUDIT', 'NUMERIC', 'MATRIX'):
            cmd = V['expected_command'](V[name], '8123')
            flags = [s for s in cmd if s.startswith('Q4T_')]
            value = 'check' if name == 'AUDIT' else '1'
            self.assertEqual(flags, ['Q4T_STUDY_GDN_PAIR=' + value])
            self.assertEqual(cmd[-2:], ['--port', '8123'])
        args = V['expected_command'](V['AUDIT'], '8123')
        self.assertEqual(args[args.index('--perf-lengths') + 1], '4096')
        self.assertEqual(args[args.index('--perf-repeats') + 1], '1')

    def test_cold_and_decode_guards(self):
        def rows():
            return [dict(length=n, prompt_sha256='a' * 64, output_sha256='b' * 64,
                         ttft=10., decode_tps=100., latency=20.)
                    for n in (1024, 4096) for _ in range(3)]
        before, after = rows(), rows()
        for row in after:
            row.update(ttft=9.5, decode_tps=102., latency=19.)
        self.assertFalse(V['pilot_decision'](before, after)[1])
        after[3]['ttft'] += .001
        after[1]['decode_tps'] = after[2]['decode_tps'] = 101.99
        after[-1]['latency'] = 20.
        self.assertCountEqual(V['pilot_decision'](before, after)[1],
                              [(1024, 'decode'), (4096, 'cold reduction'),
                               (4096, 'subsequent total')])

    def test_faster_decode_cannot_cancel_a_cold_miss(self):
        def sample(ttft, tps):
            return dict(length=4096, prompt_sha256='a' * 64, output_sha256='b' * 64,
                        ttft=ttft, decode_tps=tps, latency=ttft + 255 / tps)

        before = [sample(t, 36.) for t in (3.68, .25, .24)]
        after = [sample(t, 37.) for t in (4.91, .26, .25)]
        _, misses = V['PRIOR']['decide'](before, after, [4096])
        self.assertEqual(misses, [(4096, 'uncached first token'), (4096, 'first total')])

    def test_reject_speculation(self):
        modes = V['PRIOR']['OLD']['MODES']
        for args, lines in [
                ([], modes), (['--no-mtp', '--mtp'], modes),
                (['--no-mtp'], modes[:1]),
                (['--no-mtp'], [modes[0], modes[1].replace('mtp=0', 'mtp=1')])]:
            with self.subTest(args=args, lines=lines), self.assertRaisesRegex(
                    ValueError, 'speculation'):
                V['check_model']({'server': {'argv': args}}, {'lines': lines}, 0)
