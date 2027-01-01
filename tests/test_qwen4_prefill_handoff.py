"""Guard the ordinary decode controls and both prefill schedules."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest


V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefill-handoff-20270101/verify.py'))


class PrefillHandoff(unittest.TestCase):
    def test_layout_and_addressing(self):
        V['ranges']()
        for other in (lambda r, k: k, lambda r, k: 1,
                      lambda r, k: k ^ ((r >> 1) & 3) ^ int(r >= 128)):
            with self.subTest(other=other), self.assertRaises(ValueError):
                V['ranges'](other)

    def test_overwrite_and_last_wait(self):
        for depth in (2, 3):
            V['schedule'](depth)
            with self.assertRaises(ValueError):
                V['schedule'](depth, refill=lambda i, d: i % d)
        with self.assertRaises(ValueError):
            V['schedule'](3, empty=False)
        with self.assertRaises(ValueError):
            V['schedule'](3, refill=lambda i, d: (i + 1) % d)

    def test_serving_path(self):
        markers = [f'[gdn-handoff] width={w} slices=64 buffers=3' for w in (8192, 1024, 12288)]
        V['handoff'](markers, 3)
        for trial in (markers[:-1], markers + markers[:1], [markers[1], *markers[1:]]):
            with self.assertRaises(ValueError):
                V['handoff'](trial, 3)
        with self.assertRaises(ValueError):
            V['handoff'](markers, 2)
        for tag in V['SOURCES']:
            self.assertIn('Q4T_STUDY_GDN_PAIR=1', V['stage_command'](tag, '4444'))

    def test_require_original_ordinary_launch_and_effective_mode(self):
        lines = ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                 '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        raw = dict(argv=['q4t', 'serve', '--model-dir', '/weights', '--no-mtp'])
        expected = dict(argv=['$BIN', 'serve', '--model-dir', '$MODEL', '--no-mtp'])
        V['ordinary_launch'](raw, expected, lines, dict(lines=lines))
        for trial in (raw['argv'][:-1], raw['argv'] + ['--mtp'], raw['argv'] + ['--mtp=1']):
            with self.assertRaises(ValueError):
                V['ordinary_launch'](dict(argv=trial), expected, lines, dict(lines=lines))
        with self.assertRaises(ValueError):
            V['ordinary_launch'](raw, expected, lines[:1], dict(lines=lines))

    def test_original_executable_and_per_launch_digest(self):
        engine = Path('/engine')
        name = '/.q4t-work/q4-35b-20261229/build/q4t'
        expected = dict(argv=['$ENGINE' + name])
        raw = dict(argv=[str(engine) + name])
        digest = '1' * 64
        V['original_binary'](engine, raw, expected, digest, digest + '\n')
        for cmd, recorded in [(dict(argv=['/other/q4t']), digest), (raw, '0' * 64),
                              (raw, digest + '\n' + digest)]:
            with self.assertRaises(ValueError):
                V['original_binary'](engine, cmd, expected, digest, recorded)

    def test_report_regressions_without_changing_the_decision(self):
        previous = [dict(length=n, ttft=.5, decode_tps=20., latency=7., actual_input=n,
                         actual_output=256, prompt_sha256='a', output_sha256='b', finish='length')
                    for n in V['TIERS'] for _ in range(3)]
        trial = deepcopy(previous)
        trial[-3].update(ttft=.55, latency=8.)
        trial[-2].update(ttft=.1, latency=7.25)
        row = V['incremental'](previous, trial)[204800]
        self.assertAlmostEqual(row['cold_pct'], 10.)
        self.assertEqual((row['first_ms'], row['median_ms']), (1000., 250.))
        trial[0]['output_sha256'] = 'other'
        with self.assertRaises(ValueError):
            V['incremental'](previous, trial)

    def test_zero_mtp(self):
        counts = {'mtp_workspace=0 ': 1, '[prediction]': 0, '[mtp-accept]': 0}
        ordinary = V['COST']['ordinary']
        ordinary(counts)
        for k in counts:
            with self.subTest(k=k), self.assertRaises(ValueError):
                ordinary({**counts, k: 1 - counts[k]})

    def test_separate_wait_and_repair_code(self):
        records = {}
        for name, syncs, commits in [('warmpair', 2, 3), ('onebar', 1, 2), ('tri35', 1, 4)]:
            stage = records[name] = {}
            waits = ['0x0' if name == 'onebar' else '0x1']
            for w in V['WIDTHS']:
                regs = (112 if w == 12288 else 111) if name == 'tri35' else 113
                size = 50176 if name == 'tri35' else 41984
                stage[f'screen{w}'] = dict(usage=[regs, 0, size, 0], waits=waits,
                                           opcodes=V['opcodes'](syncs, commits, 0, 16))
                stage[f'repair{w}'] = dict(usage=[63, 0, 46096, 0], waits=waits, digest='a',
                                           opcodes=V['opcodes'](5, min(commits, 3), 64, 0))
        V['resources'](records)
        for kernel, field, value in (('screen1024', 'waits', ['0x0']),
                                     ('screen8192', 'usage', [111, 0, 41984, 0]),
                                     ('repair12288', 'digest', 'b')):
            trial = deepcopy(records)
            trial['tri35'][kernel][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                V['resources'](trial)

    def test_empty_tail_per_width(self):
        previous, current = [], []
        widths = ([8192, 4096], [8192, 0], [1024, 0])
        for width, size in zip(widths, (247816, 165384, 21128), strict=True):
            control = [dict(m=n, widths=width) for n in range(1, 16)]
            previous.extend(control)
            current.extend(control)
            current.append(dict(label='empty_tail', m=129, k=2048, widths=width, raw=[0, 0],
                                redo=[0, 0], missed=[0, 0], flags=0, trace=0, batches=0, multi=0,
                                scratch=size, guards=True, groups=[0] * (sum(width) // 64)))
        count = V['cases']('probe-onebar', previous, previous)
        self.assertEqual(V['cases']('probe-tri35', current, previous) - count, 2774016)
        for i, key, value in ((15, 'batches', 1), (31, 'guards', False), (47, 'missed', [1, 0]),
                              (10, 'm', 99)):
            trial = deepcopy(current)
            trial[i][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                V['cases']('probe-tri35', trial, previous)

    def test_independent_cold_increment_and_strict_decode_gates(self):
        strict = [dict(length=n, decode_tps=25., latency=7., ttft=1.)
                  for n in (1024, 4096) for _ in range(3)]
        previous = [dict(row, ttft=.9, latency=6.) for row in strict]
        trial = [dict(row, ttft=.89, decode_tps=25.5, latency=5.) for row in strict]
        self.assertEqual(V['verdict'](strict, previous, trial), [])
        trial[3]['ttft'] = .892
        trial[0]['latency'] = 6.
        for row in trial[4:]:
            row.update(ttft=.15, decode_tps=25.499)
        self.assertEqual(V['verdict'](strict, previous, trial),
                         [(4096, 'decode'), (1024, 'incremental first'),
                          (4096, 'incremental cold')])


if __name__ == '__main__':
    unittest.main()
