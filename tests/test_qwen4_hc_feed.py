"""Guard ordered-channel addressing and independent pilot decisions."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-hc-feed-20270101/verify.py'))


def samples(speed, total):
    return [dict(length=n, prompt_sha256='a' * 64, output_sha256='b' * 64,
                 latency=total, decode_tps=speed, ttft=2. if i == 0 else 1.)
            for n in (1024, 4096) for i in range(3)]


class HcFeed(unittest.TestCase):
    def test_destinations_and_channels(self):
        self.assertEqual(V['schedule'](), (260, 8192))

    def test_address_errors(self):
        for changes in [dict(blocks=64), dict(blocks=66), dict(rounds=31),
                        dict(lead=2), dict(stride=63)]:
            with self.subTest(**changes), self.assertRaises(ValueError):
                V['schedule'](**changes)

    def setUp(self):
        self.before = samples(100., 10.)
        self.after = samples(103., 9.)

    def misses(self):
        return V['COMPACT']['decision'](self.before, self.after)[1]

    def test_median_and_cold_selection(self):
        self.after[0].update(decode_tps=80., ttft=4.)
        self.assertEqual(self.misses(), [])
        self.after[1]['ttft'] = 1.001
        self.after[3]['ttft'] = 2.001
        self.assertEqual(self.misses(), [(1024, 'uncached first token'),
                                         (4096, 'uncached first token')])

    def test_all_totals_and_speed(self):
        self.after[0]['latency'] = 10.
        self.after[1]['latency'] = 10.
        self.after[3]['decode_tps'] = self.after[4]['decode_tps'] = 101.9
        self.after[5]['latency'] = 10.
        self.assertEqual(self.misses(), [(1024, 'first total'), (1024, 'median total'),
                                         (4096, 'decode'), (1024, 'subsequent total'),
                                         (4096, 'subsequent total')])

    def test_changed_completion(self):
        self.after[-1]['output_sha256'] = 'c' * 64
        with self.assertRaises(ValueError):
            self.misses()

    def test_mtp_must_be_off_on_both_sides(self):
        ordinary = V['ordinary']
        lines = V['PRIOR']['OLD']['MODES']
        ordinary(lines, ['serve', '--no-mtp'])
        for args in [[], ['--mtp'], ['--no-mtp', '--mtp'],
                     ['--no-mtp', '--mtp-k', '3'], ['--no-mtp', '--no-mtp']]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                ordinary(lines, ['serve', *args])
        for i in range(2):
            changed = lines.copy()
            changed[i] = changed[i].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                ordinary(changed, ['serve', '--no-mtp'])

    def test_scalar_pair_evidence(self):
        source = 'fma.rn.f32x2 %0, %1, %2, %0;'
        header = 'code for sm_110a\nFunction : Independent\n'
        first = 'FFMA R4, R6, R8, R4 ;\n'
        second = 'FFMA R5, R7, R9, R5 ;\n'
        V['instructions'](source, header + first + second)
        for other in ['', first, second.replace('R7', 'R6')]:
            with self.assertRaises(ValueError):
                V['instructions'](source, header + first + other)
