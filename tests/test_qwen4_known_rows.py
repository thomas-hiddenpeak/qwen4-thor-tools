"""Check prompt chunk boundaries and the unchanged stop conditions."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-known-rows-20270101/verify.py'))


def samples(speed=100., latency=10.):
    return [dict(length=length, prompt_sha256='a' * 64, output_sha256='b' * 64,
                 decode_tps=speed, latency=latency, ttft=3. if i == 0 else 1.)
            for length in (1024, 4096) for i in range(3)]


class KnownRows(unittest.TestCase):
    def test_prompt_edges(self):
        for n in (1, 2, 127, 128, 129, 1006, 4074, 4095, 4096):
            V['check_rows'](n, V['schedule'](n))
        with self.assertRaises(ValueError):
            V['check_rows'](0, [])

    def test_no_reads_after_the_chunk(self):
        for n in (1, 128, 4096):
            rows = V['schedule'](n)
            rows[-1] = (*rows[-1][:-1], n)
            with self.assertRaisesRegex(ValueError, 'prompt boundary'):
                V['check_rows'](n, rows)

    def test_independent_operands_and_state(self):
        for t in (0, 1, 127):
            for arg in range(4):
                rows = V['schedule'](128)
                bad = list(rows[t])
                bad[arg] += 1
                rows[t] = tuple(bad)
                with self.assertRaises(ValueError):
                    V['check_rows'](128, rows)

    def test_no_rounding_or_excluding_slow_responses(self):
        a, b = samples(), samples(102., 9.)
        decide = V['COMPACT']['decision']
        self.assertFalse(decide(a, b)[1])
        b[1]['ttft'] += .000065
        b[3]['ttft'] += .000001
        b[4]['latency'] = 10.
        self.assertEqual(decide(a, b)[1], [(1024, 'uncached first token'),
                                           (4096, 'uncached first token'),
                                           (4096, 'subsequent total')])

    def test_real_decode_gain_required_in_both_tiers(self):
        self.assertEqual(V['COMPACT']['decision'](samples(), samples(101.9999, 9.))[1],
                         [(1024, 'decode'), (4096, 'decode')])

    def test_raw_indices_must_join_committed_pages(self):
        row = dict(response_id='id', length=204800, actual_input=204789, cache=[
            dict(event='save', layout='target', source='shared', prefix=204788,
                 error='none', disk_bytes=4916412416, ms=13.)])
        line = ('[prefix-kv] request=id prefix=204788 ready=200704 blocks=550 '
                'early_bytes=4613734400 tail_bytes=302678016 early_ms=12.000 '
                'tail_ms=1.000 saved=1')
        check = V['check_early_write']
        self.assertEqual(check([line], [row] * 3, 'performance')[:2],
                         (4613734400, 302678016))
        for bad in [line.replace('200704', '204800'), line.replace('id ', 'other '),
                    line.replace('1.000', '1.500'),
                    line.replace('550', '490').replace('4613734400', '4110417920')
                    .replace('302678016', '805994496')]:
            with self.assertRaises(ValueError):
                check([bad], [row] * 3, 'performance')

    def test_44k_and_warm_completion_guards(self):
        def matrix(speed, latency):
            return [dict(length=n, prompt_sha256='a' * 64, output_sha256='b' * 64,
                         decode_tps=speed, latency=latency, ttft=1.,
                         cache=[dict(event='save', prefix=45049, ms=1911.2056)])
                    for n in V['TIERS'] for _ in range(3)]

        a, b = matrix(100., 10.), matrix(102., 9.)
        decide = V['PRIOR']['decide']
        self.assertFalse(decide(a, b, V['TIERS'])[1])
        b[9]['cache'][0]['ms'] += .0001
        b[-1]['latency'] = 10.
        self.assertEqual(decide(a, b, V['TIERS'])[1], [(45056, '44K prefix save'),
                                                       (204800, 'subsequent total')])
