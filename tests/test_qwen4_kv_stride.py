"""Regression checks for immutable KV blocks and ordinary client gates."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-kv-stride-20261231/verify.py'))


class StagedKv(unittest.TestCase):
    line = ('[prefix-kv] request=one prefix=204788 ready=196608 blocks=480 '
            'early_bytes=4026531840 tail_bytes=889880576 early_ms=12181.995 '
            'tail_ms=1268.782 saved=1')

    def setUp(self):
        self.event = dict(event='save', prefix=204788, source='shared', error='none',
                          layout='target', ms=13450.777, disk_bytes=4916416512)
        self.row = dict(actual_input=204789, response_id='one', cache=[self.event])

    def test_prior_measurements_cannot_be_replaced(self):
        from hashlib import sha256
        from unittest.mock import patch

        check = V['check_references']
        expected = {
            'qwen4-35b-prefix-burst-20261231/natural.json',
            'qwen4-35b-staging-20261230/plain-server.json',
            'qwen4-35b-staging-20261230/plain-lease.json',
            'qwen4-35b-staging-20261230/plain.json',
            'qwen4-35b-quad-20261230/natural.json',
            'qwen4-35b-perf-20261229/quality.json',
        }
        pins = V['REFERENCE_PINS']
        self.assertEqual(set(pins), expected)
        control = b'{"4096":{"decode_tps":29.954}}'
        slower = b'{"4096":{"decode_tps":14.977}}'
        with patch.dict(pins, dict.fromkeys(expected, sha256(control).hexdigest())):
            check(lambda name: control)
            for key in expected:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check(lambda name: slower if name == key else control)

    def test_readback_fix_scope(self):
        from hashlib import sha256
        from unittest.mock import patch

        check = V['check_readback']
        paths = ['src/server/chat_generation.cpp', 'src/server/prefix_readback.h']
        content = {p: p.encode() for p in paths}
        pins = V['READBACK']
        self.assertEqual(sorted(pins), paths)
        report = 'PASS 16 cases: 2 optional refusals, 13 fatal, 1 normal\n'
        with patch.dict(pins, {p: sha256(b).hexdigest() for p, b in content.items()}):
            check(paths, content.__getitem__, report)
            for scope in [paths[:1], [*paths, 'src/model/model.cu']]:
                with self.assertRaises(ValueError):
                    check(scope, content.__getitem__, report)
            with self.assertRaises(ValueError):
                check(paths, lambda path: b'changed', report)
            with self.assertRaises(ValueError):
                check(paths, content.__getitem__, report.replace('13 fatal', '0 fatal'))

    def test_readback_does_not_replace_original_measurements(self):
        self.assertNotEqual(V['CANDIDATE'], V['RECOVERY'])
        for kind in ('pilot', 'cold'):
            with self.assertRaises(ValueError):
                V['pilot'](kind, 0, set(), 'kvstream')

    def test_geometry(self):
        check = V['early_transfer']
        early, tail, *_ = check(self.row, self.line)
        self.assertEqual(early, 480 * (8 << 20))
        self.assertEqual(early + tail, 4916412416)
        # Additional pool entries can affect the charge, never this transfer.
        self.event['disk_bytes'] = 6467239936
        self.assertEqual(check(self.row, self.line)[:2], (early, tail))

    def test_incomplete_block_or_wrong_request(self):
        for key, change in (('one', 'two'), ('204788', '204787'), ('196608', '204788'),
                            ('480', '479'), ('4026531840', '4026531841'),
                            ('889880576', '889880575'), ('saved=1', 'saved=0'),
                            ('1268.782', '1268.785')):
            with self.subTest(key=key), self.assertRaises(ValueError):
                V['early_transfer'](self.row, self.line.replace(key, change))

    def test_pool_charge_and_failure(self):
        for change in (dict(disk_bytes=889880576), dict(error='cancelled'),
                       dict(source='private'), dict(layout='mtp'), dict(event='restore')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                row = dict(self.row, cache=[dict(self.event, **change)])
                V['early_transfer'](row, self.line)

    def test_cold_request_gate(self):
        n = 204800
        before = [dict(length=n, ttft=210., latency=219., decode_tps=28.)]
        before += [dict(before[0], ttft=4., latency=13.)] * 2
        after = [dict(r, ttft=r['ttft'] - .1, latency=r['latency'] - .2,
                      decode_tps=29.) for r in before]
        verdict = V['verdict']
        self.assertFalse(verdict(n, before, after)['misses'])
        for change, expected in ((dict(ttft=210.), 'uncached first token'),
                                 (dict(latency=219.), 'first total')):
            slow = [dict(after[0], **change), *after[1:]]
            self.assertEqual(verdict(n, before, slow)['misses'], [expected])
        slow = [dict(r, decode_tps=28.5) for r in after]
        self.assertEqual(verdict(n, before, slow)['misses'], ['decode'])

    def test_short_save_gate(self):
        rows = [dict(length=45056, ttft=1., latency=2., decode_tps=30.)] * 3
        for elapsed, expected in ((1911.2056, []), (1911.2057, ['save'])):
            data = [dict(r, latency=1.8, decode_tps=31.,
                         cache=[dict(ms=elapsed)]) for r in rows]
            self.assertEqual(V['verdict'](45056, rows, data)['misses'], expected)

    def test_long_retrieval_alignment_and_publication(self):
        check = V['check_writes']
        line = self.line.replace('204788', '204799').replace('889880576', '890126336')
        row = dict(self.row, length=204800, actual_input=204800,
                   cache=[dict(self.event, prefix=204799, disk_bytes=6048669696)])
        check([line], [row], 'long')
        for markers in ([], [line, line], [self.line], [line.replace('890126336', '889880576')]):
            with self.subTest(markers=markers), self.assertRaises(ValueError):
                check(markers, [row], 'long')
        with self.assertRaises(ValueError):
            check([line], [], 'small')

    def test_restores_required(self):
        restore = dict(event='restore', prefix=204788, source='shared', error='none')
        row = dict(self.row, length=204800)
        hit = dict(row, cache=[restore])
        check = V['check_writes']
        check([self.line], [row, hit, hit], 'performance')
        for change in (dict(source='session'), dict(prefix=0), dict(error='failed'),
                       dict(event='save')):
            other = dict(hit, cache=[dict(restore, **change)])
            with self.subTest(change=change), self.assertRaises(ValueError):
                check([self.line], [row, hit, other], 'performance')

    def test_staging_result_and_text_identity(self):
        self.assertEqual(len(V['HASHES']), 9)
        self.assertEqual(V['HASHES']['expanded'], '98d9824bd1ff3d3feee8263f031f3031f6067ce1a6c8959e5976450456e34a91')
        self.assertEqual(V['HASHES']['scan_source'], 'f178bfd02acc665d09034df80be03da2b370c2cf5750aa97997f056fbd1c1bd7')

    def test_ordinary_natural_gates(self):
        control = {n: dict(first_s=1., elapsed_s=10., decode_tps=28.)
                   for n in ('1024', '4096', '16384')}
        after = {n: dict(x, elapsed_s=9., decode_tps=29.) for n, x in control.items()}
        self.assertFalse(V['natural_gains'](control, after))
        for key, value, expected in [('first_s', 1.001, 'first token'),
                                     ('elapsed_s', 10., 'total'), ('decode_tps', 28., 'decode')]:
            changed = dict(after)
            changed['4096'] = dict(after['4096'], **{key: value})
            self.assertEqual(V['natural_gains'](control, changed), [['4096', expected]])


if __name__ == '__main__':
    unittest.main()
