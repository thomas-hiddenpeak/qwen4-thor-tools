"""Reject broken timing traces even when the total save duration matches."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-burst-20261231/verify.py'))


class Burst(unittest.TestCase):
    def test_bin_and_window(self):
        sample = V['sample']
        observations = ' '.join([f'{i}H' for i in range(1, 27)])
        trace = f'-1W0 {observations} 28W0 29W1 31A'
        totals, count, positions = sample(trace, 30, 65 << 20)
        self.assertEqual(dict(totals), {'wait_header': 27, 'pwrite': 3})
        self.assertEqual(count, 29)
        self.assertEqual(dict(positions), {0: 2, 1: 1})
        for old, new in [('28W0', '28W'), ('29W1', '29W2'), ('26H', '26H1'),
                         ('29W1', '28W1'), ('31A', '29A'), ('-1W0', '-1W1'),
                         ('1H ', '1Z '), ('-1W0', '1W0'), ('28W0', '28W-1')]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                sample(trace.replace(old, new), 30, 65 << 20)
        with self.assertRaises(ValueError):
            sample(trace, 30, 64 << 20)
        with self.assertRaises(ValueError):
            sample(trace, 30, 0)

    def test_cache_and_order(self):
        for n in (0, 1, 6, 12):
            with self.assertRaises(ValueError):
                V['intervals']([{}] * n, [{}] * n, [''] * n)
        with self.assertRaises(ValueError):
            V['intervals']([{}] * 3, [{}] * 9, [''] * 3)

    def test_first_save_and_two_restores(self):
        def rows(cold=1911.2056, a=101, b=99):
            result = [dict(length=45056, actual_input=45050, cache=[
                dict(event='save', prefix=45049, ms=cold)])]
            return result + [dict(length=45056, cache=[
                dict(event='restore', prefix=45049, ms=hit)]) for hit in (a, b)]

        for item, count in ((rows(), 0), (rows(1911.206), 1),
                            (rows(a=103), 1), (rows(1911.206, a=104), 2)):
            reasons = []
            V['extra_gate'](reasons, item, rows(a=103))
            self.assertEqual(len(reasons), count)
        with self.assertRaises(ValueError):
            V['extra_gate']([], rows()[:2], rows())
        altered = rows()
        altered[-1]['cache'][0]['prefix'] -= 1
        with self.assertRaises(ValueError):
            V['restore_ms'](altered)

    def test_short_rejects_equal_save(self):
        def series(ms):
            return [{'length': 1024}] * 3 + [
                dict(length=4096, actual_input=4075, cache=[
                    dict(event='save', prefix=4074, ms=ms)])]
        reasons = []
        V['extra_gate'](reasons, series(170.358), series(170.358))
        self.assertEqual(reasons, [[4096, 'save duration']])
        with self.assertRaises(ValueError):
            V['extra_gate']([], series(0), series(170.358))

    def test_ordinary_cold_metrics_are_independent(self):
        for n, limit in [(1024, 0), (4096, 0), (8192, 0),
                         (45056, .01), (204800, .01)]:
            gate = V['STORE']['PRIOR']['first_guard']
            self.assertFalse(gate(limit - .0001, n))
            self.assertTrue(gate(limit + .0001, n))

    def test_requested_and_effective_speculation_are_both_forbidden(self):
        check = V['CHECK']
        source, workspace, binary = V['CANDIDATE']
        flags = ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                 '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']
        server = dict(argv=['--no-mtp'], effective_q4t_environment={}, removed_environment={})
        record = dict(workspace=workspace, binary=binary, server=server, rows=[],
                      server_log_sha256='log')
        meta = dict(workspace=workspace, source=source, server_log_sha256='log',
                    storage=[check.PRIOR['STORAGE'] + '0'], preallocated=[], lines=flags,
                    projections=check.BASE['ARENA']['PROJECTIONS'])
        check.ordinary('burst', record, meta)
        for change in [dict(argv=[]), dict(argv=['--mtp']),
                       dict(effective_q4t_environment={'Q4T_LAYER_TIMING': '1'})]:
            with self.assertRaises(ValueError):
                check.ordinary('burst', dict(record, server=dict(server, **change)), meta)
        for index in [0, 1]:
            changed = flags.copy()
            changed[index] = flags[index].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                check.ordinary('burst', record, dict(meta, lines=changed))

    def test_all_natural_latency_and_decode_gates_apply(self):
        before = {n: dict(first_s=2, elapsed_s=7, decode_tps=100)
                  for n in ('1024', '4096', '16384')}
        after = {n: dict(first_s=1.99, elapsed_s=6.99,
                         decode_tps=102 if n == '16384' else 105)
                 for n in before}
        gains = V['natural_gains']
        self.assertEqual(gains(before, after), [])
        for n in before:
            for field, reason in [('first_s', 'first token'), ('elapsed_s', 'total'),
                                  ('decode_tps', 'decode')]:
                with self.subTest(length=n, field=field):
                    bad = {key: dict(data) for key, data in after.items()}
                    bad[n][field] = (bad[n][field] - .01 if field == 'decode_tps'
                                     else before[n][field])
                    self.assertEqual(gains(before, bad), [[n, reason]])

    def test_both_natural_cache_events_fit_the_request(self):
        check = V['natural_cache']
        row = dict(length=4096, q4t=dict(request_id='r', first_s=.25, prompt_tokens=4096))
        restore = dict(request='r', event='restore', ms='1', source='session',
                       prefix='0', error='none', layout='target')
        save = dict(restore, event='save', source='shared', prefix='4095', ms='248')

        def sample(*events):
            return dict(rows=[row], server=dict(cache=events))

        seen = set()
        check(sample(restore, save), seen)
        with self.assertRaises(ValueError):
            check(sample(restore, save), seen)
        for events in [[save], [save, restore], [restore, save, save],
                       [dict(restore, ms='2'), save], [restore, dict(save, ms='0')]]:
            with self.assertRaises(ValueError):
                check(sample(*events), set())
        for change in [dict(ms=True), dict(ms=False), dict(ms='999999'),
                       dict(ms='-1'), dict(ms='nan'), dict(ms='inf'),
                       dict(request='other'), dict(layout='other'), dict(source='other'),
                       dict(prefix='2'), dict(error='cancelled')]:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    check(sample(dict(restore, **change), save), set())
                with self.assertRaises(ValueError):
                    check(sample(restore, dict(save, **change)), set())

    def test_actual_slot_mode_and_stage(self):
        candidate = V['CANDIDATE']
        self.assertEqual(V['CHECK'].PROGRAMS['burst'], candidate)
        self.assertNotEqual(candidate[2], V['PROFILE']['CONTROL'])
        self.assertEqual(V['SAVE_LIMIT'], 1911.2056)
        self.assertEqual(list(V['PILOT_IDS']), ['pilot-burst', 'cold-burst'])


if __name__ == '__main__':
    unittest.main()
