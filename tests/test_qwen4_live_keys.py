"""Host checks for live raw index history, accounting and ordinary gates."""
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-live-keys-20261231/verify.py'))


class LiveKeys(unittest.TestCase):
    def test_retrieval_ids_cannot_replace_the_task_manifest(self):
        import json
        tasks = [dict(id=f'{n}-{p}') for n in (1024, 4096, 8192) for p in (10, 50, 90)]
        tasks.extend([dict(id='45056-50'), dict(id='204800-50')])
        with self.assertRaisesRegex(ValueError, 'retrieval manifest'):
            V['retrievals'](lambda name: json.dumps(tasks).encode())

    def test_identity_change_cannot_be_used_as_a_measured_program(self):
        def program(binary, protocol):
            import hashlib
            return dict(binary=binary, protocol=protocol, size=999, occurrences=1,
                        build_id='ab', sections={'.text': 'a' * 64, '.nv_fatbin': 'b' * 64,
                        '.note.gnu.build-id': hashlib.sha256(b'\xab').hexdigest()})

        m = dict(source=V['CANDIDATE'][0], entries=[1217, 1218],
                 header='src/server/prefix_checkpoints.h',
                 before=program(V['CANDIDATE'][2], 'old'),
                 after=program(V['REBUILT'], 'new'),
                 equal_except_identity_and_build_id=True)
        V['identity'](m)
        for change in (dict(entries=[1217, 1217]), dict(before=m['after']),
                       dict(equal_except_identity_and_build_id=False),
                       dict(after=m['after'] | dict(build_id='abff')),
                       dict(after=m['after'] | dict(sections=m['after']['sections']
                                                    | {'.nv_fatbin': 'c' * 64}))):
            with self.assertRaises(ValueError):
                V['identity'](m | change)

    def test_result_inventory_rejects_missing_or_unplanned_phases(self):
        files = {'performance.json', 'numeric-livekeys.json'}
        V['inventory'](files | {'README.md', 'verify.py'}, files)
        for names in (files - {'performance.json'}, files | {'natural.json'}):
            with self.assertRaises(ValueError):
                V['inventory'](names, files)

    def test_first_group_after_restore_and_later_groups(self):
        for base in (0, 4, 2048, 4072, 8192, 45048, 204784):
            for n in range(max(1, base), base + 4):
                tail = V['raw_tail'](n)
                self.assertEqual(V['live_keys'](n, tail), base // 4)
                for position in range(n, n + 9):
                    if position % 4 == 3:
                        reads = set(range(position - 3, position + 1))
                        self.assertEqual(reads - set(range(n, position + 1)),
                                         set(tail) if position == base + 3 else set())
                for bad in ([*tail, n], [base - 1, *tail]):
                    with self.assertRaises(ValueError):
                        V['live_keys'](n, bad)
                if tail:
                    with self.assertRaises(ValueError):
                        V['live_keys'](n, tail[1:])
        for n in (True, -1, 0, 3.5, 208896):
            with self.assertRaises(ValueError):
                V['raw_tail'](n)

    def test_aligned_snapshots(self):
        self.assertEqual(V['coverage'](4074), (141978624, 150683648))
        self.assertEqual(V['coverage'](45049), (920829696, 1016578048))
        self.assertEqual(V['coverage'](204799)[1], 4026531840 + 365879296)
        for prefix in (4096, 8192, 204788):
            full = V['TILES']['RULES']['aligned_bytes'](prefix)
            self.assertEqual(full - V['coverage'](prefix)[1],
                             10 * ((prefix + 15) // 16) * 4096)

    def test_single_charge_is_not_the_sum_of_two(self):
        def check(a, b):
            V['account']([dict(cache=[dict(event='save', prefix=4074, disk_bytes=a)]),
                          dict(cache=[dict(event='save', prefix=45049, disk_bytes=b)])])
        a, b = 150687744, 1016582144
        check(a, a + b)
        for pair in ((a, b), (a, a + b + 1), (a, (8 << 30) + 512),
                     (a - 8192, a + b), (float(a), a + b)):
            with self.assertRaises(ValueError):
                check(*pair)

    def test_early_coverage_and_commit(self):
        text = ('[prefix-waves] request=r prefix=45049 events=5 first_layer=24 '
                'producer_ms=596.082 early_bytes=920829696 disk_bytes=1016578048 '
                'wait_ms=88.517 committed=1 saved=1')
        row = dict(actual_input=45050, response_id='r', ttft=40.45)
        save = dict(prefix=45049, disk_bytes=1016582144, ms=1785.292, error='none')
        V['checkpoint'](dict(waves=[text]), row, save)
        for key, replacement in [('920829696', '1024620288'), ('1016578048', '1131880448'),
                                 ('first_layer=24', 'first_layer=12'), ('committed=1', 'committed=0'),
                                 ('events=5', 'events=3'), ('request=r', 'request=a'),
                                 ('88.517', '1786.000'), ('596.082', '40500.000')]:
            with self.assertRaises(ValueError):
                V['checkpoint'](dict(waves=[text.replace(key, replacement)]), row, save)

    def test_mask_tie_and_output_counts(self):
        text = 'cases=156 sparse=96 dense=60 ties=78 scores=196608 slots=320112'
        V['check_scores'](text)
        for value in ('156', '96', '60', '78', '196608', '320112'):
            with self.assertRaises(ValueError):
                V['check_scores'](text.replace('=' + value, '=0'))

    def test_protection_cannot_be_offset_by_decode(self):
        old = [dict(length=45056, ttft=41., latency=49., decode_tps=31.)] * 3
        data = [dict(length=45056, ttft=40., latency=48., decode_tps=34.,
                     cache=[dict(ms=1911.206)])] * 3
        self.assertEqual(V['PREV']['verdict'](45056, old, data)['misses'], ['save'])
        self.assertEqual(V['PRIOR']['misses'](
            {'4096': dict(misses=[], total_ms=[-100., -30., 1.])}, True),
            {'4096': ['individual total']})

    def test_score_probe_needs_a_distinct_owner_and_order(self):
        window = [dict(monotonic=0.1), dict(monotonic=6)]
        events = [dict(device_count=1, monotonic=i + .25, pids=ids)
                  for i, ids in enumerate([[], [], [2], [3], []])]
        runs = [dict(pid=1, begin=1.5, end=1.75), dict(pid=2, begin=2, end=2.5),
                dict(pid=3, begin=3, end=4)]
        V['processes'](window, events, runs)
        for change in (dict(pid=2), dict(begin=1.0), dict(end=2.5)):
            with self.assertRaises(ValueError):
                V['processes'](window, events, [runs[0] | change, *runs[1:]])
        for owners in ([], [2, 4], [4]):
            with self.assertRaises(ValueError):
                V['processes'](window, [*events[:2], events[2] | dict(pids=owners),
                                        *events[3:]], runs)


if __name__ == '__main__':
    unittest.main()
