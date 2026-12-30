"""Boundary checks for the ordinary 35B scheduling comparisons."""

from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-ordered-stages-20261231/verify.py'))


class OrderedStages(unittest.TestCase):
    def test_distinct_first_token_and_single_row_targets(self):
        before = [dict(length=n, ttft=10.) for n in (1024, 4096, 45056) for _ in range(3)]
        after = [dict(row, ttft=t) for row, t in zip(
            before, [20., 9., 9.5, 9.51, 1., 1., 9.5, 1., 1.], strict=True)]

        def measure(a, b, tiers):
            self.assertIs(a, before)
            self.assertIs(b, after)
            return dict(changes={n: dict(decode_gain=r)
                                 for n, r in zip(tiers, [.05, .049, .02], strict=True)},
                        misses=[[45056, 'first total']])

        with patch.dict(V['RULES'], decode_decision=measure):
            def stop(name):
                return V['assess'](name, before, after, [1024, 4096, 45056])['misses']
            fixed = [[45056, 'first total'], [4096, 'short decode']]
            self.assertEqual(stop('stage16'), fixed + [[4096, 'uncached first token']])
            self.assertEqual(stop('rowhead'), fixed)
            with self.assertRaises(ValueError):
                stop('rerun')

    def test_ordinary_mode_not_inherited_from_another_build(self):
        name = 'stage16'
        source, workspace, program = V['PROGRAMS'][name]
        log = dict(source=source, workspace=workspace, server_log_sha256='sha',
                   projections=V['BASE']['ARENA']['PROJECTIONS'],
                   lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                          '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'],
                   preallocated=[], storage=[V['PRIOR']['STORAGE'] + '0'])
        server = dict(argv=['--no-mtp'], removed_environment={}, effective_q4t_environment={})
        save = dict(event='save', prefix=4074, ms=899, disk_bytes=161087488)
        rows = [dict(cache=[dict(event='restore', ms=100), save], ttft=1)]
        data = dict(server_log_sha256='sha', binary=program, workspace=workspace, server=server, rows=rows)
        V['ordinary'](name, data, log)
        with patch.dict(save, disk_bytes=(8 << 30) + 512), self.assertRaises(ValueError):
            V['ordinary'](name, data, log)
        for key, value in (('source', ''), ('workspace', ''), ('server_log_sha256', 'different'),
                           ('preallocated', ['reserved']), ('preallocated', None),
                           ('storage', [V['PRIOR']['STORAGE'] + '1']),
                           ('projections', [])):
            with patch.dict(log, {key: value}), self.assertRaises(ValueError):
                V['ordinary'](name, data, log)
        for i in range(2):
            other = log['lines'].copy()
            other[i] = other[i].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                V['ordinary'](name, data, dict(log, lines=other))
        for update in (dict(argv=[]), dict(effective_q4t_environment={'Q4T_MTP': '1'})):
            with patch.dict(server, update), self.assertRaises(ValueError):
                V['ordinary'](name, data, log)
        with self.assertRaises(ValueError):
            V['ordinary'](name, dict(data, binary='another-program'), log)
        for duration in (900, 901):
            with patch.dict(rows[0]['cache'][1], ms=duration), self.assertRaises(ValueError):
                V['ordinary'](name, data, log)


    def test_omitted_or_added_record(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix in ('.json', '-modes.json', '-result.json', '-window.json',
                           '-lease.json', '-queries.jsonl'):
                (root / ('pilot-stage16' + suffix)).touch()
            V['scope'](root, ['pilot-stage16'])
            extra = root / 'unplanned.json'
            extra.touch()
            with self.assertRaises(ValueError):
                V['scope'](root, ['pilot-stage16'])
            extra.unlink()
            (root / 'pilot-stage16-queries.jsonl').unlink()
            with self.assertRaises(ValueError):
                V['scope'](root, ['pilot-stage16'])

    def test_two_layouts_and_numeric_boundaries(self):
        reference = dict(first=11751, native_first=11751, second=13, native_second=13,
                         logits_l2=.15, decode_l2=.15)
        base = dict(comparison=reference, captures={str(i): i for i in range(45)})
        capture = [
            'ordered_projection=pass cases=24',
            '{"cases":64,"outputs":1589504,"mismatches":0}',
            'stored_vocab=pass words_per_layout=508559360 layouts=2 head_rows=12 single_rows=8 negative=2',
            'expert_decode=pass layers=3 lanes=6144',
            'layers=40 slots=2 first=11751 second=13 decode_equal=1',
        ]
        storage = [V['PRIOR']['STORAGE'] + bit for bit in '10']
        trial = dict(base, capture=capture, storage=storage)
        V['accuracy'](trial, base)
        for update in (dict(captures=dict(base['captures'], **{'44': 123})),
                       dict(storage=storage[::-1]), dict(storage=storage[:1]),
                       dict(capture=capture[:1] + capture[2:]),
                       dict(capture=capture[:-1] + [capture[-1].replace('equal=1', 'equal=0')])):
            with self.assertRaises(ValueError):
                V['accuracy'](dict(trial, **update), base)
        for key, value in [('native_second', 14), ('first', 11752), ('decode_l2', .15001),
                           ('logits_l2', .15001), ('decode_l2', float('nan'))]:
            with patch.dict(reference, {key: value}), self.assertRaises(ValueError):
                V['accuracy'](trial, base)

    def test_accounted_disk_limit_without_reservation(self):
        size = V['RULES']['aligned_bytes'](45049)
        def event(charge):
            return dict(cache=[dict(event='restore'), dict(event='save', prefix=45049,
                                                         disk_bytes=charge)])
        V['accounted']([event(size), event(8 << 30)])
        for total in (2 * size - 512, 2 * size + 1, (8 << 30) + 512):
            with self.assertRaises(ValueError):
                V['accounted']([event(size), event(total)])

    def test_exact_upper_bound_includes_first_save(self):
        def sample(ms):
            return [dict(length=45056, ttft=44., cache=[dict(event='save', prefix=45049, ms=ms)])]
        five = V['five']
        def run(value):
            with patch.dict(five.__globals__, assess=lambda *args: dict(misses=[])):
                return five(sample(1906.247), sample(value), sample(2389.007))['misses']
        self.assertEqual(run(.8 * 2389.007), [])
        self.assertEqual(run(.8 * 2389.007 + .0001), [[45056, '44K prefix save']])

    def test_unearned_natural_phase(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            extra = V['expected_records']()
            for name in extra:
                (root / name).touch()
            V['scope'](root, [], extra)
            (root / 'natural-lease.json').touch()
            with self.assertRaises(ValueError):
                V['scope'](root, [], extra)


if __name__ == '__main__':
    unittest.main()
