"""Regression checks for bounded long-prefix inference without speculation."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-prefix-reserve-20261231/verify.py'))


class PrefixReserve(unittest.TestCase):
    def test_no_substitution_for_ordinary_inference(self):
        log = dict(source=V['SOURCE'], workspace=V['WORKSPACE'], server_log_sha256='h',
                   projections=V['BASE']['ARENA']['PROJECTIONS'], storage=[V['STORAGE'] + '0'],
                   lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                          '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'])
        server = dict(argv=['--no-mtp'], effective_q4t_environment={}, removed_environment={})
        data = dict(server_log_sha256='h', workspace=V['WORKSPACE'], binary=V['PROGRAM'], server=server)
        V['mode'](data, log)
        for key in ('source', 'workspace', 'server_log_sha256', 'storage', 'lines', 'projections'):
            with self.assertRaises(ValueError):
                V['mode'](data, dict(log, **{key: []}))
        for k in range(2):
            other = deepcopy(log)
            other['lines'][k] = other['lines'][k].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                V['mode'](data, other)
        for change in (dict(argv=[]), dict(effective_q4t_environment={'Q4T_MTP': '1'})):
            with self.assertRaises(ValueError):
                V['mode'](dict(data, server=dict(server, **change)), log)
        with self.assertRaises(ValueError):
            V['mode'](data, log, 1)

    def test_reserved_extent_still_needs_full_save_and_restores(self):
        hit = dict(event='restore', ms=1000, source='shared', prefix=45049, layout='target',
                   error='none')
        save = dict(hit, event='save', disk_bytes=1131884544)
        data = dict(rows=[dict(ttft=5, cache=[dict(hit, prefix=0, source='session'), save]),
                          dict(ttft=2, cache=[hit]), dict(ttft=2, cache=[hit.copy()])])
        line = V['RESERVED']
        log = dict(preallocated=[line])
        V['reservation'](data, log, True)
        with self.assertRaises(ValueError):
            V['reservation'](data, log, False)
        for malformed in ([], [line] * 2, [line.replace('span=0', 'span=4096')],
                          [line.replace('1131884544', '0')], [line.replace('1131880448', '100')]):
            with self.assertRaises(ValueError):
                V['reservation'](data, dict(preallocated=malformed), True)
        for key in ('disk_bytes', 'ms', 'prefix'):
            bad = deepcopy(data)
            bad['rows'][0]['cache'][1][key] = 0
            with self.assertRaises(ValueError):
                V['reservation'](bad, log, True)
        for row in data['rows']:
            row['ttft'] = 1
            with self.assertRaises(ValueError):
                V['reservation'](data, log, True)
            row['ttft'] = 5

    def test_disk_budget_and_extent(self):
        size = V['TILES']['RULES']['aligned_bytes'](45049)
        self.assertEqual(size, 1131880448)
        rows = [dict(cache=[dict(event='save', prefix=45049, disk_bytes=size + 4096)])]
        V['accounted'](rows, [V['RESERVED']])
        for amount in (size - 4096, size + 1, (8 << 30) + 4096):
            with patch.dict(rows[0]['cache'][0], disk_bytes=amount), self.assertRaises(ValueError):
                V['accounted'](rows, [V['RESERVED']])
        for lines in ([], [V['RESERVED']] * 2, [V['RESERVED'].replace('span=0', 'span=1')],
                      [V['RESERVED'].replace('1131884544', '0')],
                      [V['RESERVED'].replace('1131884544', '4294967296')]):
            with self.assertRaises(ValueError):
                V['accounted'](rows, lines)
        with self.assertRaises(ValueError):
            V['accounted'](rows * 2, [V['RESERVED']] * 2)

    def test_preserve_original_cold_save_gate(self):
        def series(ms):
            return [dict(length=45056, ttft=40, cache=[dict(prefix=45049, event='save', ms=ms)])]

        rules = V['TILES']['RULES']
        old, current = series(2389.007), series(1906.247)
        with patch.dict(rules, decode_decision=lambda a, b, c: dict(misses=[])):
            self.assertEqual(V['five'](current, series(1911.205), old)['misses'], [])
            self.assertEqual(V['five'](current, series(1911.206), old)['misses'],
                             [[45056, '44K prefix save']])
            with self.assertRaises(ValueError):
                V['five'](current, series(1000), series(3000))
            with self.assertRaises(ValueError):
                V['five'](current, series(40000), old)
        with patch.dict(rules, decode_decision=lambda a, b, c: dict(misses=[(204800, 'first total')])):
            self.assertEqual(V['five'](current, series(1400), old)['misses'],
                             [[204800, 'first total']])

    def test_preflight_stays_separate(self):
        module = V['preflight'].__globals__
        start = dict(event='lease_acquired', pid=1, monotonic=1.)
        end = dict(event='lease_released', pid=1, monotonic=3., status='COMMAND_FAILED')
        receipt = dict(status='COMMAND_FAILED', child_returncode=1, finished=end,
                       command=[*V['TILES']['pilot_command'](V['COLD']), '30000'])
        files = {'events.jsonl', 'performance-plan.json', 'response_identity.py',
                 'CMakeCache.txt', 'commit.txt', 'binary.sha256', 'run_acceptance.py',
                 'worktree.patch'}
        digest = V['sha256']
        inventory = {name: 'a' for name in files}
        inventory.update({'worktree.patch': digest(b'').hexdigest(),
                          'binary.sha256': digest(V['PROGRAM'].encode()).hexdigest(),
                          'commit.txt': digest((V['WORKSPACE'] + '\n').encode()).hexdigest()})
        info = dict(workspace=V['WORKSPACE'], binary=V['PROGRAM'], inventory=inventory,
                    runner=dict(event='runner_start', mode='performance', monotonic_seconds=1.5),
                    early_error=("FileNotFoundError: [Errno 2] No such file or directory: '"
                                 + V['TILES']['ROOT'] + "/reserve/tools/evalscope/.venv/bin/python'"),
                    log_sha256='9f21d718a656bfc742a2c4e8b56fb223dadf02b0cb22845fdc3c23bfc5940815')
        queries = [dict(pids=[]) for _ in range(3)]
        args = (info, receipt, queries, start, end, dict(build_cache='a', runner='a'))
        with patch.dict(module['GDN']['ROUND'], monitor=lambda *args: None):
            V['preflight'](*args)
            for record, change in ((receipt, dict(status='COMPLETED')), (queries[1], dict(pids=[8])),
                                   (inventory, {'server.pid': 'a'}), (info, dict(binary='x')),
                                   (end, dict(monotonic=9))):
                with patch.dict(record, change), self.assertRaises(ValueError):
                    V['preflight'](*args)

    def test_stage_files_cannot_be_substituted(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            for tag in ['preflight', 'cold-reserve', 'pilot-reserve', 'numeric-reserve', 'validation']:
                for ext in ('lease.json', 'queries.jsonl', 'window.json'):
                    (folder / (tag + '-' + ext)).touch()
            for tag in ['cold-reserve', 'pilot-reserve', 'small', 'long', 'performance']:
                (folder / (tag + '.json')).touch()
                (folder / (tag + '-modes.json')).touch()
            for name in ('preflight.json', 'numeric-reserve.json', 'contracts.txt', 'short-write.txt',
                         'capture-test.cpp.in', 'cache-contracts.txt', 'cold-reserve-result.json',
                         'pilot-reserve-result.json', 'validation-result.json'):
                (folder / name).touch()
            V['scope'](folder, False)
            with self.assertRaises(ValueError):
                V['scope'](folder, True)
            (folder / 'natural.json').touch()
            with self.assertRaises(ValueError):
                V['scope'](folder, False)
            (folder / 'natural.json').unlink()
            (folder / 'long-modes.json').unlink()
            with self.assertRaises(ValueError):
                V['scope'](folder, False)

    def test_different_replies_and_raw_records(self):
        module = V['distinct'].__globals__
        tags = (V['COLD'], V['SHORT'], 'small', 'long', 'performance')
        data, hashes = {}, {}
        for tag, size in zip(tags, (3, 6, 9, 2, 15), strict=True):
            hashes[tag] = (tag, tag + '-log')
            data[tag] = dict(results_sha256=tag, server_log_sha256=tag + '-log',
                             rows=[dict(response_id=f'{tag}-{i}') for i in range(size)])
        with patch.dict(module, read=data.__getitem__, RAW=hashes):
            V['distinct']()
            for key in ('results_sha256', 'server_log_sha256'):
                with patch.dict(data['small'], {key: 'long'}), self.assertRaises(ValueError):
                    V['distinct']()
            with patch.dict(data['long']['rows'][0], response_id='small-0'), self.assertRaises(ValueError):
                V['distinct']()

    def test_numerical_errors_cannot_hide_in_an_equal_baseline(self):
        reference = dict(first=11751, native_first=11751, second=13, native_second=13,
                         logits_l2=.15, decode_l2=.15)
        record = dict(capture_source=V['sha256'](b'example').hexdigest(),
                      binary='27b70527e64b8f11e8cc04cddc3b3da63dbe35d59480c3f7fc28737558bd2d1d',
                      expanded='d6b1a388672af50db556393a0b3b5c65d524b9ef91a3b71ee4d4e27c6544a8b5',
                      driver='a99f93d6123518cb0850e59d365e8dd320b773b4481bf0ced332d4e3d5375760',
                      contracts='86a0cd3b427eebb1d8b52cff2876afacc3fa9616961270d66dc209978a1f933c',
                      reference_script='708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
                      storage=[V['STORAGE'] + s for s in '10'], comparison=reference,
                      captures={i: 'example' for i in range(45)}, capture=[
                          'ordered_projection=pass cases=24',
                          'stored_vocab=pass words_per_layout=508559360 layouts=2 head_rows=12 single_rows=8 negative=2',
                          'expert_decode=pass layers=3 lanes=6144',
                          'layers=40 slots=2 first=11751 second=13 decode_equal=1'])
        V['numeric'](record, record, 'example')
        for key, value in (('decode_l2', .15001), ('logits_l2', float('nan')),
                           ('first', 0), ('native_second', 14)):
            with patch.dict(reference, {key: value}), self.assertRaises(ValueError):
                V['numeric'](record, record, 'example')
        for key in ('captures', 'capture', 'storage'):
            with self.assertRaises(ValueError):
                V['numeric'](dict(record, **{key: []}), record, 'example')
        with self.assertRaises(ValueError):
            V['numeric'](record, record, 'changed')


if __name__ == '__main__':
    unittest.main()
