"""Regression tests for the strictly ordered GDN layout pilot."""

from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / 'engine/docs/evidence/qwen4-35b-gdn-layout-20261231/verify.py'))
series = runpy.run_path(str(ROOT / 'tests/test_qwen4_staging.py'))['series']


def check_mode(data, fields):
    V['check_mode'](data, fields, V['FIRST'])


def identity():
    data = dict(workspace=V['WORKSPACE'], binary=V['PROGRAM'], server_log_sha256='d'*64,
                server=dict(argv=['q4t', 'serve', '--no-mtp'], effective_q4t_environment={}))
    fields = dict(source=V['SOURCE'], workspace=data['workspace'], server_log_sha256='d'*64,
                  lines=['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                         '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'],
                  projections=V['PARENT']['ARENA']['PROJECTIONS'])
    return data, fields


class GdnLayout(unittest.TestCase):
    def test_no_speculation_or_environment_switch(self):
        data, fields = identity()
        check_mode(data, fields)
        for index in range(2):
            bad = deepcopy(fields)
            bad['lines'][index] = bad['lines'][index].replace('mtp=0', 'mtp=1')
            with self.assertRaises(ValueError):
                check_mode(data, bad)
        for change in [dict(effective_q4t_environment={'Q4T_EXEC_DIAGNOSTIC': '1'}),
                       dict(argv=['q4t', 'serve'])]:
            with self.assertRaises(ValueError):
                check_mode(dict(data, server=dict(data['server'], **change)), fields)

    def test_distinct_pilots(self):
        data, fields = identity()
        with self.assertRaises(ValueError):
            V['check_mode'](data, fields, V['SECOND'])
        with self.assertRaises(ValueError):
            V['check_mode'](data, fields, V['THIRD'])
        source, workspace, program = V['IDENTITY'][V['SECOND']]
        data.update(workspace=workspace, binary=program)
        fields.update(source=source, workspace=workspace)
        V['check_mode'](data, fields, V['SECOND'])
        with self.assertRaises(ValueError):
            V['check_mode'](data, fields, V['THIRD'])
        with self.assertRaises(ValueError):
            check_mode(data, fields)

    def test_log_integrity(self):
        data, fields = identity()
        for invalid in [None, '', 'a' * 63, 'x' * 64]:
            with self.assertRaises(ValueError):
                check_mode(dict(data, server_log_sha256=invalid),
                           dict(fields, server_log_sha256=invalid))
        with self.assertRaises(ValueError):
            check_mode(data, dict(fields, server_log_sha256='f' * 64))

    def test_mixed_binary_or_projection(self):
        data, fields = identity()
        with self.assertRaises(ValueError):
            check_mode(dict(data, binary=V['PARENT']['PROGRAM']), fields)
        with self.assertRaises(ValueError):
            check_mode(data, dict(fields, projections=[]))

    def test_legacy_one_shot_cannot_substitute_for_the_session(self):
        sample = dict(status='OK', returncode=0)
        legacy = dict(status='COMPLETED', child_returncode=0, compute_backend='nvml')
        V['ROUND']['NVML']['verify_lease_samples'](legacy, [sample])
        for lease in [legacy, dict(legacy, nvml_session={}),
                      dict(legacy, nvml_worker_lifetime='lease')]:
            with self.assertRaises(ValueError):
                V['monitor_session'](lease, [sample])

    def test_pid_order_alone_cannot_prove_request_coverage(self):
        def group(pid, begin, end):
            return pid, [dict(timing=dict(start_monotonic_seconds=begin,
                                          end_monotonic_seconds=end))]

        servers = [group(20, 1.5, 2.9), group(30, 3.5, 5.5)]
        samples = [dict(monotonic=i, device_count=1, pids=pids)
                   for i, pids in enumerate([[], [20], [20], [30], [30], []], 1)]
        V['check_coverage'](samples, servers)
        samples[3]['pids'] = [20]
        V['ordered_pids'](samples, 0, 7, [20, 30])
        with self.assertRaises(ValueError):
            V['check_coverage'](samples, servers)
        with self.assertRaises(ValueError):
            V['check_coverage'](samples[:3], servers)

    def test_multiple_servers_require_serial_ownership(self):
        def sequence(*owners):
            return [dict(device_count=1, monotonic=i, pids=entry)
                    for i, entry in enumerate(owners, 1)]

        expected = [11, 22, 33]
        rows = sequence([], [11], [11], [], [22], [33], [])
        V['ordered_pids'](rows, 0, 8, expected)
        for bad in (sequence([11], [22], [33], []),
                    sequence([], [11], [22], [33]),
                    sequence([], [11], [11, 22], [33], []),
                    sequence([], [11], [33], [22], []),
                    sequence([], [11], [22], [11], [33], []),
                    sequence([], [11], [22], [44], [])):
            with self.assertRaises(ValueError):
                V['ordered_pids'](bad, 0, 8, expected)
        for key, value in [('device_count', 2), ('monotonic', 2), ('pids', [-1])]:
            bad = deepcopy(rows)
            bad[2][key] = value
            with self.assertRaises(ValueError):
                V['ordered_pids'](bad, 0, 8, expected)

    def test_numeric_gates_are_independent(self):
        data = dict(
            binary='84f3927069dea2dac38fc2ae956a466e1ca25c87b8f856f8c7a5430308478286',
            probe='3916b3cd5ab94fd2035efd58ebd2afae659ac243ff7fa24fe17016728515f279',
            contracts='27b8d272e2ce262243339d19f68ca231cf13891dca2048c6f473e6baf75db111',
            driver='aaf10be88b6c83367343f27bb41cc886688dd604dc833b806eb962982fe68157',
            debug_weight='c9204928d55fb2dddd1763f9254460cb6037cdb36cf6c0ffe4f1308a3ae9813f',
            reference_script='708a4b5a1d9269455c537914c4f3b5eb99ceb86e4990b6838f9969b31348181f',
            direct=dict(cases=32, layout_words=33685504, outputs=196302912, mismatches=0),
            capture=['ordered_projection=pass cases=24',
                     'expert_decode=pass layers=3 lanes=6144',
                     'layers=40 slots=2 first=11751 second=13 decode_equal=1'],
            captures={str(i): 'a' * 64 for i in range(45)},
            comparison=dict(logits_l2=.15, decode_l2=.15))
        V['numeric'](data, data)
        for field in ('binary', 'debug_weight', 'probe', 'reference_script'):
            with self.assertRaises(ValueError):
                V['numeric'](dict(data, **{field: 'd' * 64}), data)
        for key in data['direct']:
            changed = deepcopy(data)
            changed['direct'][key] += 1
            with self.assertRaises(ValueError):
                V['numeric'](changed, data)
        changed = deepcopy(data)
        changed['captures']['33'] = '0' * 64
        with self.assertRaises(ValueError):
            V['numeric'](changed, data)
        for key in data['comparison']:
            changed = deepcopy(data)
            changed['comparison'][key] = .150001
            with self.assertRaises(ValueError):
                V['numeric'](changed, changed)

    def test_mismatched_output_cannot_offset_fast_decode(self):
        before = series(1., 10.)[:6]
        after = series(.8, 9.)[:6]
        after[3]['output_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            V['CHECK']['decode_decision'](before, after, [1024, 4096])

    def test_restore_cannot_be_substituted_for_full_prefill(self):
        before = series(1., 10.)[:6]
        after = series(.8, 9.)[:6]
        after[3]['cache'] = after[4]['cache']
        with self.assertRaises(ValueError):
            V['CHECK']['decode_decision'](before, after, [1024, 4096])

    def test_scope_preserves_the_stop(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilots = ['pilot-gdnpack', 'pilot-gdnwide', 'pilot-gdnflow']
            for tag in pilots + ['validation', 'numeric-gdnflow']:
                for suffix in ('-lease.json', '-window.json', '-queries.jsonl'):
                    (root / (tag + suffix)).touch()
            for tag in pilots + ['small', 'long', 'performance']:
                for suffix in ('.json', '-modes.json'):
                    (root / (tag + suffix)).touch()
            (root / 'numeric-gdnflow.json').touch()
            for tag in pilots + ['validation']:
                (root / (tag + '-result.json')).touch()
            V['check_scope'](root)
            (root / 'natural.json').touch()
            with self.assertRaises(ValueError):
                V['check_scope'](root)
            (root / 'natural.json').unlink()
            (root / 'pilot-gdnwide-queries.jsonl').unlink()
            with self.assertRaises(ValueError):
                V['check_scope'](root)

    def test_five_tier_long_miss_is_not_hidden_by_restores(self):
        before = series(1., 10.)
        after = series(1., 9.5)
        row = after[9]
        self.assertEqual(row['length'], 45056)
        row.update(ttft=1.75, latency=11.25)
        row['timing']['end_monotonic_seconds'] = (
            row['timing']['start_monotonic_seconds'] + row['latency'])
        result = V['CHECK']['decode_decision'](before, after, V['PARENT']['JOINT']['TIERS'])
        self.assertEqual(result['misses'], [(45056, 'first total')])

    def test_decode_gate_is_per_tier(self):
        before = series(1., 10.)[:6]
        after = series(.8, 9.)[:6]
        for old, new in zip(before, after, strict=True):
            if old['length'] == 4096:
                new.update(latency=new['ttft'] + 9.93, decode_tps=255 / 9.93)
                new['timing']['end_monotonic_seconds'] = (
                    new['timing']['start_monotonic_seconds'] + new['latency'])
        result = V['CHECK']['decode_decision'](before, after, [1024, 4096])
        self.assertEqual(result['misses'], [(4096, 'decode')])

    def test_faster_median_does_not_hide_slower_first_total(self):
        before = series(1., 10.)[:6]
        after = series(1., 9.)[:6]
        r = after[0]
        r.update(ttft=2.1, latency=11.1)
        r['timing']['end_monotonic_seconds'] = r['timing']['start_monotonic_seconds'] + r['latency']
        result = V['CHECK']['decode_decision'](before, after, [1024, 4096])
        self.assertIn((1024, 'first total'), result['misses'])


if __name__ == '__main__':
    unittest.main()
