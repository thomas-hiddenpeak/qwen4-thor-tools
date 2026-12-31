"""Offline rejection tests for ordinary multi-depth projection trials."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-prefix-area-20261231/verify.py'))


class PrefixArea(unittest.TestCase):
    def test_records_exclude_external_controls(self):
        local = {name for name in V['PINS'] if '-kvstride' not in name}
        self.assertEqual(len(local), 20)
        V['evidence_files'](local | {'verify.py', 'SHA256SUMS'})
        for invalid in [local - {'static.json'}, local | {'extra.json'}, set(V['PINS'])]:
            with self.assertRaises(ValueError):
                V['evidence_files'](invalid)

    def test_single_step_identity_and_capture_isolation(self):
        source, ws = V['SOURCES']['area']
        log = dict(source=source, workspace=ws, server_log_sha256='a', study=V['MARKERS'],
                   projections=V['BASE']['ARENA']['PROJECTIONS'], lines=[
                       '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
                       '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1'])
        server = dict(argv=['--no-mtp'], effective_q4t_environment={V['FLAG']: '1'})
        data = dict(binary=V['PROGRAMS']['area']['q4t'], workspace=ws, server=server,
                    server_log_sha256='a')
        V['mode']('area', data, log)
        for variant in [dict(log, lines=log['lines'][:1]), dict(log, study=log['study'][1:]),
                        dict(log, source=V['SOURCES']['regarea'][0])]:
            with self.assertRaises(ValueError):
                V['mode']('area', data, variant)
        for variant in [dict(server, argv=[]), dict(server, effective_q4t_environment={})]:
            with self.assertRaises(ValueError):
                V['mode']('area', dict(data, server=variant), log)
        with self.assertRaises(ValueError):
            V['numeric'](dict(workspace=V['SOURCES']['regarea'][1]), {})

    def test_tails_and_per_row_limits(self):
        for k, n, side in [(256, 8192, 32), (2048, 1024, 64), (4096, 2048, 64)]:
            tiles = [[0, 0]] * (n // side * 2)
            tiles[-1] = [5, 2]
            row = dict(k=k, m=side + 1, n=n, tiles=tiles, redo=5)
            self.assertEqual(V['schedule'](row), int(k != 256))
            for bad in [dict(row, k=512), dict(row, tiles=tiles[:-1]), dict(row, redo=4),
                        dict(row, tiles=tiles[:-1] + [[5, 3]]),
                        dict(row, tiles=tiles[:-1] + [[side + 1, 12]], redo=side + 1)]:
                with self.assertRaises(ValueError):
                    V['schedule'](bad)

    def test_between_checkpoints_and_sign(self):
        for k in (256, 2048, 4096):
            for sign in (1, -1):
                V['within_interval'](k, sign)
        self.assertEqual(V['radius'](3, 10), 10 * 2**-20)
        for n in [-1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                V['radius'](3, n)

    def test_ordinary_and_trace_registers_separate(self):
        kernels = {}
        for k in ('256', '2048', '4096'):
            short = k == '256'
            row = dict(HMMA=32 if short else 16, SHARED=36100 if short else 42500,
                       LOCAL=0, REG=99, STACK=0, STL=0, LDL=0)
            kernels[k] = row
            kernels[k + '-trace'] = row if short else dict(row, STACK=16, STL=6, LDL=3)
        V['check_resources'](kernels, True)
        for key in ('STACK', 'LDL', 'STL', 'LOCAL'):
            with self.assertRaises(ValueError):
                V['check_resources']({**kernels, '2048': {**kernels['2048'], key: 1}}, True)
        with self.assertRaises(ValueError):
            V['check_resources'](kernels, False)

    def test_numeric_process_sequence(self):
        def samples(*pids):
            return [dict(pids=[pid] if pid else [], device_count=1, monotonic=i + 1)
                    for i, pid in enumerate(pids)]

        check = V['GDN']['ordered_pids']
        check(samples(0, 1, 2, 0), 0, 5, [1, 2])
        for owners in [(0, 2, 1, 0), (0, 2, 0), (0, 1, 2, 1, 0), (0, 1, 2, 3, 0)]:
            with self.assertRaises(ValueError):
                check(samples(*owners), 0, 5, [1, 2])

    def test_uncached_first_and_decode_cannot_hide_in_repeats(self):
        def rows(t, latency):
            return [dict(length=k, ttft=t, latency=latency, decode_tps=30., output_sha256='a')
                    for k in (1024, 4096) for _ in range(3)]

        before = rows(1., 10.)
        after = rows(.95, 9.)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(V['decide'](before, after), [])
            after[3]['ttft'] = .951
            after[4]['decode_tps'] = after[5]['decode_tps'] = 29.9
            after[1]['output_sha256'] = 'b'
            self.assertEqual(V['decide'](before, after),
                             [(1024, 'output'), (4096, 'TTFT'), (4096, 'decode')])


if __name__ == '__main__':
    unittest.main()
