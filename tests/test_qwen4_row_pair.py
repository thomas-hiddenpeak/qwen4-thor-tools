"""Keep the ordinary decode and cold shared-prefix guards separate."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-row-pair-20261231/verify.py'))


class RowPair(unittest.TestCase):
    def test_sources_do_not_include_storage_changes(self):
        groups = V['FILES']
        files = groups[V['NORMAL']] | groups[V['INDEX']]
        self.assertEqual(len(files), 16)
        self.assertIn('src/model/full_attention.cu', files)
        self.assertIn('src/quant/moe_decode.cu', files)
        self.assertTrue(all(p.startswith(('src/model/', 'src/quant/', 'include/q4t/model/',
                                          'include/q4t/quant/')) for p in files))

    def test_individual_total_can_stop_a_short_pilot(self):
        result = {'4096': dict(total_ms=[-200., -100., 0.], misses=[])}
        misses = V['PRIOR']['misses']
        self.assertEqual(misses(result, True), {'4096': ['individual total']})
        self.assertEqual(misses(result, False), {'4096': []})
        self.assertFalse(result['4096']['misses'])

    def test_only_complete_passing_short_tiers_can_advance(self):
        clean = {'1024': [], '4096': []}
        slow = {**clean, '4096': ['uncached first token']}
        self.assertTrue(V['reached'](True, clean))
        self.assertFalse(V['reached'](False, slow))
        for supplied, tiers in [(True, slow), (False, clean), (True, {'1024': []})]:
            with self.assertRaises(ValueError):
                V['reached'](supplied, tiers)

    def test_index_probe_requires_dense_sparse_and_ties(self):
        row = 'cases=156 sparse=96 dense=60 ties=78 scores=196608 slots=320112'
        V['check_scores'](row)
        for marker in row.split():
            with self.assertRaises(ValueError):
                V['check_scores'](row.replace(marker, marker + '0'))

    def test_exclude_speculative_history_and_warmup_from_speed_target(self):
        def times(s):
            return dict(first_s=s, decode_tps=1. / s, elapsed_s=2. * s)

        rows = [dict(length=n, kind='measure' if i >= 2 else 'warmup',
                     q4t=times(2. if i >= 2 else 100.), reference=times(.01),
                     plain=times(3. if i >= 2 else .02))
                for n in (1024, 4096, 16384) for i in range(5)]
        data = dict(rows=rows)
        compare = V['ordinary_comparison']
        for tier in compare(data, data, data).values():
            self.assertEqual(tier['vllm_without_speculation'], times(3.))
            self.assertEqual(tier['candidate_q4t'], times(2.))
            self.assertTrue(all(tier['meets_reference'].values()))
        with self.assertRaises(ValueError):
            compare(data, data, dict(rows=rows[:-1]))

    def test_larger_cache_limit_cannot_replace_the_original_layout(self):
        check = V['CHECK'].accounted
        def event(prefix, size):
            return dict(event='save', prefix=prefix, disk_bytes=size)
        check([dict(cache=[event(45049, 1131884544)])])
        for smaller in (1016578048, 1131880448 - 4096):
            with self.assertRaises(ValueError):
                check([dict(cache=[event(45049, smaller)])])

    def test_plain_invocation_uses_only_the_qualified_program(self):
        name = V['VALIDATION']
        home = f"{V['ROOT']}/rowpair/.q4t-work/{name}/isolated-home"
        cmd = ['env', f'HOME={home}', f'XDG_CACHE_HOME={home}/.cache',
               f'XDG_STATE_HOME={home}/.local/state', 'python3', '-IB',
               V['ROOT'] + '/full-rowpair.py', V['CANDIDATE'][2], '--port', '3456']
        V['stage_command'](name, {'command': cmd}, '3456')
        for wrong in [cmd[:4] + ['Q4T_STUDY_PREFIX_AREA=1'] + cmd[4:],
                      cmd[:-3] + ['bad'] + cmd[-2:], cmd[:-1] + ['3457']]:
            with self.assertRaises(ValueError):
                V['stage_command'](name, {'command': wrong}, '3456')

    def test_cold_save_and_first_token_even_with_fast_decode(self):
        decide = V['PREV']['verdict']

        def row(ms, first, speed, total):
            return dict(length=45056, cache=[dict(ms=ms)], ttft=first, latency=total,
                        decode_tps=speed)
        control = [row(1000, 40., 30., 49.)] * 3
        warm = row(0, .1, 38., 7.)
        for ms, first, speed, missed in [(1911.2056, 40., 38., []),
                                          (1911.2057, 40., 38., ['save']),
                                          (1200, 40.01, 38., ['uncached first token']),
                                          (1200, 39., 30.59, ['decode'])]:
            rows = [row(ms, first, speed, 47.), warm, dict(warm, decode_tps=speed)]
            self.assertEqual(decide(45056, control, rows)['misses'], missed)
