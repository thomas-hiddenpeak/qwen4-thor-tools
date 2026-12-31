"""Standalone checks for the ordinary projection experiment."""

from pathlib import Path
import runpy
import struct
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-split-mask-20261231/verify.py'))


def measurements(ttft=2., speed=10., total=6., save=100.):
    return [dict(length=45056, ttft=t, decode_tps=speed, latency=elapsed,
                 cache=[dict(event='save', ms=save)] if not i else [])
            for i, (t, elapsed) in enumerate([(ttft, 10. + ttft), (1., total), (1., total)])]


class SplitMask(unittest.TestCase):
    def test_cold_gain_does_not_override_hit_median_or_decode(self):
        result = V['cold_guard'](measurements(), measurements(1., 9., 6.01))
        self.assertEqual(result['missed'], ['total', 'decode'])

    def test_save_limit_and_independent_first_request(self):
        before = measurements()
        passing = measurements(ttft=1., total=5., save=1911.2056)
        self.assertEqual(V['cold_guard'](before, passing)['missed'], [])
        passing[0]['latency'] = before[0]['latency']
        passing[0]['cache'][0]['ms'] += .0001
        self.assertEqual(V['cold_guard'](before, passing)['missed'], ['first', 'save'])

    def test_only_diagnostic_command_collects_masks(self):
        command = V['expect_command']
        for tag in ('pilot-splitmask', 'probe-splitmask', 'pilot-inputmask', 'cold-inputmask'):
            args = command(tag, '43210')
            self.assertIn('Q4T_STUDY_PREFIX_AREA=1', args)
            self.assertNotIn('Q4T_STUDY_MASK_STATS=1', args)
        self.assertIn('Q4T_STUDY_MASK_STATS=1', command('profile-splitmask', '43210'))
        self.assertIn('45056', command('cold-inputmask', '43210'))

    def test_projection_count_and_tail(self):
        shapes = list(V['projection_shapes']())
        self.assertEqual(len(shapes), 231)
        self.assertEqual(shapes.count((2048, 4096)), 30)
        self.assertEqual(shapes.count((2048, 8192)), 41)
        self.assertEqual(shapes.count((256, 8192)), 80)
        with self.assertRaises(ValueError):
            V['totals']([])

    def test_multiple_batches_per_nonempty_tile(self):
        row = ('[split] m=64 n=1024 k=2048 norm=0.023000 screen=0.105321 repair=0.400000 '
               'selected=1025 groups=257 batches=2 tiles=1')
        sample = V['sample']
        self.assertEqual(sample(row, 64, 2048, 1024)['screen_ns'], 105321)
        for change in ('groups=256', 'batches=1', 'tiles=0', 'selected=25',
                       'screen=nan', 'n=2048', 'm=63'):
            key = change.split('=')[0]
            replaced = ' '.join(change if f.startswith(key + '=') else f for f in row.split())
            with self.subTest(change=change), self.assertRaises(ValueError):
                sample(replaced, 64, 2048, 1024)

    def test_tail_rows_cannot_fill_padded_groups(self):
        row = ('[split] m=4095 n=1024 k=2048 norm=0.023000 screen=0.105321 repair=0.400000 '
               'selected=4193280 groups=1048320 batches=4096 tiles=1024')
        sample = V['sample']
        self.assertEqual(sample(row, 4095, 2048, 1024)['groups'], 4095 * 256)
        for excess in (1048321, 1048576):
            with self.subTest(groups=excess), self.assertRaisesRegex(ValueError, 'repair bounds'):
                sample(row.replace('groups=1048320', f'groups={excess}'), 4095, 2048, 1024)

    def test_resident_path_has_no_separate_repair_measurement(self):
        row = ('[split] m=1024 n=8192 k=256 norm=0.040000 screen=0.900000 repair=0.000000 '
               'selected=0 groups=0 batches=0 tiles=0')
        self.assertEqual(V['sample'](row, 1024, 256, 8192)['coordinates'], 8388608)
        with self.assertRaises(ValueError):
            V['sample'](row.replace('repair=0.000000', 'repair=0.100000'), 1024, 256, 8192)

    def test_ordinary_mode_requires_the_correct_widths(self):
        src, ws, exe = V['SECOND']
        server = dict(argv=['--no-mtp'], effective_q4t_environment={V['FLAG']: '1'})
        data = dict(binary=exe, workspace=ws, server_log_sha256='f' * 64, server=server)
        info = dict(source=src, workspace=ws, server_log_sha256='f' * 64, lines=V['MODES'],
                    study=[V['MARKERS'][1]], projections=V['BASE']['ARENA']['PROJECTIONS'])
        V['mode'](data, info, False)
        for invalid in (dict(info, study=V['MARKERS']), dict(info, lines=[])):
            with self.assertRaises(ValueError):
                V['mode'](data, invalid, False)
        server['argv'].clear()
        with self.assertRaises(ValueError):
            V['mode'](data, info, False)

    def test_rebuild_allows_only_temporary_ids_outside_loaded_data(self):
        header = bytearray(352)
        header[:6] = b'\x7fELF\x02\x01'
        struct.pack_into('<QQ', header, 32, 64, 128)
        struct.pack_into('<5H', header, 54, 56, 1, 64, 3, 1)
        struct.pack_into('<II4Q', header, 64, 1, 0, 120, 0, 0, 8)
        struct.pack_into('<Q', header, 192 + 24, 320)
        header[321:329] = b'.strtab\0'
        names = b'\0tmpxft_000123ab_00000000-6_model.cudafe1.cpp\0'
        struct.pack_into('<II4Q', header, 256, 1, 3, 0, 0, 352, len(names))
        exe = bytes(header) + names
        updated = exe.replace(b'000123ab', b'000987cd')
        self.assertEqual(V['compare_elf'](exe, updated)['changed_names'], 1)
        for changed in (updated[:120] + b'X' + updated[121:],
                        updated.replace(b'model', b'other')):
            with self.assertRaises(ValueError):
                V['compare_elf'](exe, changed)
