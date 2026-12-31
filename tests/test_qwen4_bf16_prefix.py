"""Check ordinary 35B storage coverage and the separate speed protections."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-bf16-prefix-20270101/verify.py'))

SAVE = '[prefix-bf16] restore=0 rows=4074 blocks=94 logical=161087488 stored=140513280'
HIT = SAVE.replace('restore=0', 'restore=1')
WAVE = ('[prefix-waves] request=a prefix=4074 events=5 early_bytes=151360512 '
        'disk_bytes=140513280 wait_ms=1571.084 committed=1 saved=1')


def rows():
    save = dict(event='save', prefix=4074, error='none', source='shared',
                layout='target', disk_bytes=161087488, ms=1962.749)
    restore = dict(event='restore', prefix=4074, error='none', source='shared',
                   layout='target', ms=177.356)
    return [dict(response_id=key, actual_input=4075, cache=[event], ttft=3.33)
            for key, event in zip('abc', [save, restore, restore], strict=True)]


class PrefixStorage(unittest.TestCase):
    def test_requested_and_effective_ordinary_decode(self):
        ordinary = V['HC']['ordinary']
        modes = [
            '[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
            '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1',
        ]
        ordinary(modes, ['--no-mtp'])
        for argv in [[], ['--mtp'], ['--no-mtp', '--mtp'], ['--no-mtp', '--mtp-k', '3']]:
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                ordinary(modes, argv)
        for index in range(2):
            changed = modes.copy()
            changed[index] = changed[index].replace('mtp=0', 'mtp=1')
            with self.subTest(index=index), self.assertRaises(ValueError):
                ordinary(changed, ['--no-mtp'])

    def test_shape_and_save_protection(self):
        for prefix, logical, blocks in [(4074, 161087488, 94), (8191, 258621440, 104),
                                         (45049, 1131880448, 204), (45055, 1132003328, 204)]:
            with self.subTest(prefix=prefix):
                self.assertEqual(V['dimensions'](prefix)[:2], (logical, blocks))
        for prefix, limit in [(4074, 92), (45049, 85)]:
            last_page = (V['dimensions'](prefix)[0] * limit // 100 // 4096) * 4096
            self.assertFalse(V['size_miss']({prefix: last_page}, prefix, limit))
            self.assertTrue(V['size_miss']({prefix: last_page + 4096}, prefix, limit))

    def test_record_lengths_and_integrity(self):
        self.assertEqual(V['snapshot'](SAVE, 4074, False), 140513280)
        for stored in [4096, 120815616, 140513281, 161091584]:
            with self.subTest(stored=stored), self.assertRaises(ValueError):
                V['snapshot'](SAVE.replace('140513280', str(stored)), 4074, False)
        for bad in [HIT, SAVE + ' extra', SAVE.replace('4074', '4075'),
                    SAVE.replace('94', '95'), SAVE.replace('161087488', '140513280')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                V['snapshot'](bad, 4074, False)

    def test_restore_count_and_handoff(self):
        records = V['records']
        meta = dict(waves=[WAVE], packed=[SAVE, HIT, HIT])
        self.assertEqual(records(meta, rows()), {4074: 140513280})
        for packed in [[HIT, SAVE, HIT], [SAVE, HIT], [SAVE, HIT, HIT, HIT],
                       [SAVE, HIT, HIT.replace('140513280', '140509184')]]:
            with self.subTest(packed=packed), self.assertRaises(ValueError):
                records(dict(meta, packed=packed), rows())
        for waves in [[], [WAVE, WAVE], [WAVE.replace('request=a', 'request=b')],
                      [WAVE.replace('140513280', '161087488')],
                      [WAVE.replace('events=5', 'events=4')],
                      [WAVE.replace('committed=1', 'committed=0')],
                      [WAVE.replace('1571.', '2000.')]]:
            with self.subTest(waves=waves), self.assertRaises(ValueError):
                records(dict(meta, waves=waves), rows())

    def test_storage_does_not_lower_admission_or_allow_wrong_scope(self):
        meta = dict(waves=[WAVE], packed=[SAVE, HIT, HIT])
        for field, value in [('source', 'session'), ('error', 'miss'), ('layout', 'draft'),
                             ('prefix', 4075), ('ms', 4000.), ('disk_bytes', 140513280)]:
            invalid = rows()
            invalid[0]['cache'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                V['records'](meta, invalid)
        invalid = rows()
        invalid[0]['cache'][0]['ms'] = 1250.
        with self.assertRaises(ValueError):
            V['records'](meta, invalid)
