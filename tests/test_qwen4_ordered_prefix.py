"""Negative tests for non-speculative inference and staged prefix accounting."""

from copy import deepcopy
from pathlib import Path
import runpy
import struct
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-ordered-prefix-20270101/verify.py'))
PREFIX, LOGICAL = 204799, 4916658176
EARLY, TAIL = 3096743936, 622604288
STORED = EARLY + TAIL
MARKER = (f'[prefix-kv] request=first prefix={PREFIX} ready=200704 blocks=490 '
          f'early_bytes={EARLY} tail_bytes={TAIL} early_ms=12480.786 tail_ms=452.654 saved=1')
SAVE = (f'[prefix-bf16] restore=0 rows={PREFIX} blocks=654 '
        f'logical={LOGICAL} stored={STORED}')


def example():
    event = dict(event='save', prefix=PREFIX, layout='target', source='shared',
                 disk_bytes=LOGICAL, ms=12933.440, error='none')
    return dict(length=204800, actual_input=204800, cache=[event], response_id='first')


def elf(note, protocol):
    blob = bytearray(512)
    blob[:6] = b'\x7fELF\x02\x01'
    blob[18:20] = b'\xb7\0'
    struct.pack_into('<Q', blob, 32, 64)
    struct.pack_into('<HH', blob, 54, 56, 1)
    struct.pack_into('<IIQQQQQQ', blob, 64, 4, 0, 128, 0, 0, 36, 36, 4)
    struct.pack_into('<III', blob, 128, 4, 20, 3)
    blob[140:144] = b'GNU\0'
    blob[144:164] = note * 20
    blob[256:320] = protocol.encode()
    return bytes(blob)


class OrderedPrefix(unittest.TestCase):
    def test_strict_execution(self):
        modes = dict.fromkeys(['study', 'single', 'single_check', 'output', 'output_check',
                               'audit'], [])
        V['strict'](modes, {})
        for key in modes:
            with self.subTest(key=key), self.assertRaises(ValueError):
                V['strict']({**modes, key: ['on']}, {})
        with self.assertRaises(ValueError):
            V['strict'](modes, {'Q4T_FLAG': '1'})

    def test_early_extent(self):
        def check(markers):
            return V['staged'](markers, [example()], 'long', {PREFIX: STORED})

        self.assertEqual(check([MARKER]), (EARLY, TAIL, 12480.786, 452.654))
        for old, new in [('first', 'last'), ('204799', '204788'), ('200704', '196608'),
                         ('490', '491'), (str(EARLY), str(EARLY - 4096)),
                         (str(TAIL), str(TAIL + 4096)), ('452.654', '452.650'),
                         ('12480.786', '0.000'), ('saved=1', 'saved=0')]:
            with self.subTest(field=old), self.assertRaises(ValueError):
                check([MARKER.replace(old, new)])
        for markers in [[], [MARKER, MARKER], [MARKER + ' padding']]:
            with self.assertRaises(ValueError):
                check(markers)
        unaligned = MARKER.replace(str(EARLY), str(EARLY + 1)).replace(str(TAIL), str(TAIL - 1))
        with self.assertRaises(ValueError):
            check([unaligned])

    def test_charge_and_visibility(self):
        data = example()
        for key, value in [('disk_bytes', STORED), ('error', 'timeout'), ('source', 'session'),
                           ('layout', 'draft'), ('event', 'restore'), ('ms', 452.654)]:
            changed = deepcopy(data)
            changed['cache'][0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                V['staged']([MARKER], [changed], 'long', {PREFIX: STORED})
        hit = example()
        hit['cache'][0]['event'] = 'restore'
        restore = SAVE.replace('restore=0', 'restore=1')

        def replay(packed):
            return V['records'](dict(packed=packed, waves=[]), [data, hit, hit])

        self.assertEqual(replay([SAVE, restore, restore]), {PREFIX: STORED})
        for packed in [[SAVE, restore], [restore, SAVE, restore],
                       [SAVE, restore, restore.replace(str(STORED), str(STORED + 4096))]]:
            with self.assertRaises(ValueError):
                replay(packed)
        self.assertFalse(V['size_miss']({PREFIX: STORED}, PREFIX, 85))
        self.assertTrue(V['size_miss']({PREFIX: LOGICAL}, PREFIX, 85))

    def test_identity_only(self):
        old, new = '1' * 64, '2' * 64
        before, after = elf(b'a', old), elf(b'b', new)

        def check(candidate):
            return V['compare_elf'](before, candidate, old, new)

        info = check(after)
        self.assertEqual((info['id_offset'], info['protocol_offset']), (144, 256))
        for pos in (18, 200, 257, 511):
            bad = bytearray(after)
            bad[pos] ^= 1
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                check(bytes(bad))
        with self.assertRaises(ValueError):
            check(after + b'\0')
