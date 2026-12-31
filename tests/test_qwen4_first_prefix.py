"""First chunk publication, ordinary decoding and entry criteria."""

from pathlib import Path
import runpy
import unittest

V = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       'engine/docs/evidence/qwen4-35b-first-prefix-20270101/verify.py'))


def marker(prefix, request):
    early, total = {4074: (151360512, 161087488), 4095: (151807488, 161579008)}[prefix]
    return (f'[prefix-waves] request={request} prefix={prefix} events=5 early_bytes={early} '
            f'disk_bytes={total} wait_ms=138.712 committed=1 saved=1')


class FirstChunk(unittest.TestCase):
    def test_measured_and_quality_prefixes(self):
        for prefix in [4074, 4095]:
            line = marker(prefix, 'id')
            self.assertGreater(V['wave'](line, 'id', prefix, 140.), 151807488)
            for key, value in [
                    ('request=id', 'request=else'), ('events=5', 'events=4'),
                    (f'prefix={prefix}', 'prefix=1024'), ('early_bytes=1', 'early_bytes=2'),
                    ('disk_bytes=1', 'disk_bytes=0'), ('wait_ms=138', 'wait_ms=145'),
                    ('wait_ms=138.712', 'wait_ms=nan'), ('committed=1', 'committed=0'),
                    ('saved=1', 'saved=0'), ('saved=1', 'saved=1 extra')]:
                with self.subTest(prefix=prefix, value=value), self.assertRaises(ValueError):
                    V['wave'](line.replace(key, value), 'id', prefix, 140.)

    def test_publication_per_request(self):
        events = [marker(4095, key) for key in 'abc']
        rows = [dict(response_id=key, actual_input=4096, ttft=2.,
                     cache=[dict(event='save', prefix=4095, error='none',
                                 disk_bytes=161583104, ms=200.)]) for key in 'abc']
        V['quality_waves']({'waves': events}, rows)
        V['quality_waves']({'waves': []}, [])
        for lines in (events[1:], events[::-1], events + events[:1], events[:1] * 3):
            with self.assertRaises(ValueError):
                V['quality_waves']({'waves': lines}, rows)
        for field, value in [('ms', 2001.), ('ms', 137.), ('error', 'aborted'),
                             ('disk_bytes', 155000000), ('prefix', 4074), ('event', 'restore')]:
            save = dict(rows[0]['cache'][0], **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                V['quality_waves']({'waves': events}, [dict(rows[0], cache=[save])] + rows[1:])

    def test_absolute_limit_in_addition_to_relative_gains(self):
        def rows():
            return [dict(length=n, prompt_sha256='a' * 64, output_sha256='b' * 64,
                         ttft=5., decode_tps=100., latency=20.)
                    for n in (1024, 4096) for _ in range(3)]
        before, after = rows(), rows()
        for row in after:
            row.update(ttft=3.5, decode_tps=102., latency=19.)
        self.assertFalse(V['pilot_decision'](before, after)[1])
        after[3]['ttft'] = 3.682722
        self.assertEqual(V['pilot_decision'](before, after)[1],
                         [(4096, 'cold full-control limit')])
        after[3]['ttft'] -= .000001
        after[1]['decode_tps'] = after[2]['decode_tps'] = 101.99
        self.assertEqual(V['pilot_decision'](before, after)[1], [(1024, 'decode')])

    def test_untimed_diagnostics(self):
        tags = [V[key] for key in ('PILOT', 'AUDIT', 'NUMERIC', 'MATRIX')]
        for tag in tags + ([V['NATURAL']] if 'NATURAL' in V else []):
            cmd = V['expected_command'](tag, '8123')
            flags = [s for s in cmd if s.startswith('Q4T_')]
            value = 'check' if tag == V['AUDIT'] else '1'
            self.assertEqual(flags, ['Q4T_STUDY_GDN_PAIR=' + value])
            self.assertEqual(cmd[-2:], ['--port', '8123'])
        with self.assertRaises(ValueError):
            V['PREVIOUS']['check_study']({'study': [V['PREVIOUS']['STUDY']],
                                          'audit': ['diagnostic']}, False)

    def test_no_speculation(self):
        modes = V['PRIOR']['OLD']['MODES']
        for args, lines in [
                ([], modes), (['--no-mtp', '--mtp'], modes),
                (['--no-mtp'], modes[:1]),
                (['--no-mtp'], [modes[0], modes[1].replace('mtp=0', 'mtp=1')])]:
            with self.subTest(args=args, lines=lines), self.assertRaisesRegex(
                    ValueError, 'speculation'):
                V['check_model']({'server': {'argv': args}}, {'lines': lines}, 0)

    def test_rebuild_normalization_is_narrow(self):
        digest, note = '7' * 64, b'build-note'
        info = {'protocol': digest, 'build_id': note.hex(), 'size': 75}
        data = digest.encode() + note + b'x'
        normalized = V['normalized'](data, info)
        self.assertEqual(normalized, b'0' * 64 + bytes(10) + b'x')
        self.assertNotEqual(normalized, V['normalized'](data[:-1] + b'y', info))
        for invalid in (data[:-1], data.replace(note, b'0' * 10), data + data):
            with self.assertRaises(ValueError):
                V['normalized'](invalid, info)

    def test_injected_error_cannot_stand_in_for_partial_write(self):
        original = ['barriers', 'ranges', 'faults', 'PASS short writes']
        actual = original[:3] + [
            'PASS pre-I/O worker failures before and after commit',
            'PASS pwrite returned 4096/8192 before and after commit, '
            'unpublished, zero bytes charged after release']
        V['partial_writes'](original, actual)
        for lines in [original, actual[:-1], actual[:-1] + [actual[-1].replace('4096', '0')]]:
            with self.assertRaises(ValueError):
                V['partial_writes'](original, lines)
