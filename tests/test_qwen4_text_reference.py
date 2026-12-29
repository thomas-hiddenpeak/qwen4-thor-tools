"""Check the optional text reference without CUDA or actual model files."""
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
AVAILABLE = all(find_spec(name) for name in ('torch', 'tiktoken', 'safetensors'))
if AVAILABLE:
    import torch
    import qwen4_text_reference as ref
    import qwen4_text_boundaries as boundaries


@unittest.skipUnless(AVAILABLE, "optional CPU numerical prerequisites")
class Numerical(unittest.TestCase):
    def test_e2m1_round_to_even_and_sign(self):
        xs = [.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.]
        want = [0., 1., 1., 2., 2., 4., 4., 6.]
        x = torch.tensor(xs + [-a for a in xs])
        self.assertEqual(ref.quantize(x, 1.).tolist(), want + [-a for a in want])
        self.assertEqual(ref.quantize(torch.zeros(16), 1.).sum(), 0)
        self.assertTrue(torch.equal(ref.quantize(x * .5, .5), ref.quantize(x, 1.)))

    def test_nibble_order_and_group_scales(self):
        w = torch.tensor([[0x91, 0x72, 0xab, 0x3f] * 4], dtype=torch.uint8)
        values = ref.unpack(w, torch.tensor([[1., 2.]]))
        group = [.5, -.5, 1., 6., -1.5, -1., -6., 1.5] * 2
        self.assertEqual(values.tolist(), [group + [2*v for v in group]])

    def test_invalid_inputs(self):
        for s in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                ref.quantize(torch.ones(16), s)
        for x in (torch.ones(17), torch.full((16,), float('nan'))):
            with self.assertRaises(ValueError):
                ref.quantize(x, 1.)
        for invalid in (torch.zeros(2), torch.full((3,), float('inf'))):
            with self.assertRaises(ValueError):
                ref.relative(invalid, torch.ones(3))
        with self.assertRaises(ValueError):
            ref.relative(torch.ones(3), torch.zeros(3))
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "partial"
            file.write_bytes(bytes(15))
            with self.assertRaises(ValueError):
                ref.native(file, (4, 2))

    def test_independent_decode_required(self):
        with tempfile.TemporaryDirectory() as d:
            capture = Path(d)
            (capture / "decode.bf16").write_bytes(bytes(4))
            with self.assertRaises(FileNotFoundError):
                boundaries.check_replay(capture, 2)
            replay = capture / "replay.bf16"
            replay.write_bytes(b"bad!")
            with self.assertRaises(ValueError):
                boundaries.check_replay(capture, 2)
            replay.write_bytes(bytes(4))
            boundaries.check_replay(capture, 2)
            with self.assertRaises(ValueError):
                boundaries.check_replay(capture, 3)

    def test_causality_and_reset(self):
        spans = [101] * 16
        ids = list(ref.row_ids([5, 9, ref.EOS, 5], [11, 17, 19], spans, [0]*16))
        self.assertEqual(ids[0], ids[3])
        self.assertNotEqual(ids[1], ids[0])
        self.assertEqual(ids[1][0], ((9 * 11) ^ (5 * 17)) % 101)
        self.assertEqual(ids[1][8], ((9 * 11) ^ (5 * 17) ^ (ref.EOS * 19)) % 101)
        seq = torch.arange(6.).reshape(-1, 1)
        weights = torch.ones(1, 1, 4)
        self.assertTrue(torch.equal(ref.conv(seq, weights, 3)[:4],
                                    ref.conv(seq[:4], weights, 3)))

    def test_rounded_router_requires_set_order_and_weights(self):
        x = torch.ones(1, 1)
        w = torch.tensor([6., 5., 4., 3., 2., 1., .5, .5, -1.])[:, None]
        ids = torch.arange(8).view(1, -1)
        p = w[:8].T.softmax(1)
        self.assertEqual(boundaries.routes(x, w, ids, p), [])
        for wrong in (ids.flip(1), ids + 1, torch.tensor([[0, 1, 2, 3, 4, 5, 7, 6]])):
            with self.assertRaises(ValueError):
                boundaries.routes(x, w, wrong, p)
        for wrong_p in (p.flip(1), p * .9, p + float('nan')):
            with self.assertRaises(ValueError):
                boundaries.routes(x, w, ids, wrong_p)

    def test_only_adjacent_code_near_boundary(self):
        x = torch.ones(1, 1)
        w = torch.tensor([4.015626, 3., 2., 1., 0., -.5, -1., -2., -3.])[:, None]
        ids = torch.arange(8).view(1, -1)
        scores = w[:8].T.clone()
        scores[0, 0] = 4.
        p = scores.softmax(1)
        self.assertEqual(len(boundaries.routes(x, w, ids, p)), 1)
        for value in (4.027, 4.046876):
            w[0, 0] = value
            with self.assertRaises(ValueError):
                boundaries.routes(x, w, ids, p)

    def test_independent_layer_and_decode_limits(self):
        item = {k: {'prefill': 0., 'decode': .005} for k in
                ('trunk', 'attention', 'moe', 'mix', 'mix_moe', 'combine')}
        result = dict(head_l2=[.001, .001], layers=[item])
        boundaries.limits(result)
        item['attention']['decode'] = .02
        with self.assertRaises(ValueError):
            boundaries.limits(result)
        item['attention']['decode'] = .001
        item['trunk']['prefill'] = .051
        with self.assertRaises(ValueError):
            boundaries.limits(result)
