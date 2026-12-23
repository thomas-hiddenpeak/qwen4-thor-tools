"""Numerical and CLI contracts for optional offline fixture builders."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import video_processor_ref as video
import vision_processor_ref as image


class ProcessorTests(unittest.TestCase):
    def test_grid_and_resize(self):
        for rgb, expected in [(image.gen_image_a(), (256, 256)),
                              (image.gen_image_b(), (224, 320))]:
            self.assertEqual(image.smart_resize(*rgb.shape[:2]), expected)
        with self.assertRaises(ValueError):
            image.smart_resize(1, 201)

    def test_block_major(self):
        rgb = np.zeros((32, 64, 3), np.float32)
        rgb[16:, :16, 0] = 1
        matrix, gh, gw = image.manual_patchify_blockmajor(rgb, 32, 64)
        self.assertEqual((gh, gw, matrix.shape), (2, 4, (8, 1536)))
        blocks = matrix.reshape(8, 3, 2, 16, 16)
        np.testing.assert_array_equal(blocks[:, :, 0], blocks[:, :, 1])
        np.testing.assert_array_equal(blocks[:, 0, 0, 0, 0], [-1,-1,1,-1,-1,-1,-1,-1])

    def test_video_inputs(self):
        frames = video.make_frames(4, 5, 224, 320)
        self.assertEqual(frames.shape, (5, 224, 320, 3))
        self.assertEqual(frames.dtype, np.uint8)
        np.testing.assert_array_equal(frames, video.make_frames(4, 5, 224, 320))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "processor.json"
            config = dict(video_processor_type="Qwen3VLVideoProcessor",
                          size={"longest_edge": 25165824, "shortest_edge": 4096},
                          patch_size=16, temporal_patch_size=2, merge_size=2,
                          image_mean=[0.5]*3, image_std=[0.5]*3)
            path.write_text(json.dumps(config))
            self.assertEqual(video.metadata(path)["merge_size"], 2)
            (path.parent / "alias").symlink_to(path.parent, target_is_directory=True)
            for subdir in ["data", "alias/data"]:
                output = path.parent / subdir
                result = subprocess.run(
                    [sys.executable, "-IB", ROOT / "tools/video_processor_ref.py",
                     "--config", path, "--output", output], capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"outside the processor metadata directory", result.stderr)
                self.assertFalse(output.exists())
            path.write_text(json.dumps(dict(config, patch_size=8)))
            with self.assertRaises(ValueError):
                video.metadata(path)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            entry = ROOT / "tools" / "vision_processor_ref.py"
            result = subprocess.run([sys.executable, "-IB", entry, "--output", directory],
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"FileExistsError", result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])
