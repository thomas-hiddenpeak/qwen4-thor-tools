"""Exercise quality input sizing without a tokenizer or a model."""
from pathlib import Path
import runpy
import unittest


fit_prompt = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               'engine/tools/evalscope/prepare_quality.py'))['fit_prompt']


class QualitySizing(unittest.TestCase):
    def test_original_exact_prompt_has_priority(self):
        calls = []

        def render(start, size, split):
            calls.append((start, size, split))
            return f'original {size}', size + 95

        self.assertEqual(fit_prompt(1024, .1, render, '1024-10'), 'original 929')
        self.assertEqual(calls, [(0, 874, 87), (0, 929, 92)])

    def test_cycle_restarts_from_next_record_at_same_depth(self):
        calls = []

        def render(start, size, split):
            calls.append((start, size))
            self.assertEqual(split, int(.5 * size))
            if start == 0:
                return 'unaligned', {874: 969, 929: 1023, 930: 1025}[size]
            return 'aligned', size + 95

        self.assertEqual(fit_prompt(1024, .5, render, '1024-50'), 'aligned')
        self.assertEqual(calls, [(0, 874), (0, 929), (0, 930), (1, 874), (1, 929)])

    def test_no_approximate_length_or_unbounded_retries(self):
        calls = []

        def render(start, size, split):
            calls.append((start, size, split))
            return 'off by one', 4095

        with self.assertRaisesRegex(RuntimeError, '4096-90'):
            fit_prompt(4096, .9, render, '4096-90')
        self.assertEqual(len(calls), 64)
