import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import meteor_ref
import prepare_meteor_lexicon


class Words:
    @staticmethod
    def find(word):
        return {'auto': 7}.get(word)

    @staticmethod
    def synonyms(word):
        return {7} if word == 'car' else set()


class Meteor(unittest.TestCase):
    def compare(self, a, b, budget=8388608):
        row = dict(input=a, reference=b, meteor_work_budget=budget)
        return meteor_ref.evaluate(meteor_ref.request(json.dumps(row).encode()), Words())

    def test_stems_synonyms_cost_and_order(self):
        self.assertEqual(self.compare('blue car', 'blue auto', 285),
                         dict(over_budget=False, work=285, score=0.9375))
        self.assertEqual(self.compare('blue cars', 'blue auto')['score'], 0.9375)
        self.assertEqual(self.compare('Skies', 'sky')['score'], 0.5)
        self.assertEqual(self.compare('red green', 'green red')['score'], 0.5)
        self.assertEqual(self.compare('red green', 'blue auto')['score'], 0)

    def test_request_and_word_bounds(self):
        self.assertEqual(self.compare('blue car', 'blue auto', 284),
                         dict(over_budget=True, score=None, work=0))
        self.assertFalse(self.compare('İ'*128, 'a')['over_budget'])
        self.assertTrue(self.compare('İ'*129, 'a')['over_budget'])
        self.assertTrue(self.compare('x '*65537, '')['over_budget'])
        for line in (b'{}', b'null', b'broken',
                     b'{"input":"a","reference":"b","meteor_work_budget":true}',
                     b'{"input":42,"reference":"b","meteor_work_budget":3}'):
            with self.assertRaises(ValueError):
                meteor_ref.request(line)

    def test_unverified_sources_never_overwrite(self):
        with tempfile.TemporaryDirectory() as path:
            target = Path(path)/'private'
            target.write_bytes(b'invalid')
            with self.assertRaises(ValueError):
                meteor_ref.load_table(target)
            with self.assertRaises(ValueError):
                prepare_meteor_lexicon.save(target, b'bad')
            for name, extra in [('meteor_ref.py', []),
                                ('prepare_meteor_lexicon.py', [target])]:
                result = subprocess.run([sys.executable, '-IB', ROOT/'tools'/name,
                                         target, *extra], cwd=path, capture_output=True,
                                        input=b'{}', timeout=15)
                self.assertEqual(result.returncode, 2)
                self.assertIn(b'unexpected WordNet', result.stderr)
            self.assertEqual(target.read_bytes(), b'invalid')
