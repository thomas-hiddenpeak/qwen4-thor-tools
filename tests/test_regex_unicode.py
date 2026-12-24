from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import regex_unicode as u


class RegexUnicode(unittest.TestCase):
    def test_parse(self):
        text = r"""pub const PERL_WORD: &'static [(char, char)] =
        &[('\0', '\n'), ('\'', '\\'), ('Ω', '\u{1f600}')];"""
        self.assertEqual(u.ranges(text), {"word": ((0, 10), (39, 92), (937, 128512))})
        self.assertEqual(list(u.folds("('K', &['k', 'K']),")), [(75, 107), (75, 8490)])

    def test_boundaries(self):
        self.assertEqual(u.merged([(7, 8), (1, 4), (2, 6)]), ((1, 8),))
        self.assertEqual(list(u.assigned([(2, 0xd7ff)])), [(0, 1), (0xe000, 0x10ffff)])
        self.assertEqual(list(u.assigned([(0, 0x10ffff)])), [])

    def test_order_and_deduplication(self):
        a = {"b": ((1, 2),), "a": ((1, 2),)}
        x = u.render(a, [(65, 97)])
        self.assertEqual(x, u.render(dict(reversed(list(a.items()))), [(65, 97)]))
        self.assertEqual(x.count(b"{1, 2}"), 1)
        self.assertIn(b'{"b", 0, 1}', x)

    def test_reject_changed_source_and_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "age.rs").write_bytes(b"unexpected")
            output = root / "result"
            with self.assertRaisesRegex(ValueError, "age.rs"):
                u.convert(root, output)
            self.assertFalse(output.exists())
            output.write_bytes(b"original")
            with patch.object(u, "load", return_value={"case_folding_simple.rs": ""}), \
                    patch.object(u, "properties", return_value={}):
                with self.assertRaises(FileExistsError):
                    u.convert(root, output)
            self.assertEqual(output.read_bytes(), b"original")
