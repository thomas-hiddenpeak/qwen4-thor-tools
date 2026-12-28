"""Read-only pin selection over two disposable histories."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import engine_evidence as evidence
import engine_workspace as workspace


class SourcesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.engine, self.tools = (Path(temp.name) / n for n in ('engine', 'tools'))
        for repo in (self.engine, self.tools):
            repo.mkdir()
            workspace.git(repo, 'init', '-q')
            workspace.git(repo, 'config', 'user.name', 'evidence fixture')
            workspace.git(repo, 'config', 'user.email', 'fixture@example.invalid')
        self.base = self.commit(self.engine)
        origin = patch.object(workspace, 'ORIGIN', self.base)
        origin.start()
        self.addCleanup(origin.stop)
        self.path = 'docs/evidence/example/verify.py'
        self.sources = evidence.Sources(self.engine, self.tools)
        self.first = self.tools_pin(b'raise AssertionError("do not execute")')
        self.initial = self.pin(self.first)

    def commit(self, repo):
        workspace.git(repo, 'add', '-A')
        workspace.git(repo, 'commit', '-q', '--allow-empty', '-m', 'local evidence')
        return workspace.revision(repo, 'HEAD')

    def tools_pin(self, content, *, wrong=False):
        source = 'engine/' + self.path
        path = self.tools / source
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
        oid = workspace.git(self.tools, 'hash-object', source).decode().strip()
        digest = 'a' * 64 if wrong else sha256(content).hexdigest()
        (self.tools / workspace.MANIFEST).write_text(
            f'100644\t{oid}\t{digest}\t{self.path}\t{source}\n')
        return self.commit(self.tools)

    def pin(self, requested, phase=None):
        for name, value in zip(workspace.WORKFLOWS, (requested, phase or requested)):
            file = self.engine / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_text(f'  repository: thomas-hiddenpeak/qwen4-thor-tools\n  ref: {value}\n')
        return self.commit(self.engine)

    def test_original_and_current_pins_survive_checkout_changes(self):
        second = self.tools_pin(b'changed')
        new = self.pin(second)
        (self.tools / 'engine' / self.path).write_bytes(b'ignored worktree change')
        self.assertEqual(self.sources(self.base), {})
        self.assertEqual(self.sources(new)[self.path].digest, sha256(b'changed').hexdigest())
        self.assertNotEqual(self.sources(self.initial)[self.path], self.sources(new)[self.path])
        self.assertEqual(self.sources.pins, {self.base: None, self.initial: self.first, new: second})

    def test_missing_or_mixed_pins_do_not_use_current_sources(self):
        with self.assertRaisesRegex(ValueError, 'same tools'):
            self.sources(self.pin(self.first, '2' * 40))
        with self.assertRaises(subprocess.CalledProcessError):
            self.sources(self.pin('3' * 40))
        for name in workspace.WORKFLOWS:
            (self.engine / name).write_text('# no pin\n')
        with self.assertRaisesRegex(ValueError, 'pinned'):
            self.sources(self.commit(self.engine))

    def test_bad_digest_and_composed_source_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.sources(self.pin(self.tools_pin(b'changed', wrong=True)))
        (self.engine / 'tools').mkdir()
        (self.engine / 'tools/reintroduced.py').write_text('')
        with self.assertRaisesRegex(ValueError, 'native engine revision'):
            self.sources(self.pin(self.first))
