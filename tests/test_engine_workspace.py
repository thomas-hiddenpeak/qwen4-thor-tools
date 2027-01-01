"""Offline tests for combining reviewed sources without polluting a native checkout."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import engine_workspace as workspace


class Workspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = workspace.revision(ROOT, 'HEAD')
        cls.members = workspace.manifest(ROOT, cls.ref)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.engine = Path(folder.name).resolve() / '.q4t-work' / 'engine'
        self.engine.mkdir(parents=True)
        self.git('init', '-q')
        self.git('config', 'user.name', 'offline fixture')
        self.git('config', 'user.email', 'offline@example.invalid')
        for name in workspace.WORKFLOWS:
            self.pin(name, self.ref)
        (self.engine / 'host.cpp').write_text('int main() {}\n')
        self.base = self.commit()

    def git(self, *args):
        return workspace.git(self.engine, *args)

    def pin(self, name, ref):
        path = self.engine / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(f'  repository: thomas-hiddenpeak/qwen4-thor-tools\n  ref: {ref}\n')

    def commit(self):
        self.git('add', '.')
        self.git('commit', '-qm', 'fixture')
        return workspace.revision(self.engine, 'HEAD')

    def compose(self, head):
        with contextlib.redirect_stderr(io.StringIO()):
            return workspace.compose(self.engine, head, ROOT, self.ref, self.members)

    def test_qualification_preserves_original_and_comparison(self):
        self.assertEqual(len(self.members), 7365)
        self.assertIn('docs/evidence/qwen4-35b-repair-reuse-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefill-handoff-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-hc-prefetch-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-strict-cost-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-repair-rows-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-operand-order-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-ordered-prefix-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-screen-outputs-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-screen-inputs-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-panels-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-bf16-prefix-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-first-prefix-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-pair-feed-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-conv-window-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-hc-feed-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-pair-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-known-rows-20270101/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-compact-rows-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-wide-repair-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-view-capacity-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-read-deadline-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-read-overlap-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-restore-waits-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-split-mask-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-qsa-order-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-slot-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-panel-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-row-pair-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-live-keys-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-waits-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-waves-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-area-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-short-index-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-groups-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-norm-read-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-rect-tile-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-save-latency-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-row-scratch-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-decode-timeline-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-qsa-heads-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-channel-slab-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-kv-stride-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-forward-timing-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-shadow-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-vocab-planes-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-stripe-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-hc-split-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-xor-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-plane-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-hc-stage-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-queue-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-peak-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-mix-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-direct-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-scan-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-store-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-route-pack-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-quadstage-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-burst-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-layer-save-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-projection-store-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-reduce-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-io-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-ordered-stages-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-prefix-reserve-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-vocab-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-projection-band-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-row-lead-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-sector-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-tiles-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdn-layout-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-hc-row-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-rounding-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-balance-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-arena-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-writecheck-20261231/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-overlap-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-moein-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-joint-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-gdnrow-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-inject-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-staging-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-quad-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-hc-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-speed-20261230/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-perf-20261229/verify.py', self.members)
        self.assertIn('docs/evidence/qwen4-35b-20261229/verify.py', self.members)
        self.assertIn('docs/evidence/nvfp4-managed-20261229/verify.py', self.members)
        self.assertIn('docs/evidence/nvfp4-device-20261229/verify.py', self.members)
        self.assertIn('docs/evidence/managed-model-binding-20261229/verify.py', self.members)
        self.assertIn('docs/evidence/flash-nvfp4-20261229/verify.py', self.members)
        self.assertIn('docs/evidence/serve-projection-20261228/verify.py', self.members)
        self.assertIn('docs/evidence/serve-cpu-contract-20261228/verify.py', self.members)
        self.assertIn('docs/evidence/serve-paired-stores-20261223/run_reopens_v2.py.txt.gz', self.members)
        base = self.compose(self.base)
        self.assertEqual(self.git('rev-parse', base + '^').decode().strip(), self.base)
        self.assertEqual(self.git('status', '--porcelain'), b'')
        self.assertFalse((self.engine / 'tools').exists())
        self.assertEqual(workspace.revision(self.engine, 'HEAD'), self.base)
        (self.engine / 'host.cpp').write_text('int main() {return 1;}\n')
        head = self.commit()
        view = self.compose(head)
        self.assertEqual(self.git('diff', '--name-only', base, view), b'host.cpp\n')
        self.assertEqual(self.git('diff', '--name-only', head, view).decode().splitlines(),
                         sorted(self.members))
        self.assertEqual(self.git('status', '--porcelain'), b'')
        self.assertEqual(self.compose(head), view)

    def test_disagreement_and_wrong_revision_stop_before_transfer(self):
        for index, name in enumerate(workspace.WORKFLOWS):
            self.pin(name, '1' * 40)
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.compose(self.commit())
        self.assertFalse((self.engine / 'tools').exists())

    def test_reintroduced_source_or_legacy_bootstrap_cannot_be_shadowed(self):
        paths = ('tools/ci/serve_handoff.py', 'src/service/service_cli.cpp',
                 'src/server/workspace_shell.js', 'docs/example.sh', 'tools/extra.py.in',
                 'docs/evidence/example/reopen.py.txt.gz')
        for name in paths:
            with self.subTest(name=name):
                path = self.engine / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('conflict')
                with self.assertRaisesRegex(ValueError, 'source in engine'):
                    self.compose(self.commit())
                self.assertEqual(path.read_text(), 'conflict')
                path.unlink()

    def test_manifest_rejects_escape_changed_mode_missing_and_duplicate(self):
        first = next(iter(self.members.values()))
        text = '\t'.join([first.mode, first.oid, first.digest, first.path, first.source]) + '\n'
        for edit in (text + text, text.replace(first.mode, '120000'),
                     text.replace(first.path, 'tools/../foreign.py'),
                     text.replace(first.source, 'engine/another.py'), '',
                     text.replace(first.digest, 'broken')):
            with self.assertRaises(ValueError):
                workspace.parse(edit.encode())
        changed = workspace.parse(text.replace(first.digest, 'f' * 64).encode())
        with self.assertRaisesRegex(ValueError, 'source changed'):
            workspace.verify_blobs(ROOT, changed.values())

    def test_explicit_worktree_and_destination_protection(self):
        out = self.engine / '.q4t-work/test'
        cmd = [sys.executable, '-IB', str(ROOT/'tools/engine_workspace.py'),
               '--engine', str(self.engine), '--output', str(out)]
        run = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(), workspace.revision(out, 'HEAD'))
        self.assertEqual(workspace.revision(out, 'HEAD^'), self.base)
        self.assertEqual(workspace.git(out, 'status', '--porcelain'), b'')
        lock = ('rev-parse', '--path-format=absolute', '--git-common-dir')
        self.assertEqual(workspace.git(out, *lock), self.git(*lock))
        self.assertEqual(self.git('status', '--porcelain'), b'?? .q4t-work/\n')
        self.assertFalse((self.engine / 'tools').exists())
        empty = out.parent / 'empty'
        empty.mkdir()
        link = out.parent / 'dangling'
        link.symlink_to('missing')
        for target in (out, self.engine / 'wrong', link, out.parent / 'missing/../empty'):
            result = subprocess.run(cmd[:-1] + [str(target)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, target)
            self.assertIn('fresh destination', result.stderr)
        self.assertEqual(list(empty.iterdir()), [])
        self.assertTrue(link.is_symlink())
        self.git('worktree', 'remove', str(out))
        external = self.engine.parent / 'separate'
        run = subprocess.run(cmd[:-1] + [str(external)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(workspace.revision(external, 'HEAD^'), self.base)
        self.git('worktree', 'remove', str(external))


if __name__ == '__main__':
    unittest.main()
