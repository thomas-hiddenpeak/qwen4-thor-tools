"""Private CPU probe lifetime and override contracts for direct test runs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.serve_protocol import build_probe as probe


class ProtocolGeneration(unittest.TestCase):
    """Use the real module with no model, CUDA or C++ compilation."""

    def setUp(self):
        build = probe.ROOT / 'build'
        build.mkdir(exist_ok=True)
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(dir=build)))

    def test_same_headers_and_project_only_meteor_options(self):
        module = probe.ROOT / 'cmake/ChatProtocolIdentity.cmake'
        subprocess.run(['cmake', '-P', module], cwd=self.work, check=True, timeout=60)
        (self.work / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.25)
project(protocol_check NONE)
include("${MODULE}")
get_source_file_property(flags "${Q4T_PROTOCOL_ROOT}/src/server/eval_meteor.cpp" COMPILE_OPTIONS)
if(NOT "-ffp-contract=off" IN_LIST flags)
  message(FATAL_ERROR "METEOR needs its per-source floating point option")
endif()
''')
        subprocess.run(['cmake', '-S', '.', '-B', 'project', f'-DMODULE={module}'],
                       cwd=self.work, check=True, timeout=60)
        generated = Path('generated/q4t/server')
        script = self.work / generated
        project = self.work / 'project' / generated
        self.assertEqual(sorted(p.name for p in script.iterdir()),
                         sorted(p.name for p in project.iterdir()))
        for name in ('chat_protocol_identity.h', 'responses_item_types_data.h', 'eval_meteor.h'):
            self.assertGreater((script / name).stat().st_size, 0)
        for header in script.iterdir():
            with self.subTest(header=header.name):
                self.assertTrue(header.read_bytes() == (project / header.name).read_bytes())

    def test_script_rejects_changed_meteor_corpus(self):
        # Only the disposable input tree has a different WordNet table.
        root = self.work / 'fixture'
        shutil.copytree(probe.ROOT / 'cmake', root / 'cmake')
        for path in ('src', 'include', 'tools', 'third_party/quickjs'):
            (root / path).parent.mkdir(exist_ok=True)
            (root / path).symlink_to(probe.ROOT / path, target_is_directory=True)
        corpus = root / 'third_party/wordnet/meteor-3.0.zlib'
        corpus.parent.mkdir()
        corpus.write_bytes(b'invalid test corpus')
        run = subprocess.run(['cmake', '-P', root / 'cmake/ChatProtocolIdentity.cmake'],
                             cwd=self.work, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('METEOR WordNet table differs from the pinned corpus', run.stderr)
        self.assertFalse((self.work / 'generated/q4t/server/eval_meteor.h').exists())


class DriverProbeTests(unittest.TestCase):
    def test_explicit_probe_is_never_replaced(self):
        with patch.object(probe, 'build_probe') as build:
            for source, key in probe.PROBE_VARIABLES.items():
                for supplied in ('/explicit/probe', '/missing/probe', ''):
                    with self.subTest(source=source, value=supplied), \
                            patch.dict(os.environ, {key: supplied}, clear=True):
                        self.assertEqual(probe.driver_probe(self, probe.ROOT/source), supplied)
            build.assert_not_called()

    def test_case_owns_only_its_temporary_build(self):
        owner = unittest.TestCase()
        self.addCleanup(owner.doCleanups)
        source = 'tools/serve_custom_tools/test_acceptance.py'
        with patch.dict(os.environ, {'Q4T_CHAT_INPUT_PROBE': '/unrelated'}, clear=True), \
                patch.object(probe, 'build_probe', side_effect=lambda d: Path(d)/'contract_probe') as build:
            binary = probe.driver_probe(owner, probe.ROOT/source)
            build.assert_called_once()
            self.assertTrue(binary.parent.is_dir())
            self.assertEqual(binary.parent.parent, probe.ROOT/'build')
        owner.doCleanups()
        self.assertFalse(binary.parent.exists())

    def test_compiler_failure_propagates_and_cleans_up(self):
        with patch.object(probe, 'build_probe', side_effect=subprocess.CalledProcessError(1, 'compiler')) as build:
            with self.assertRaises(subprocess.CalledProcessError):
                with probe.temporary_probe():
                    self.fail('an unsuccessful build must not supply a probe')
            self.assertFalse(Path(build.call_args.args[0]).exists())

    def test_tokenizer_preflight_never_uses_the_chat_probe(self):
        with patch.object(probe, 'build_probe') as build, self.assertRaises(KeyError):
            probe.driver_probe(self, probe.ROOT/'tools/serve_schema_v2/test_media.py')
        build.assert_not_called()
