"""Exercise both CLI and module imports without a local engine or installed SDK."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ApplicationClients(unittest.TestCase):
    def test_isolated_commands_ignore_unrelated_working_directory(self):
        with tempfile.TemporaryDirectory() as cwd:
            for filename in ('agent_tools_demo.py', 'project_query.py', 'tool_recovery.py'):
                with self.subTest(filename=filename):
                    script = ROOT / 'tools/examples' / filename
                    run = subprocess.run([sys.executable, '-ISB', script, '--help'],
                                         cwd=cwd, capture_output=True, text=True, check=True)
                    self.assertIn('--directory', run.stdout)
            self.assertEqual(list(Path(cwd).iterdir()), [])

    def test_node_application_clients(self):
        clean = {k: v for k, v in os.environ.items() if k not in ('NODE_OPTIONS', 'NODE_PATH')}
        cases = ['tests/test_files_client.mjs', 'tests/test_legacy_tools.mjs',
                 'tests/test_project_profile.mjs']
        cases.extend(sorted((ROOT / 'tests/direct').glob('test_*.mjs')))
        subprocess.run(['node', '--test', *cases], cwd=ROOT, env=clean, check=True)
