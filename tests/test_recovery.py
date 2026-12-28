"""The offline reference and every first-send symbol must work outside the engine."""
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'tools/recovery.py'
TABLES = CLI.with_name('recovery_index')
BETA = '/responses/{response_id}?beta=true'
NODE = 'node-6.34.0'
PYTHON = 'python-2.8.1'


def run(*args, script=CLI):
    return subprocess.run([sys.executable, '-ISB', script, *args], cwd=script.parent,
                          capture_output=True, text=True, timeout=20)


def read(*args, **options):
    command = run(*args, **options)
    command.check_returncode()
    return json.loads(command.stdout)


def query(method, path, sdk=NODE):
    return read('--method', method, '--path', path, '--sdk', sdk)


def rows(name):
    with (TABLES / (name + '.csv')).open(newline='') as table:
        return {(r['method'], r['target'], r['sdk']): r for r in csv.DictReader(table)}


class Recovery(unittest.TestCase):
    def test_isolated_usage_and_incomplete_or_changed_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / CLI.name
            shutil.copyfile(CLI, script)
            tables = script.parent / TABLES.name
            shutil.copytree(TABLES, tables)
            summary = read('--summary', script=script)['summary']
            self.assertEqual((summary['official_methods'], summary['extension_methods']), (231, 8))
            self.assertEqual((summary['beta_rows'], summary['beta_observations']), (42, 2114))
            self.assertEqual((summary['first_send_rows'], summary['paired_reads']), (120, 1420))
            self.assertEqual(sorted(p.name for p in script.parent.iterdir()), [CLI.name, TABLES.name])
            for table in tables.glob('*.csv'):
                original = table.read_bytes()
                for value in (None, original + b'\n'):
                    if value is None:
                        table.unlink()
                    else:
                        table.write_bytes(value)
                    failed = run('--summary', script=script)
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertEqual(failed.stdout, '')
                table.write_bytes(original)

    def test_exhaustive_joins(self):
        dump = read('--dump')
        self.assertEqual(dump['publication_revision'], 794)
        contracts, errors, guide = rows('sdk'), rows('errors'), rows('guide')
        self.assertEqual((len(contracts), len(errors), len(guide)), (1434, 84, 120))
        self.assertEqual(len(dump['records']), len(contracts))
        readings = observations = 0
        for item in dump['records']:
            row = item['contract']
            key = row['method'], row['target'], row['sdk']
            self.assertEqual(contracts.pop(key), row)
            self.assertEqual(errors.pop(key, None), item['responses_errors'])
            advice = guide.pop(key, None)
            self.assertEqual(advice, item['first_send'])
            self.assertIs(item['original_result_confirmed'], False)
            self.assertIs(item['automatic_retry'], False)
            observations += int(row['observations'])
            after = item['read_after_loss']
            if advice and advice['get_target']:
                self.assertEqual(after['target'], advice['get_target'])
                self.assertIs(after['current_state_only'], True)
                readings += after['paired_observations']
            else:
                self.assertIsNone(after)
        self.assertFalse(contracts or errors or guide)
        self.assertEqual((observations, readings), (9150, 1420))

    def test_get_is_current_state_only(self):
        deletion = query('delete', BETA)
        self.assertEqual(deletion['read_after_loss'], dict(
            target='/v1' + BETA, sdk_access='generic', current_state_only=True,
            paired_observations=15, total_get_observations=110))
        ordinary = query('DELETE', '/v1/responses/{response_id}')
        self.assertIsNone(ordinary['first_send'])
        self.assertIsNone(ordinary['read_after_loss'])
        self.assertNotEqual(ordinary['responses_errors'], deletion['responses_errors'])
        ev = query('POST', '/evals/{eval_id}/runs/{run_id}/cancel', PYTHON)
        self.assertEqual(ev['first_send']['cancelled_status'], 'canceled')
        batch = query('POST', '/batches/{batch_id}/cancel', PYTHON)
        self.assertEqual(batch['first_send']['cancelled_status'], 'cancelled')
        search = query('POST', '/vector_stores/{vector_store_id}/search')
        self.assertEqual(search['first_send']['resend_risk'], 'new_search_may_extend_retention')

    def test_hints_and_missing_observations_do_not_grant_recovery(self):
        upload = query('POST', '/v1/uploads/{upload_id}/complete')
        self.assertTrue(upload['first_send']['newer_completed_upload_evidence'])
        self.assertEqual(upload['first_send']['next_step'], 'unconfirmed')
        self.assertIsNone(upload['read_after_loss'])
        for suffix in ('', '?beta=true'):
            compact = query('POST', '/responses/compact' + suffix)
            self.assertEqual(compact['first_send']['next_step'], 'no_result_receipt')
            self.assertIsNone(compact['read_after_loss'])
        agents = query('GET', '/agents', PYTHON)
        self.assertEqual(agents['contract']['observations'], '0')
        self.assertIsNone(agents['first_send'])

    def test_invalid_or_ambiguous_arguments_never_fall_back(self):
        normal = ['--method', 'DELETE', '--path', BETA, '--sdk', NODE]
        for path in (BETA.replace('{response_id}', 'resp_private'), BETA + '&beta=true',
                     BETA.replace('true', 'false'), BETA + '#', '/v1/v1' + BETA,
                     ' ' + BETA, '/responses/{response_id}/', ''):
            command = run(*normal[:3], path, *normal[4:])
            self.assertEqual((command.returncode, command.stdout), (2, ''))
            self.assertNotIn('resp_private', command.stderr)
        for args in ([], normal[:-2], normal[:-1] + ['node-0'], normal + ['--summary'],
                     normal + ['--path', '/agents'], ['--meth', *normal[1:]],
                     normal + ['--unknown=private'], normal + ['--guide']):
            command = run(*args)
            self.assertEqual((command.returncode, command.stdout), (2, ''))
            self.assertNotIn('private', command.stderr)

    def test_initial_sends_exist_in_this_checkout(self):
        guide = read('--guide')['records']
        sizes = Counter()
        python, node = {}, {}
        for item in guide:
            advice = item['first_send']
            sizes[advice['method'], advice['target']] += 1
            self.assertEqual(advice['direct_delivery'], 'source_checkout')
            self.assertEqual(advice['direct_phase'], 'send_and_check_once')
            self.assertEqual(advice['automatic_retry'], 'no')
            self.assertEqual(advice['original_result_receipt'], 'no')
            symbols = advice['direct_first_send'].split()
            is_python = advice['sdk'].startswith('python-')
            self.assertEqual(len(symbols), 2 if is_python else 1)
            for relative in symbols:
                name, symbol = relative.split(':')
                path = ROOT / name
                if is_python:
                    if path not in python:
                        python[path] = {f.name: type(f) for f in ast.parse(path.read_bytes()).body
                                        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))}
                    expected = ast.AsyncFunctionDef if symbol.endswith('_async') else ast.FunctionDef
                    self.assertIs(python[path][symbol], expected)
                else:
                    node.setdefault(path.as_uri(), []).append(symbol)
                    self.assertIn('export declare function ' + symbol,
                                  path.with_suffix('.d.mts').read_text())
        self.assertEqual(Counter(sizes.values()), {6: 20})
        subprocess.run(['node', '--input-type=module', '-e', """
            import assert from 'node:assert/strict';
            for (const [file, symbols] of Object.entries(JSON.parse(process.argv[1]))) {
              const client = await import(file);
              for (const symbol of symbols) assert.equal(typeof client[symbol], 'function', symbol);
            }
        """, json.dumps(node)], cwd=ROOT, check=True, timeout=20)
