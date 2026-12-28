"""Compose an offline, detached qualification checkout from two committed trees.

Never run a transferred program here. Never modify the engine's index, branch
or working files. The generated child commit belongs only to the local test
workspace. Its first parent is the original engine revision.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = '020d6b9b64521c2de5171b73578774c6e4e2c06f'
FIRST_TRANSFER = '28d4da614860afe7bede705d4f6cb333391649c5'
MANIFEST = 'engine/sources.tsv'
WORKFLOWS = ('.github/workflows/change-checks.yml', '.github/workflows/host-checks.yml')
PIN = re.compile(rb'(?m)^ +repository: thomas-hiddenpeak/qwen4-thor-tools\n +ref: ([0-9a-f]{40})$')
LANGUAGE = re.compile(
    r'\.(?:py|js|mjs|cjs|mts|ts|tsx|jsx|sh|bash|pyi|pl|ps1|rb|lua|go|rs|java|php|swift|R|ipynb)'
    r'(?:\.(?:txt|in))?(?:\.gz)?$')
SUPPORT = frozenset((
    'tools/serve_protocol/package.json', 'tools/serve_protocol/package-lock.json',
    'tools/serve_protocol/requirements-schema.txt', 'tools/application_service/requirements-sdk.txt',
    # The pre-v29 dispatcher contains its Python bootstrap in a raw string.
    'src/service/service_cli.cpp',
))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(root, *args, data=None, env=None):
    return subprocess.check_output(['git', '-C', str(root), '--no-replace-objects', *args],
                                   input=data, env=env)


def revision(root, ref):
    return git(root, 'rev-parse', '--verify', '--end-of-options', ref + '^{commit}').decode().strip()


def entries(root, ref):
    result = {}
    for line in git(root, 'ls-tree', '-rz', '--full-tree', ref).split(b'\0'):
        if line:
            header, name = line.split(b'\t', 1)
            mode, _, oid = header.decode().split()
            result[os.fsdecode(name)] = (mode, oid)
    return result


def source_path(path):
    return path in SUPPORT or LANGUAGE.search(path) is not None


@dataclass(frozen=True)
class Member:
    mode: str
    oid: str
    digest: str
    path: str
    source: str


def parse(raw):
    items = {}
    for line in raw.decode().splitlines():
        row = Member(*line.split('\t'))
        path = PurePosixPath(row.path)
        require(path.parts and path.parts[0] in ('tools', 'tests', 'docs', 'src')
                and '..' not in path.parts and '.git' not in path.parts
                and row.path == str(path) and '\\' not in row.path and '\0' not in row.path
                and source_path(row.path), 'Unexpected entry in development manifest')
        require(row.source in (row.path, 'engine/' + row.path)
                and row.mode in ('100644', '100755') and row.path not in items
                and re.fullmatch('[0-9a-f]{40}', row.oid)
                and re.fullmatch('[0-9a-f]{64}', row.digest), 'Invalid mapping for ' + row.path)
        items[row.path] = row
    require(items and list(items) == sorted(items), 'Expected a sorted nonempty manifest')
    return items


def verify_blobs(root, records):
    """Hash each distinct blob once. Do not trust an exported path or a working copy."""
    unique = {}
    for row in records:
        require(unique.setdefault(row.oid, row.digest) == row.digest, 'Inconsistent shared blob')
    with subprocess.Popen(['git', '-C', str(root), '--no-replace-objects', 'cat-file', '--batch'],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        try:
            for oid, digest in unique.items():
                reader.stdin.write(oid.encode() + b'\n')
                reader.stdin.flush()
                header = reader.stdout.readline().split()
                require(len(header) == 3 and header[:2] == [oid.encode(), b'blob'],
                        'Missing development source ' + oid)
                data = reader.stdout.read(int(header[2]))
                require(reader.stdout.read(1) == b'\n' and sha256(data).hexdigest() == digest,
                        'Development source changed ' + oid)
        finally:
            reader.stdin.close()
        require(reader.wait() == 0, 'Could not read development blobs')


def manifest(tools, ref):
    require(revision(tools, ref) == ref, 'Expected the pinned tools commit')
    tree = entries(tools, ref)
    raw = git(tools, 'show', ref + ':' + MANIFEST)
    items = parse(raw)
    for row in items.values():
        require(tree.get(row.source) == (row.mode, row.oid), 'Source or mode differs: ' + row.source)
    imported = {p for p in tree if p.startswith('engine/') and p != MANIFEST}
    require(imported == {r.source for r in items.values() if r.source.startswith('engine/')},
            'Unlisted source in engine/')
    verify_blobs(tools, items.values())
    print(f'Tools {ref} verified {len(items)} paths, manifest {sha256(raw).hexdigest()}',
          file=sys.stderr)
    return items


def check_origin(engine, items):
    tree = entries(engine, ORIGIN)
    expected = {name: value for name, value in tree.items() if source_path(name)}
    require(expected == {p: (r.mode, r.oid) for p, r in items.items()},
            'The original engine source inventory differs')
    verify_blobs(engine, items.values())
    print(f'Engine {ORIGIN} matched {len(expected)} original paths and modes', file=sys.stderr)


def pin(engine, revision_id):
    pins = []
    for workflow in WORKFLOWS:
        matches = PIN.findall(git(engine, 'show', revision_id + ':' + workflow))
        require(len(matches) == 1, 'Expected one pinned tools checkout in ' + workflow)
        pins.append(matches[0].decode())
    require(pins[0] == pins[1], 'The PR and phase workflows must use the same tools')
    return pins[0]


def transfer(tools, engine, items):
    """Supply just the selected blobs when the engine clone has shallow history."""
    oids = sorted({r.oid.encode() for r in items.values()})
    inventory = git(engine, 'cat-file', '--batch-check', data=b'\n'.join(oids) + b'\n')
    missing = [line.split()[0] for line in inventory.splitlines() if line.endswith(b' missing')]
    if missing:
        data = git(tools, 'pack-objects', '--stdout', '--no-reuse-delta', '--window=0',
                   data=b'\n'.join(missing) + b'\n')
        git(engine, 'index-pack', '--stdin', data=data)
    verify_blobs(engine, items.values())


def compose(engine, commit, tools, tool_commit, items):
    """Only add missing paths. Neither the old nor the new side may mask a tracked file."""
    require(pin(engine, commit) == tool_commit, 'Check out the tools revision pinned by the engine')
    original = entries(engine, commit)
    unexpected = sorted(p for p in original if source_path(p))
    require(not unexpected, 'Interpreted or legacy source in engine: ' + ', '.join(unexpected[:5]))
    additions = {p: (row.mode, row.oid) for p, row in items.items()}
    data = b''.join(f'{mode} {oid}\t{path}\0'.encode() for path, (mode, oid) in additions.items())
    transfer(tools, engine, items)
    with tempfile.TemporaryDirectory() as temp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temp) / 'index'))
        git(engine, 'read-tree', commit, env=env)
        git(engine, 'update-index', '-z', '--add', '--index-info', env=env, data=data)
        tree = git(engine, 'write-tree', env=env).decode().strip()
    require(entries(engine, tree) == original | additions, 'Unexpected combined tree')
    timestamp = git(engine, 'show', '-s', '--format=%ct', commit).decode().strip()
    env = os.environ.copy()
    for role in ('AUTHOR', 'COMMITTER'):
        env[f'GIT_{role}_NAME'] = 'Q4T local qualification'
        env[f'GIT_{role}_EMAIL'] = 'qualification@example.invalid'
        env[f'GIT_{role}_DATE'] = timestamp + ' +0000'
    message = f'Local qualification only\n\nEngine {commit}\nTools {tool_commit}\n'
    child = git(engine, 'commit-tree', tree, '-p', commit, data=message.encode(), env=env).decode().strip()
    print(f'Engine {commit} + tools {tool_commit} -> local qualification {child}', file=sys.stderr)
    return child


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true', help='verify the committed tools inventory')
    action.add_argument('--check-origin', action='store_true', help='also compare the first transfer with the pre-split engine')
    action.add_argument('--output', type=Path, help='new detached directory under .q4t-work/')
    action.add_argument('--revisions', action='store_true', help='prepare local objects for disposable CI only')
    parser.add_argument('--engine', type=Path, help='engine Git checkout')
    parser.add_argument('--ref', default='HEAD', help='committed engine ref')
    parser.add_argument('--base', help='also compose the comparison base for the PR selector')
    args = parser.parse_args()
    tools = revision(ROOT, 'HEAD')
    require(git(ROOT, 'show', tools + ':tools/engine_workspace.py') == Path(__file__).read_bytes(),
            'Use the committed workspace builder')
    current = manifest(ROOT, tools)
    if args.check:
        return
    if not args.engine:
        parser.error('--engine PATH is required')
    engine = args.engine.resolve(strict=True)
    require(Path(os.fsdecode(git(engine, 'rev-parse', '--show-toplevel').strip())) == engine,
            'Expected the engine checkout root')
    if args.check_origin:
        check_origin(engine, manifest(ROOT, FIRST_TRANSFER))
        return
    if args.output:
        output = args.output.resolve()
        # A checkout on a scratch volume still needs its own build directory.
        # An outer .q4t-work must not authorize writes into the source tree.
        scope = output.relative_to(engine) if output.is_relative_to(engine) else output
        require('.q4t-work' in scope.parent.parts and not os.path.lexists(args.output)
                and not os.path.lexists(output),
                'Use a fresh destination under .q4t-work/')
    ref = revision(engine, args.ref)
    result = [compose(engine, ref, ROOT, tools, current)]
    if args.base:
        base = revision(engine, args.base)
        if base == ORIGIN:
            check_origin(engine, manifest(ROOT, FIRST_TRANSFER))
            result.append(base)
        else:
            old = pin(engine, base)
            records = current if old == tools else manifest(ROOT, old)
            result.append(compose(engine, base, ROOT, old, records))
    if args.output:
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        git(engine, 'worktree', 'add', '--quiet', '--detach', str(output), result[0])
        require(revision(output, 'HEAD^') == ref, 'Unexpected workspace parent')
    print(*result)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f'Workspace check failed: {error}')
