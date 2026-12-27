"""Reproduce or check a pinned client package from this tools repository.

The trusted input is a reviewed tools commit. The verify and publish routines
come from the MIT-licensed engine tools/ci/client_handoff.py at the delivery
recorded in clients.json. No server checkout or installed SDK is used.
"""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
READER = (
    'LICENSE',
    'tools/examples/chat_client.py',
    'tools/examples/deadline_http.py',
    'tools/examples/js/chat_client.mjs',
    'tools/examples/js/node_transport.mjs',
    'tools/serve_responses/stream_client.d.mts',
    'tools/serve_responses/stream_client.mjs',
    'tools/serve_responses/stream_client.py',
)
FOLLOWUP = ('LICENSE',) + tuple(
    f'tools/serve_responses/{module}.{suffix}'
    for module in ('stream_client', 'tool_input_recovery', 'write_client')
    for suffix in ('d.mts', 'mjs', 'py')
)
TITLE = tuple(dict.fromkeys(READER + FOLLOWUP + (
    'tools/examples/response_project_title.py',
    'tools/examples/js/response_project_title.mjs',
)))
LOOKUP = READER + (
    'tools/examples/project_records.py',
    'tools/examples/response_project_receipt.py',
    'tools/examples/js/response_project_receipt.mjs',
    'tools/examples/js/response_project_store.py',
    'tools/project_tasks/errors.py',
    'tools/project_tasks/store.py',
)
PACKAGES = {
    'lookup': ('q4t-release-lookup.tar.gz', LOOKUP),
    'reader': ('q4t-chat-responses-handoff.tar.gz', READER),
    'followup': ('q4t-responses-tool-followup.tar.gz', FOLLOWUP),
    'title': ('q4t-responses-project-title.tar.gz', TITLE),
}


def git(root, *args):
    return subprocess.check_output(['git', '-C', root, *args])


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def archive(root, commit, sources):
    # Preserve the pinned tree layout, modes and timestamps in every checkout.
    data = git(root, '-c', 'tar.umask=0002', 'archive', '--format=tar',
               '--mtime=2000-01-01T00:00:00Z', commit + '^{tree}', '--', *sources)
    return subprocess.check_output(['gzip', '-n', '-6'], input=data,
                                   env={k: v for k, v in os.environ.items() if k != 'GZIP'})


def verify_archive(stream, digest, sources):
    if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
        raise ValueError('Archive SHA-256 does not match the verified delivery')
    # Check the compressed bytes before opening. Never extract to the filesystem.
    seen = set()
    directories = {str(p) for name in sources for p in Path(name).parents if p != Path('.')}
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode='r:gz') as members:
        for item in members:
            if item.isdir() and item.name in directories:
                continue
            if not item.isfile() or item.name not in sources or item.name in seen:
                raise ValueError(f'Unexpected archive member {item.name!r}')
            if hashlib.file_digest(members.extractfile(item), 'sha256').hexdigest() != sources[item.name]:
                raise ValueError(f'Client file differs from source {item.name!r}')
            seen.add(item.name)
    if seen != sources.keys():
        raise ValueError('Incomplete standalone client archive')


def publish(root, data, digest, package):
    directory = root / 'build' / 'clients' / digest
    if directory.resolve() != directory:
        raise ValueError('Refusing a redirected client output directory')
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / package
    # A concurrent or interrupted invocation must not overwrite an existing copy.
    with tempfile.NamedTemporaryFile(dir=directory) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            os.link(tmp.name, target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file() or digest_file(target) != digest:
                raise ValueError(f'Refusing to replace {target}') from None
    return target


def verify_files(directory, sources):
    """Check only the listed files in a stable extraction or source tree."""
    # The paths come from the fixed client allowlist. Open each component
    # relative to the previous directory, never following an application link.
    if not directory:
        raise ValueError('Expected a client directory')
    flags = os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as opened:
        root = os.open(Path(directory), flags | os.O_DIRECTORY)
        opened.callback(os.close, root)
        parents = {Path('.'): root}
        for name, expected in sorted(sources.items()):
            path = Path(name)
            for folder in reversed(path.parents):
                if folder not in parents:
                    fd = os.open(folder.name, flags | os.O_DIRECTORY, dir_fd=parents[folder.parent])
                    opened.callback(os.close, fd)
                    parents[folder] = fd
            parent = parents[path.parent]
            info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o111:
                raise ValueError(f'Expected a non-executable regular client file {name!r}')
            fd = os.open(path.name, flags | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, 'rb') as stream:
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode) or not os.path.samestat(info, before):
                    raise ValueError(f'Client file changed while opening {name!r}')
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                after = os.fstat(fd)
                if (digest != expected or before.st_ctime_ns != after.st_ctime_ns
                        or after.st_mode & 0o111):
                    raise ValueError(f'Client file differs from the selected delivery {name!r}')


def run(root, profile, *, check=None, check_files=None):
    if check is not None and check_files is not None:
        raise ValueError('Choose either an archive or a directory')
    commit = git(root, 'rev-parse', '--verify', 'HEAD').decode().strip()
    record = json.loads(git(root, 'show', commit + ':clients.json'))
    filename, paths = PACKAGES[profile]
    sources = {path: record['files'][path] for path in paths}
    digest = record['archives'][profile]['sha256']
    if (set(record['files']) != set(TITLE).union(LOOKUP)
            or set(record['archives']) != set(PACKAGES)
            or any(not re.fullmatch('[0-9a-f]{64}', h) for h in (digest, *sources.values()))):
        raise ValueError('Invalid committed client manifest')
    result = dict(commit=commit, engine_source=record['engine_source'], profile=profile,
                  files=len(sources), expected_archive_sha256=digest)
    if check_files is not None:
        verify_files(check_files, sources)
        return dict(result, directory=str(check_files), archives_checked=False)
    if check is not None:
        if check.is_symlink() or not check.is_file():
            raise ValueError('Expected a regular archive file')
        with check.open('rb') as stream:
            verify_archive(stream, digest, sources)
        path = check
    else:
        verify_files(root, sources)
        data = archive(root, commit, sources)
        verify_archive(io.BytesIO(data), digest, sources)
        path = publish(root, data, digest, filename)
    return dict(result, archive=str(path), archives_checked=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument('--tool-followup', dest='profile', action='store_const', const='followup')
    profiles.add_argument('--project-title', dest='profile', action='store_const', const='title')
    profiles.add_argument('--release-lookup', dest='profile', action='store_const', const='lookup')
    parser.set_defaults(profile='reader')
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--build', action='store_true', help='Write under build/clients/<sha256>/')
    actions.add_argument('--check', type=Path, metavar='ARCHIVE', help='Check compressed bytes and contents')
    actions.add_argument('--check-files', metavar='DIRECTORY', help='Check listed files in a stable directory')
    args = parser.parse_args()
    try:
        result = run(ROOT, args.profile, check=args.check, check_files=args.check_files)
    except (OSError, KeyError, ValueError, TypeError, tarfile.TarError, subprocess.CalledProcessError) as err:
        parser.error(str(err))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
