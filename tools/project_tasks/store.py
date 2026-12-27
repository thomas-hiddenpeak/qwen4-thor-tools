"""Private receipt primitives from Qwen4-Thor. See clients.json for provenance."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat

from tools.project_tasks.errors import ContractError

ROOT = Path(__file__).resolve().parents[2]
MAX_WIRE_BYTES = 1024 * 1024


def require(value, message, *, code="contract_violation"):
    if not value:
        raise ContractError(message, code)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def private(path, directory=False):
    info = Path(path).lstat()
    require((stat.S_ISDIR(info.st_mode) if directory else
             stat.S_ISREG(info.st_mode) and info.st_nlink == 1) and
            info.st_uid == os.getuid() and
            stat.S_IMODE(info.st_mode) == (0o700 if directory else 0o600),
            "private local object required: " + str(path), code="unsafe_path")
    return info


def local(path):
    path = Path(os.path.abspath(path))
    require(path.is_relative_to(ROOT / ".q4t-work") or
            path.is_relative_to(ROOT / "build"), "use build or .q4t-work", code='unsafe_path')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        require(not current.is_symlink(), "symlink path refused", code='unsafe_path')
    return path


def sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_new(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600)
    with os.fdopen(fd, "wb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    sync(Path(path).parent)


@contextmanager
def lock(path, *, exclusive=True):
    before = private(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        require((before.st_dev, before.st_ino) ==
                (os.fstat(fd).st_dev, os.fstat(fd).st_ino), "lock changed")
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) |
                    fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)
