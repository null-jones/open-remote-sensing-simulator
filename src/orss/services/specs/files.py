"""Reading spec files and the files they reference, safely.

A referenced file is opened once, component by component from its base
directory with ``O_NOFOLLOW``, so no symbolic link (anywhere in the path) is
followed and nothing can be swapped between a check and the read. It is opened
non-blocking (a FIFO cannot stall the reader), ``fstat``-ed, required to be a
regular file, and read through the same descriptor, at most
:data:`~orss.services.specs.serialization.MAX_DOCUMENT_BYTES` + 1 bytes.

Every failure is an :class:`FileProblem` with a stable issue code and a message,
so callers can report it at the path of the reference.
"""

import errno
import os
import stat
from pathlib import Path

from orss.specs.codes import IssueCode

__all__ = ["FileProblem", "read_regular_file", "read_relative_file"]

_BASE_FLAGS = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


class FileProblem(Exception):  # noqa: N818 - carries an issue, not an error condition name
    """Why a file could not be read: an issue code and a sentence."""

    def __init__(self, code: IssueCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _explain(exc: OSError, name: str) -> FileProblem:
    if exc.errno in (errno.ELOOP, errno.EMLINK):
        return FileProblem(
            IssueCode.INVALID_PATH,
            f"{name!r} is or passes through a symbolic link; referenced files must be regular "
            "files inside the document's directory",
        )
    if exc.errno in (errno.ENOENT, errno.ENOTDIR):
        return FileProblem(IssueCode.REFERENCE_NOT_FOUND, f"there is no file {name!r}")
    if exc.errno == errno.ENAMETOOLONG:
        return FileProblem(
            IssueCode.INVALID_PATH, f"{name[:80]!r} is too long for this file system"
        )
    return FileProblem(
        IssueCode.REFERENCE_NOT_FOUND,
        f"cannot read {name[:120]!r}: {exc.strerror or type(exc).__name__}",
    )


def _is_symlink(directory: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _explain_at(exc: OSError, directory: int, part: str, relative: str) -> FileProblem:
    """Explain a failure to open ``part`` in ``directory``, recognising symbolic links."""
    if _is_symlink(directory, part):
        return _explain(OSError(errno.ELOOP, "symbolic link"), relative)
    return _explain(exc, relative)


def _read_fd(fd: int, name: str, limit: int) -> bytes:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise FileProblem(IssueCode.INVALID_PATH, f"{name!r} is not a regular file")
    chunks: list[bytes] = []
    remaining = limit
    while remaining > 0:
        chunk = os.read(fd, min(remaining, 1 << 20))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_regular_file(path: Path, limit: int) -> bytes:
    """Read at most ``limit`` bytes of a regular file the caller named (symlinks followed).

    Raises :class:`FileProblem` for a missing file, a directory, a FIFO or a device.
    """
    try:
        fd = os.open(path, _BASE_FLAGS | _NONBLOCK)
    except OSError as exc:
        raise _explain(exc, path.name) from None
    try:
        return _read_fd(fd, path.name, limit)
    except OSError as exc:  # pragma: no cover - read errors after a successful open are rare
        raise _explain(exc, path.name) from None
    finally:
        os.close(fd)


def read_relative_file(base_dir: Path, relative: str, limit: int) -> bytes:
    """Read a file named by a validated relative POSIX path, never following a symlink.

    ``relative`` must already satisfy the path rule (no ``..``, no empty or ``.``
    components). Raises :class:`FileProblem`.
    """
    parts = relative.split("/")
    if os.open not in os.supports_dir_fd or not _NOFOLLOW:  # pragma: no cover - Windows
        target = base_dir.joinpath(*parts)
        if target.is_symlink() or not target.resolve().is_relative_to(base_dir.resolve()):
            raise FileProblem(
                IssueCode.INVALID_PATH, f"{relative!r} leaves the document's directory"
            )
        return read_regular_file(target, limit)
    try:
        directory = os.open(base_dir, _BASE_FLAGS | _DIRECTORY)
    except OSError as exc:
        raise _explain(exc, str(base_dir)) from None
    try:
        for part in parts[:-1]:
            try:
                child = os.open(part, _BASE_FLAGS | _DIRECTORY | _NOFOLLOW, dir_fd=directory)
            except OSError as exc:
                raise _explain_at(exc, directory, part, relative) from None
            os.close(directory)
            directory = child
        try:
            fd = os.open(parts[-1], _BASE_FLAGS | _NOFOLLOW | _NONBLOCK, dir_fd=directory)
        except OSError as exc:
            raise _explain_at(exc, directory, parts[-1], relative) from None
        try:
            return _read_fd(fd, relative, limit)
        finally:
            os.close(fd)
    finally:
        os.close(directory)
