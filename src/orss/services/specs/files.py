"""Reading spec files and the files they reference, safely.

A referenced file is opened once, component by component from its base
directory with ``O_NOFOLLOW``, so no symbolic link (anywhere in the path) is
followed and nothing can be swapped between a check and the read. It is opened
non-blocking (a FIFO cannot stall the reader), ``fstat``-ed, required to be a
regular file, and read through the same descriptor, at most
:data:`~orss.services.specs.serialization.MAX_DOCUMENT_BYTES` + 1 bytes.

After a component opens, its spelling is compared with the directory's real entry, so a
reference that differs only in letter case (``Scenes/Flat_Site.yaml`` for
``scenes/flat_site.yaml``, which a case-insensitive file system such as macOS's default
opens) is reported as ``path_case_mismatch``: the bundle would fail on Linux.

Limit: a *hard link* inside the directory to a file outside it cannot be told from an
ordinary file (it is a second name for the same data) and is followed. Only symbolic
links are detected. Keep untrusted bundles on a file system where you control the links.

Every failure is an :class:`FileProblem` with a stable issue code and a message,
so callers can report it at the path of the reference.
"""

import errno
import os
import stat
from pathlib import Path

from orss import _os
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


def _short(name: str) -> str:
    return name if len(name) <= 120 else name[:119] + "\u2026"


def _explain(exc: OSError, name: str) -> FileProblem:
    name = _short(name)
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


def _case_problem(directory: int | Path, part: str, relative: str) -> FileProblem | None:
    """A problem if ``part`` is not spelled exactly like its entry in ``directory``.

    A case-sensitive file system never opens a misspelled name, so a cheap probe
    (the name with its letter case swapped) skips the directory scan there.
    """
    swapped = part.swapcase()
    if swapped == part:
        return None
    try:
        if isinstance(directory, Path):
            (directory / swapped).lstat()
        else:
            os.stat(swapped, dir_fd=directory, follow_symlinks=False)
    except OSError:
        return None
    with os.scandir(directory) as entries:
        names = [entry.name for entry in entries if entry.name.casefold() == part.casefold()]
    if part in names or not names:
        return None
    return FileProblem(
        IssueCode.PATH_CASE_MISMATCH,
        f"{_short(relative)!r} spells {part[:60]!r} with different letter case than the file "
        f"system's {names[0][:60]!r}; use the exact case so the bundle also loads on "
        "case-sensitive systems (Linux)",
    )


def _read_fd(fd: int, name: str, limit: int) -> bytes:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise FileProblem(IssueCode.INVALID_PATH, f"{_short(name)!r} is not a regular file")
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
        if isinstance(exc, PermissionError) and path.is_dir():  # Windows
            raise FileProblem(
                IssueCode.INVALID_PATH, f"{_short(path.name)!r} is not a regular file"
            ) from None
        raise _explain(exc, path.name) from None
    try:
        return _read_fd(fd, path.name, limit)
    except OSError as exc:  # pragma: no cover - read errors after a successful open are rare
        raise _explain(exc, path.name) from None
    finally:
        os.close(fd)


def _read_by_path(base_dir: Path, parts: list[str], relative: str, limit: int) -> bytes:
    """:func:`read_relative_file` where files cannot be opened relative to a directory
    (Windows): each component is checked by its path before the file is opened, so a
    component swapped in between is not caught."""
    target = base_dir
    for part in parts:
        parent, target = target, target / part
        try:
            os.lstat(target)
        except OSError as exc:
            raise _explain(exc, relative) from None
        if _os.is_link_path(target) or target.is_junction():
            raise _explain(OSError(errno.ELOOP, "symbolic link"), relative)
        if (problem := _case_problem(parent, part, relative)) is not None:
            raise problem
    if not target.resolve().is_relative_to(base_dir.resolve()):
        raise FileProblem(
            IssueCode.INVALID_PATH, f"{_short(relative)!r} leaves the document's directory"
        )
    return read_regular_file(target, limit)


def read_relative_file(base_dir: Path, relative: str, limit: int) -> bytes:
    """Read a file named by a validated relative POSIX path, never following a symlink.

    ``relative`` must already satisfy the path rule (no ``..``, no empty or ``.``
    components). Raises :class:`FileProblem`.

    Limits: a hard link inside ``base_dir`` to a file outside it cannot be detected and is
    followed (only symbolic links are refused); a component whose letter case differs from the
    directory's real entry is ``path_case_mismatch``.
    """
    parts = relative.split("/")
    if os.open not in os.supports_dir_fd or not _NOFOLLOW:  # pragma: no cover - Windows
        return _read_by_path(base_dir, parts, relative, limit)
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
            problem = _case_problem(directory, part, relative)
            os.close(directory)
            directory = child
            if problem is not None:
                raise problem
        try:
            fd = os.open(parts[-1], _BASE_FLAGS | _NOFOLLOW | _NONBLOCK, dir_fd=directory)
        except OSError as exc:
            raise _explain_at(exc, directory, parts[-1], relative) from None
        try:
            problem = _case_problem(directory, parts[-1], relative)
            if problem is not None:
                raise problem
            return _read_fd(fd, relative, limit)
        finally:
            os.close(fd)
    finally:
        os.close(directory)
