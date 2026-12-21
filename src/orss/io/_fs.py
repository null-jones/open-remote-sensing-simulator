"""File-system safety: atomic writes and untrusted-file opening.

Writers:

* the target is ``directory / name``; ``directory`` must exist and is resolved once (any
  symlinks in it are followed at that moment and never again); ``name`` must be a single
  plain file name (:data:`FILE_NAME_PATTERN`), so nothing can be written outside
  ``directory``;
* a target that is a symlink is refused, even with ``overwrite=True``; a target of the
  wrong kind (a file where a directory is written, or the reverse) is refused;
* output is built in a hidden temporary sibling (``.<name>.<random>.tmp``) and renamed into
  place; on any failure, including ``KeyboardInterrupt``, the temporary output is removed and
  an existing target is left untouched;
* without ``overwrite`` an existing target is never replaced: files are committed with a
  hard link (which fails if the name exists), directories with a rename that fails onto a
  non-empty directory, so of two concurrent writers exactly one wins;
* with ``overwrite`` a file is replaced atomically (``os.replace``); a directory is moved to
  a hidden backup sibling, the new one renamed into place, and the backup deleted (restored
  if the second rename fails). Between the two renames the target briefly does not exist.

Readers open files without following a final symlink, check that they are regular files,
and read at most a stated number of bytes.
"""

from __future__ import annotations

import contextlib
import errno
import io
import os
import re
import secrets
import shutil
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from orss.errors import (
    LimitExceededError,
    OrssError,
    ProductNotFoundError,
    ProductWriteError,
    TargetExistsError,
    UnsafePathError,
)

__all__ = [
    "FILE_NAME_PATTERN",
    "atomic_directory",
    "atomic_file",
    "check_file_name",
    "open_untrusted",
    "read_untrusted",
    "untrusted_directory",
]

FILE_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
"""Output names: 1-128 characters from ``A-Z a-z 0-9 . _ -``, starting with a letter or digit
(so never ``.``, ``..``, hidden, or containing a separator)."""

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)  # opening a FIFO must not wait for a writer
_COMMIT_ATTEMPTS = 8


def check_file_name(name: object, *, error: type[OrssError] = UnsafePathError) -> str:
    """Return ``name`` if it is a single plain file name (:data:`FILE_NAME_PATTERN`).

    Raises:
        UnsafePathError (or ``error``): otherwise.
    """
    if not isinstance(name, str) or not FILE_NAME_PATTERN.fullmatch(name):
        raise error(
            f"invalid name {name!r}: use 1-128 characters from A-Z a-z 0-9 . _ -, starting "
            "with a letter or digit (a single file name, no path separators)"
        )
    return name


def _resolve_parent(directory: str | os.PathLike[str]) -> Path:
    try:
        parent = Path(directory).resolve(strict=True)
    except FileNotFoundError as exc:
        raise ProductWriteError(f"directory {str(directory)!r} does not exist") from exc
    except (OSError, RuntimeError) as exc:
        raise ProductWriteError(f"cannot resolve directory {str(directory)!r}: {exc}") from exc
    if not parent.is_dir():
        raise ProductWriteError(f"{str(parent)!r} is not a directory")
    return parent


def _check_existing(target: Path, *, want_dir: bool, overwrite: bool) -> bool:
    """Inspect ``target`` without following it. Return whether it exists."""
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        raise UnsafePathError(f"refusing to write through the symlink {str(target)!r}")
    is_dir = stat.S_ISDIR(info.st_mode)
    if want_dir and not is_dir:
        raise TargetExistsError(f"{str(target)!r} exists and is not a directory")
    if not want_dir and not stat.S_ISREG(info.st_mode):
        raise TargetExistsError(f"{str(target)!r} exists and is not a regular file")
    if not overwrite:
        raise TargetExistsError(f"{str(target)!r} exists; pass overwrite=True to replace it")
    return True


def _temp_name(name: str, suffix: str) -> str:
    return f".{name}.{secrets.token_hex(8)}.{suffix}"


def _wrap(exc: BaseException, target: Path) -> BaseException:
    if isinstance(exc, OrssError) or not isinstance(exc, Exception):
        return exc
    return ProductWriteError(f"writing {str(target)!r} failed: {exc}")


def _fsync_path(path: Path, *, directory: bool) -> None:
    flags = os.O_RDONLY | _O_BINARY | (getattr(os, "O_DIRECTORY", 0) if directory else 0)
    try:
        fd = os.open(path, flags)
    except OSError:  # pragma: no cover - platform dependent (directories on Windows)
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree(root: Path) -> None:
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            _fsync_path(Path(dirpath) / filename, directory=False)
        _fsync_path(Path(dirpath), directory=True)


@contextlib.contextmanager
def atomic_directory(
    directory: str | os.PathLike[str], name: str, *, overwrite: bool
) -> Iterator[Path]:
    """Yield an empty temporary directory; on success rename it to ``directory / name``.

    Returns (via the ``with`` target) the temporary directory to fill. After the block the
    final path is ``Path(directory).resolve() / name``.

    Raises:
        UnsafePathError: bad name or symlinked target.
        TargetExistsError: target exists (without ``overwrite``) or is not a directory.
        ProductWriteError: any operating-system failure; nothing partial remains.
    """
    name = check_file_name(name)
    parent = _resolve_parent(directory)
    target = parent / name
    _check_existing(target, want_dir=True, overwrite=overwrite)
    tmp = parent / _temp_name(name, "tmp")
    try:
        tmp.mkdir(mode=0o777)
    except OSError as exc:
        raise ProductWriteError(
            f"cannot create a temporary directory in {str(parent)!r}: {exc}"
        ) from exc
    try:
        yield tmp
        _fsync_tree(tmp)
        _commit_directory(tmp, target, overwrite=overwrite)
    except BaseException as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        wrapped = _wrap(exc, target)
        if wrapped is exc:
            raise
        raise wrapped from exc
    _fsync_path(parent, directory=True)


def _commit_directory(tmp: Path, target: Path, *, overwrite: bool) -> None:
    for _attempt in range(_COMMIT_ATTEMPTS):
        exists = _check_existing(target, want_dir=True, overwrite=overwrite)
        if not exists:
            try:
                tmp.rename(target)
            except OSError as exc:
                if exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.EISDIR, errno.ENOTDIR):
                    continue  # someone else created the target meanwhile; re-inspect it
                raise
            return
        backup = target.parent / _temp_name(target.name, "old")
        try:
            target.rename(backup)
        except FileNotFoundError:
            continue  # the target vanished meanwhile (another writer); re-inspect
        try:
            tmp.rename(target)
        except BaseException:
            with contextlib.suppress(OSError):
                backup.rename(target)
            raise
        shutil.rmtree(backup, ignore_errors=True)
        return
    raise ProductWriteError(  # pragma: no cover - needs sustained concurrent interference
        f"could not commit {str(target)!r}: it kept changing during the write"
    )


@contextlib.contextmanager
def atomic_file(
    directory: str | os.PathLike[str], name: str, *, overwrite: bool
) -> Iterator[BinaryIO]:
    """Yield a binary file object for a temporary sibling; on success it becomes
    ``directory / name``. Same guarantees and errors as :func:`atomic_directory`."""
    name = check_file_name(name)
    parent = _resolve_parent(directory)
    target = parent / name
    _check_existing(target, want_dir=False, overwrite=overwrite)
    tmp = parent / _temp_name(name, "tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_BINARY
    try:
        fd = os.open(tmp, flags, 0o666)
    except OSError as exc:
        raise ProductWriteError(
            f"cannot create a temporary file in {str(parent)!r}: {exc}"
        ) from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        _commit_file(tmp, target, overwrite=overwrite)
    except BaseException as exc:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        wrapped = _wrap(exc, target)
        if wrapped is exc:
            raise
        raise wrapped from exc
    _fsync_path(parent, directory=True)


def _commit_file(tmp: Path, target: Path, *, overwrite: bool) -> None:
    if overwrite:
        _check_existing(target, want_dir=False, overwrite=True)
        tmp.replace(target)
        return
    try:
        os.link(tmp, target)
    except FileExistsError as exc:
        raise TargetExistsError(
            f"{str(target)!r} exists; pass overwrite=True to replace it"
        ) from exc
    except OSError as exc:  # pragma: no cover - file systems without hard links
        if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV):
            raise
        _check_existing(target, want_dir=False, overwrite=False)
        tmp.rename(target)
        return
    tmp.unlink()


# ---------------------------------------------------------------------- readers


def untrusted_directory(path: str | os.PathLike[str], what: str) -> Path:
    """Return the absolute path of an existing directory that is not itself a symlink.

    Raises:
        ProductNotFoundError, UnsafePathError.
    """
    candidate = Path(path)
    try:
        info = os.lstat(candidate)
    except FileNotFoundError as exc:
        raise ProductNotFoundError(f"{what} {str(path)!r} does not exist") from exc
    except OSError as exc:
        raise ProductNotFoundError(f"cannot access {what} {str(path)!r}: {exc}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise UnsafePathError(f"refusing to read {what} through the symlink {str(path)!r}")
    if not stat.S_ISDIR(info.st_mode):
        raise UnsafePathError(f"{what} {str(path)!r} is not a directory")
    return candidate.absolute()


def open_untrusted(path: Path, what: str) -> tuple[io.BufferedReader, int]:
    """Open a regular file for reading without following a final symlink.

    Returns the open binary file and its size in bytes (from ``fstat`` on the open file, so
    the size belongs to the file actually read).

    Raises:
        ProductNotFoundError: it does not exist.
        UnsafePathError: it is a symlink or not a regular file.
    """
    try:
        info = os.lstat(path)
    except FileNotFoundError as exc:
        raise ProductNotFoundError(f"{what} {str(path)!r} does not exist") from exc
    except OSError as exc:
        raise ProductNotFoundError(f"cannot access {what} {str(path)!r}: {exc}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise UnsafePathError(f"refusing to read {what} through the symlink {str(path)!r}")
    try:
        fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW | _O_BINARY | _O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise UnsafePathError(f"refusing to read {what} through a symlink") from exc
        raise ProductNotFoundError(f"cannot open {what} {str(path)!r}: {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePathError(f"{what} {str(path)!r} is not a regular file")
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    return handle, int(info.st_size)


def read_untrusted(path: Path, what: str, max_bytes: int) -> bytes:
    """Read a whole small file, refusing anything larger than ``max_bytes``.

    Raises:
        ProductNotFoundError, UnsafePathError, LimitExceededError.
    """
    handle, size = open_untrusted(path, what)
    with handle:
        if size > max_bytes:
            raise LimitExceededError(
                f"{what} {str(path)!r} is {size} bytes; the limit is {max_bytes}"
            )
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:  # grew after fstat
        raise LimitExceededError(f"{what} {str(path)!r} is larger than {max_bytes} bytes")
    return data
