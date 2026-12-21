"""Small, dependency-free file-system helpers shared by the project store and the job runner.

Standard library plus :mod:`orss.errors` only (no numpy, zarr or pydantic), so importing it
costs microseconds. :mod:`orss.io._fs` keeps its own, richer writers and readers; these are the
small subset the project store needs.

Writers
    * :func:`atomic_file` / :func:`atomic_write`: the content is built in a hidden temporary
      sibling (``.<name>.<random>.tmp``, created exclusively, never through a symbolic link),
      flushed and ``fsync``-ed, and then committed to ``directory / name``; afterwards the
      directory is ``fsync``-ed so the rename survives a crash. On any failure the temporary
      file is removed and an existing target is left untouched.
    * ``overwrite=True`` replaces a regular file atomically (``os.replace``); a symbolic link
      or a directory at the target is refused.
    * ``overwrite=False`` is an *exclusive create*: the temporary file is committed with a
      hard link, which fails if the name exists, so of two writers racing for one name exactly
      one wins and nothing is ever overwritten. A file system without hard links (some network
      and FAT-style volumes) cannot do this race-free; :class:`UnsupportedFileSystemError` is
      raised rather than falling back to a rename that could overwrite.

Readers
    :func:`open_untrusted` and :func:`read_untrusted` open a regular file without following a
    final symbolic link and read at most a stated number of bytes.
"""

import contextlib
import errno
import io
import os
import re
import secrets
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from orss.errors import (
    InvalidProductError,
    LimitExceededError,
    ProductAccessError,
    ProductNotFoundError,
    TargetExistsError,
    UnsafePathError,
    UnsupportedFileSystemError,
)

__all__ = [
    "FILE_NAME_PATTERN",
    "HIDDEN_FILE_NAME_PATTERN",
    "READ_PIECE_BYTES",
    "atomic_file",
    "atomic_write",
    "check_hard_links",
    "check_path_arg",
    "fsync_path",
    "open_untrusted",
    "read_untrusted",
]

FILE_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
"""File names the writers accept: 1-128 characters from ``A-Z a-z 0-9 . _ -``, starting with a
letter or digit (so never ``.``, ``..``, hidden, or containing a separator)."""

HIDDEN_FILE_NAME_PATTERN = re.compile(r"\.?[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
"""With ``allow_hidden``: the same, optionally preceded by one dot (``.config.json``). Still
never ``.``, ``..`` or a name with a separator."""

READ_PIECE_BYTES = 1 << 16
""":func:`read_untrusted` reads in pieces of at most this many bytes."""

O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
O_BINARY = getattr(os, "O_BINARY", 0)
O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)  # opening a FIFO must not wait for a writer

_NO_HARD_LINKS = (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS)
"""``link()`` failures that mean the file system has no hard links."""


def check_path_arg(value: object, argument: str) -> str:
    """Return ``value`` (a ``str`` or ``os.PathLike`` giving ``str``) as a ``str``.

    ``argument`` names the parameter in the message. A NUL character, an empty string, bytes,
    an integer (which the operating system would take as a file descriptor), ``None`` and every
    other type are refused here, before any system call, so no caller sees a raw
    ``ValueError`` or ``TypeError``.

    Raises:
        InvalidProductError: ``value`` is not a usable path.
    """
    try:
        text = os.fspath(value)  # type: ignore[call-overload]
    except TypeError:
        raise InvalidProductError(
            f"{argument} must be a str or os.PathLike path, got {type(value).__name__}"
        ) from None
    if not isinstance(text, str):
        raise InvalidProductError(
            f"{argument} must be a str or os.PathLike path, not {type(text).__name__}; "
            "decode bytes paths yourself"
        )
    if "\x00" in text:
        raise InvalidProductError(f"{argument} contains a NUL character, which no path can hold")
    if not text:
        raise InvalidProductError(f"{argument} is empty; give a path")
    return text


def fsync_path(path: Path, *, directory: bool) -> None:
    """Best-effort ``fsync`` of a file or directory (errors are ignored: some platforms and
    file systems cannot sync a directory)."""
    flags = os.O_RDONLY | O_BINARY | (getattr(os, "O_DIRECTORY", 0) if directory else 0)
    try:
        fd = os.open(path, flags)
    except OSError:  # pragma: no cover - platform dependent (directories on Windows)
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(fd)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


def _check_name(name: object, *, allow_hidden: bool = False) -> str:
    pattern = HIDDEN_FILE_NAME_PATTERN if allow_hidden else FILE_NAME_PATTERN
    if not isinstance(name, str) or not pattern.fullmatch(name):
        start = (
            "a letter or digit (or one dot and then a letter or digit)"
            if allow_hidden
            else ("a letter or digit")
        )
        raise UnsafePathError(
            f"invalid file name {name!r}: use 1-128 characters from A-Z a-z 0-9 . _ -, starting "
            f"with {start} (a single file name, no path separators)"
        )
    return name


def _check_target(target: Path, *, overwrite: bool) -> None:
    """Refuse a target that is a symbolic link or not a regular file; with ``overwrite=False``
    refuse any existing target."""
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode):
        raise UnsafePathError(f"refusing to write through the symbolic link {str(target)!r}")
    if not overwrite:
        raise TargetExistsError(f"{str(target)!r} already exists and is not overwritten")
    if not stat.S_ISREG(info.st_mode):
        raise TargetExistsError(
            f"{str(target)!r} exists and is not a regular file, so it cannot be replaced"
        )


@contextlib.contextmanager
def atomic_file(
    directory: str | os.PathLike[str],
    name: str,
    *,
    overwrite: bool,
    durable: bool = True,
    allow_hidden: bool = False,
) -> Iterator[BinaryIO]:
    """Yield a binary file object for a temporary sibling; on success it becomes
    ``directory / name`` (see the module docstring for the guarantees).

    Args:
        directory: an existing directory.
        name: a single plain file name (:data:`FILE_NAME_PATTERN`).
        overwrite: replace an existing regular file (``True``) or fail with
            :class:`TargetExistsError` if the name exists (``False``).
        durable: ``fsync`` the file before the rename and the directory after it (the
            default). ``False`` skips both: the replacement is still atomic (a reader sees the
            old or the new content) but may be lost, or empty, after a power failure. For
            frequent, disposable updates such as progress reports.
        allow_hidden: also accept a name with one leading dot (:data:`HIDDEN_FILE_NAME_PATTERN`).

    Raises:
        UnsafePathError: the name is not a plain file name, or the target is a symbolic link.
        TargetExistsError: the target exists and ``overwrite`` is false, or it is not a
            regular file.
        UnsupportedFileSystemError: ``overwrite`` is false and the file system has no hard
            links.
        OSError: the operating system failed (permissions, disk full, ...); nothing is left
            behind.
    """
    name = _check_name(name, allow_hidden=allow_hidden)
    parent = Path(directory)
    target = parent / name
    _check_target(target, overwrite=overwrite)
    tmp = parent / f".{name}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW | O_BINARY, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            yield handle
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        _commit(tmp, target, overwrite=overwrite)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    if durable:
        fsync_path(parent, directory=True)


def atomic_write(
    directory: str | os.PathLike[str],
    name: str,
    data: bytes,
    *,
    overwrite: bool,
    durable: bool = True,
    allow_hidden: bool = False,
) -> None:
    """Write ``data`` to ``directory / name`` atomically; see :func:`atomic_file`."""
    with atomic_file(
        directory, name, overwrite=overwrite, durable=durable, allow_hidden=allow_hidden
    ) as handle:
        handle.write(data)


def _commit(tmp: Path, target: Path, *, overwrite: bool) -> None:
    if overwrite:
        _check_target(target, overwrite=True)
        tmp.replace(target)
        return
    try:
        os.link(tmp, target)
    except FileExistsError as exc:
        raise TargetExistsError(f"{str(target)!r} already exists and is not overwritten") from exc
    except OSError as exc:
        if exc.errno in _NO_HARD_LINKS:
            raise _no_hard_links(target.parent, exc) from exc
        raise
    with contextlib.suppress(OSError):  # committed already; a stray temporary is only clutter
        tmp.unlink()


def _no_hard_links(directory: Path, cause: OSError) -> UnsupportedFileSystemError:
    return UnsupportedFileSystemError(
        f"the file system holding {str(directory)!r} does not support hard links ({cause}); "
        "ORSS needs them to create each revision record exclusively, so that two concurrent "
        "saves can never overwrite each other. Put the project on a local file system "
        "(ext4, XFS, APFS, NTFS), not on a FAT/exFAT volume or a network share without link "
        "support"
    )


def check_hard_links(directory: str | os.PathLike[str]) -> None:
    """Check that hard links work in ``directory`` (nothing is left behind).

    Raises:
        UnsupportedFileSystemError: they do not.
    """
    parent = Path(directory)
    source = parent / f".linkprobe.{secrets.token_hex(6)}.tmp"
    linked = parent / f".linkprobe.{secrets.token_hex(6)}.lnk"
    fd = os.open(source, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW | O_BINARY, 0o600)
    os.close(fd)
    try:
        os.link(source, linked)
    except OSError as exc:
        if exc.errno in _NO_HARD_LINKS:
            raise _no_hard_links(parent, exc) from exc
        raise
    finally:
        for leftover in (source, linked):
            with contextlib.suppress(OSError):
                leftover.unlink()


# ---------------------------------------------------------------------- readers


def access_error(
    exc: OSError, what: str, path: object, *, verb: str = "access"
) -> ProductNotFoundError | ProductAccessError:
    """``ProductNotFoundError`` only if ``path`` does not exist (``ENOENT``, or ``ENOTDIR``: a
    component is not a directory); any other ``OSError`` (permission, name too long, I/O) is
    :class:`ProductAccessError`. The caller raises it ``from exc``."""
    if exc.errno in (errno.ENOENT, errno.ENOTDIR):
        return ProductNotFoundError(f"{what} {str(path)!r} does not exist")
    return ProductAccessError(f"cannot {verb} {what} {str(path)!r}: {exc}")


def open_untrusted(path: Path, what: str) -> tuple[io.BufferedReader, int]:
    """Open a regular file for reading without following a final symlink.

    Returns the open binary file and its size in bytes (from ``fstat`` on the open file, so
    the size belongs to the file actually read).

    Raises:
        ProductNotFoundError: it does not exist.
        ProductAccessError: the operating system refused or failed the access.
        UnsafePathError: it is a symlink or not a regular file.
    """
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise access_error(exc, what, path) from exc
    if stat.S_ISLNK(info.st_mode):
        raise UnsafePathError(f"refusing to read {what} through the symlink {str(path)!r}")
    try:
        fd = os.open(path, os.O_RDONLY | O_NOFOLLOW | O_BINARY | O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise UnsafePathError(f"refusing to read {what} through a symlink") from exc
        raise access_error(exc, what, path, verb="open") from exc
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

    The file is read in pieces of at most :data:`READ_PIECE_BYTES`, up to ``max_bytes + 1``
    bytes in all, so memory use follows the file's real size, not the limit.

    Raises:
        ProductNotFoundError, UnsafePathError, LimitExceededError.
        ProductAccessError: the operating system failed the read.
    """
    handle, size = open_untrusted(path, what)
    with handle:
        if size > max_bytes:
            raise LimitExceededError(
                f"{what} {str(path)!r} is {size} bytes; the limit is {max_bytes}"
            )
        data = bytearray()
        try:
            while len(data) <= max_bytes:
                piece = handle.read(min(READ_PIECE_BYTES, max_bytes + 1 - len(data)))
                if not piece:
                    break
                data += piece
        except OSError as exc:
            raise ProductAccessError(f"cannot read {what} {str(path)!r}: {exc}") from exc
    if len(data) > max_bytes:  # grew after fstat
        raise LimitExceededError(f"{what} {str(path)!r} is larger than {max_bytes} bytes")
    return bytes(data)
