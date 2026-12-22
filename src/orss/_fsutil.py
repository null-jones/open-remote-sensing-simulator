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

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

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
    "WINDOWS_DEVICE_NAMES",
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

WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}
)
"""Names Windows treats as devices whatever their extension (``con.yaml`` is the console)."""

READ_PIECE_BYTES = 1 << 16
""":func:`read_untrusted` reads in pieces of at most this many bytes."""

O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
O_BINARY = getattr(os, "O_BINARY", 0)
O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)  # opening a FIFO must not wait for a writer

_NO_HARD_LINKS = (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS)
"""``link()`` failures that mean the file system has no hard links."""


def try_lock(path: Path, *, shared: bool = False, create: bool = True) -> int | None:
    """An open descriptor holding an ``flock`` on ``path``, or ``None`` if another open
    descriptor (of any process) holds one that excludes it. Closing the descriptor releases the
    lock; so does the death of its process. Where there is no ``flock`` (Windows) the
    descriptor is returned without one.

    Raises:
        OSError: the file cannot be opened or locked, for example on a file system without
            ``flock`` (``ENOTSUP``, ``ENOLCK``). That is not the same as being held.
    """
    flags = (os.O_RDWR | os.O_CREAT) if create else os.O_RDONLY
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o644)
    if fcntl is not None:
        operation = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB
        while True:
            try:
                fcntl.flock(fd, operation)
                break
            except InterruptedError:
                continue
            except OSError as exc:
                os.close(fd)
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                    return None
                raise
    return fd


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
    except Exception as exc:  # a hostile PathLike: its __fspath__ may raise anything
        raise InvalidProductError(
            f"{argument} is a {type(value).__name__} whose __fspath__ raised "
            f"{type(exc).__name__}; give a str or a well-behaved os.PathLike path"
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
    if name.endswith("."):
        raise UnsafePathError(
            f"invalid file name {name!r}: a name ending in '.' is refused because Windows drops "
            "the dot, so it would name a different file there"
        )
    if name.lstrip(".").split(".", 1)[0].lower() in WINDOWS_DEVICE_NAMES:
        raise UnsafePathError(
            f"invalid file name {name!r}: it is a Windows device name (con, nul, com1, ...), "
            "which names a device there whatever the extension"
        )
    return name


def _dir_kwargs(dir_fd: int | None) -> dict[str, int]:
    return {} if dir_fd is None else {"dir_fd": dir_fd}


def _open_directory(directory: Path) -> int | None:
    """Open ``directory`` for ``*at``-style calls without following a link at its last
    component, or ``None`` where the platform has no such calls (the callers' own checks of the
    path are then all there is).

    Raises:
        UnsafePathError: ``directory`` is a symbolic link or not a directory.
    """
    directory_flag = getattr(os, "O_DIRECTORY", 0)
    if not (directory_flag and O_NOFOLLOW and os.link in os.supports_dir_fd):
        return None
    try:
        return os.open(directory, os.O_RDONLY | directory_flag | O_NOFOLLOW)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise UnsafePathError(
                f"refusing to write in directory {directory.name!r}: it is a symbolic link or "
                "not a directory"
            ) from exc
        raise


def _check_target(name: str, dir_fd: int | None, parent: Path, *, overwrite: bool) -> None:
    """Refuse a target that is a symbolic link or not a regular file; with ``overwrite=False``
    refuse any existing target."""
    try:
        info = os.lstat(name if dir_fd is not None else parent / name, **_dir_kwargs(dir_fd))
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode):
        raise UnsafePathError(f"refusing to write through the symbolic link {name!r}")
    if not overwrite:
        raise TargetExistsError(f"{name!r} already exists and is not overwritten")
    if not stat.S_ISREG(info.st_mode):
        raise TargetExistsError(
            f"{name!r} exists and is not a regular file, so it cannot be replaced"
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

    Where the platform allows (POSIX), ``directory`` is opened once without following a link at
    its last component and every step (create the temporary file, link or rename it, remove
    it) is relative to that open directory, so swapping ``directory`` for a symbolic link
    after the caller checked it cannot redirect the write. Links in the *earlier* components of
    ``directory`` are the caller's to check (the project store checks every component with
    ``lstat``); the final component is checked here.

    Args:
        directory: an existing directory.
        name: a single plain file name (:data:`FILE_NAME_PATTERN`; not ending in a dot, not a
            Windows device name).
        overwrite: replace an existing regular file (``True``) or fail with
            :class:`TargetExistsError` if the name exists (``False``).
        durable: ``fsync`` the file before the rename and the directory after it (the
            default). ``False`` skips both: the replacement is still atomic (a reader sees the
            old or the new content) but may be lost, or empty, after a power failure. For
            frequent, disposable updates such as progress reports.
        allow_hidden: also accept a name with one leading dot (:data:`HIDDEN_FILE_NAME_PATTERN`).

    Raises:
        UnsafePathError: the name is not a plain file name, ``directory`` or the target is a
            symbolic link.
        TargetExistsError: the target exists and ``overwrite`` is false, or it is not a
            regular file.
        UnsupportedFileSystemError: ``overwrite`` is false and the file system has no hard
            links.
        OSError: the operating system failed (permissions, disk full, ...); nothing is left
            behind.
    """
    name = _check_name(name, allow_hidden=allow_hidden)
    parent = Path(directory)
    dir_fd = _open_directory(parent)
    try:
        _check_target(name, dir_fd, parent, overwrite=overwrite)
        tmp_name = f".{name}.{secrets.token_hex(8)}.tmp"
        tmp_arg: str | Path = tmp_name if dir_fd is not None else parent / tmp_name
        fd = os.open(
            tmp_arg,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW | O_BINARY,
            0o666,
            **_dir_kwargs(dir_fd),
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                yield handle
                handle.flush()
                if durable:
                    os.fsync(handle.fileno())
            _commit(tmp_name, name, dir_fd, parent, overwrite=overwrite)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_arg, **_dir_kwargs(dir_fd))
            raise
        if durable:
            if dir_fd is not None:
                with contextlib.suppress(OSError):
                    os.fsync(dir_fd)
            else:
                fsync_path(parent, directory=True)
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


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


def _commit(tmp_name: str, name: str, dir_fd: int | None, parent: Path, *, overwrite: bool) -> None:
    if dir_fd is not None:
        src: str | Path = tmp_name
        dst: str | Path = name
    else:
        src, dst = parent / tmp_name, parent / name
    if overwrite:
        _check_target(name, dir_fd, parent, overwrite=True)
        os.replace(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        return
    try:
        os.link(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except FileExistsError as exc:
        raise TargetExistsError(f"{name!r} already exists and is not overwritten") from exc
    except OSError as exc:
        if exc.errno in _NO_HARD_LINKS:
            raise _no_hard_links(cause=exc) from exc
        raise
    with contextlib.suppress(OSError):  # committed already; a stray temporary is only clutter
        os.unlink(src, **({"dir_fd": dir_fd} if dir_fd is not None else {}))


def _no_hard_links(*, cause: OSError) -> UnsupportedFileSystemError:
    return UnsupportedFileSystemError(
        f"the file system holding the directory does not support hard links "
        f"({cause.strerror or cause.errno}); "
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
            raise _no_hard_links(cause=exc) from exc
        raise
    finally:
        for leftover in (source, linked):
            with contextlib.suppress(OSError):
                leftover.unlink()


# ---------------------------------------------------------------------- readers


def access_error(
    exc: OSError, what: str, path: str | os.PathLike[str], *, verb: str = "access"
) -> ProductNotFoundError | ProductAccessError:
    """``ProductNotFoundError`` only if ``path`` does not exist (``ENOENT``, or ``ENOTDIR``: a
    component is not a directory); any other ``OSError`` (permission, name too long, I/O) is
    :class:`ProductAccessError`. The caller raises it ``from exc``."""
    if exc.errno in (errno.ENOENT, errno.ENOTDIR):
        return ProductNotFoundError(f"{what} {Path(path).name!r} does not exist")
    return ProductAccessError(
        f"cannot {verb} {what} {Path(path).name!r}: {exc.strerror or exc.errno}"
    )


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
        raise UnsafePathError(f"refusing to read {what} through the symlink {Path(path).name!r}")
    try:
        fd = os.open(path, os.O_RDONLY | O_NOFOLLOW | O_BINARY | O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise UnsafePathError(f"refusing to read {what} through a symlink") from exc
        raise access_error(exc, what, path, verb="open") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePathError(f"{what} {Path(path).name!r} is not a regular file")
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
                f"{what} {Path(path).name!r} is {size} bytes; the limit is {max_bytes}"
            )
        data = bytearray()
        try:
            while len(data) <= max_bytes:
                piece = handle.read(min(READ_PIECE_BYTES, max_bytes + 1 - len(data)))
                if not piece:
                    break
                data += piece
        except OSError as exc:
            raise ProductAccessError(
                f"cannot read {what} {Path(path).name!r}: {exc.strerror or exc.errno}"
            ) from exc
    if len(data) > max_bytes:  # grew after fstat
        raise LimitExceededError(f"{what} {Path(path).name!r} is larger than {max_bytes} bytes")
    return bytes(data)
