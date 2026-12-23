"""File-system safety: atomic writes and untrusted-file opening.

Writers:

* the target is ``directory / name``; ``directory`` must exist and is resolved once (any
  symlinks in it are followed at that moment and never again); ``name`` must be a single
  plain file name (:data:`FILE_NAME_PATTERN`), so nothing can be written outside
  ``directory``. :func:`resolve_target` computes the final path up front, so a writer can
  return it without any call that could fail after the commit;
* a target that is a symlink is refused, even with ``overwrite=True``; a target of the
  wrong kind (a file where a directory is written, or the reverse) is refused;
* output is built in a hidden temporary sibling (``.<name>.<random>.tmp``) and renamed into
  place; on any failure, including ``KeyboardInterrupt``, the temporary output is removed and
  an existing target is left untouched;
* without ``overwrite`` an existing target is never replaced: files are committed with a
  hard link (which fails if the name exists), directories with a rename that fails onto a
  non-empty directory, so of two concurrent writers exactly one wins;
* with ``overwrite`` a file is replaced atomically (``os.replace``). A directory is replaced
  only if the caller's ``replaceable`` predicate recognises it (this module knows no formats),
  and never if it is, or contains, the current working directory. The old directory is moved
  to a hidden backup sibling (``.<name>.<random>.old``), checked again there, the new one
  renamed into place, and the backup deleted. Between the two renames the target briefly does
  not exist. A writer that fails removes everything it created, including the backup, unless
  that would lose the only copy of the old data, in which case it restores it (or, if it
  cannot, leaves the backup and names it in the error);
* a writer killed between the two renames leaves the old directory only as the backup, whose
  16 hex digits begin with the writer's process id; the next overwrite of that name, once no
  such process runs, puts it back and logs a warning;
* every operating-system failure is raised as :class:`~orss.errors.ProductWriteError`.

Readers open files without following a final symlink, check that they are regular files,
and read at most a stated number of bytes.
"""

from __future__ import annotations

import contextlib
import errno
import io
import logging
import os
import re
import secrets
import shutil
import stat
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO

from orss import _os
from orss.errors import (
    InvalidProductError,
    LimitExceededError,
    OrssError,
    ProductAccessError,
    ProductNotFoundError,
    ProductWriteError,
    TargetExistsError,
    UnreplaceableTargetError,
    UnsafePathError,
    WorkingDirectoryTargetError,
)

__all__ = [
    "FILE_NAME_PATTERN",
    "READ_PIECE_BYTES",
    "Replaceable",
    "atomic_directory",
    "atomic_file",
    "check_file_name",
    "check_path_arg",
    "open_untrusted",
    "read_untrusted",
    "resolve_target",
    "untrusted_directory",
]

type Replaceable = Callable[[Path], str | None]
"""A predicate over an existing directory: ``None`` if it may be replaced, otherwise the reason
it may not (a short phrase). It must only read; it is called on the target and again on the
backup copy, and must not follow symlinks."""

FILE_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
"""Output names: 1-128 characters from ``A-Z a-z 0-9 . _ -``, starting with a letter or digit
(so never ``.``, ``..``, hidden, or containing a separator)."""

READ_PIECE_BYTES = 1 << 16
""":func:`read_untrusted` reads in pieces of at most this many bytes."""

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)  # opening a FIFO must not wait for a writer
_COMMIT_ATTEMPTS = 16
_LOG = logging.getLogger(__name__)
_EXISTS_ERRNOS = (errno.EEXIST, errno.ENOTEMPTY, errno.EISDIR, errno.ENOTDIR)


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


@contextlib.contextmanager
def _os_errors(what: str) -> Iterator[None]:
    """Turn an ``OSError`` into :class:`ProductWriteError` naming ``what``."""
    try:
        yield
    except OSError as exc:
        raise ProductWriteError(f"{what}: {exc}") from exc


def _resolve_parent(directory: str | os.PathLike[str]) -> Path:
    directory = check_path_arg(directory, "directory")
    try:
        parent = Path(directory).resolve(strict=True)
    except FileNotFoundError as exc:
        raise ProductWriteError(f"directory {_os.shown(directory)} does not exist") from exc
    except (OSError, RuntimeError) as exc:
        raise ProductWriteError(f"cannot resolve directory {_os.shown(directory)}: {exc}") from exc
    try:
        is_dir = stat.S_ISDIR(parent.stat().st_mode)
    except OSError as exc:
        raise ProductWriteError(f"cannot inspect directory {_os.shown(parent)}: {exc}") from exc
    if not is_dir:
        raise ProductWriteError(f"{_os.shown(parent)} is not a directory")
    return parent


def resolve_target(directory: str | os.PathLike[str], name: str) -> Path:
    """Return the absolute path ``directory / name`` with ``directory`` resolved.

    Writers call this before writing and return its value afterwards, so that nothing that
    can fail runs after the commit.

    Raises:
        UnsafePathError: ``name`` is not a single plain file name.
        ProductWriteError: ``directory`` does not exist, is not a directory or cannot be
            resolved.
    """
    return _resolve_parent(directory) / check_file_name(name)


def _check_existing(target: Path, *, want_dir: bool, overwrite: bool) -> bool:
    """Inspect ``target`` without following it. Return whether it exists."""
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return False
    if _os.is_link(info):
        raise UnsafePathError(f"refusing to write through the symlink {_os.shown(target)}")
    is_dir = stat.S_ISDIR(info.st_mode)
    if want_dir and not is_dir:
        raise TargetExistsError(f"{_os.shown(target)} exists and is not a directory")
    if not want_dir and not stat.S_ISREG(info.st_mode):
        raise TargetExistsError(f"{_os.shown(target)} exists and is not a regular file")
    if not overwrite:
        raise TargetExistsError(f"{_os.shown(target)} exists; pass overwrite=True to replace it")
    return True


def _refuse_working_directory(target: Path) -> None:
    """Refuse a target that is, or is an ancestor of, the current working directory."""
    try:
        here = Path.cwd()
        target_info = os.lstat(target)
    except OSError:  # no working directory (deleted) or target gone: nothing to protect
        return
    for candidate in (here, *here.parents):
        try:
            same = os.path.samestat(target_info, candidate.stat())
        except OSError:
            continue
        if same:
            raise WorkingDirectoryTargetError(
                f"refusing to replace {_os.shown(target)}: it is, or contains, the current working "
                f"directory {_os.shown(here)}. Nothing was written. Change directory first, or "
                "write somewhere else"
            )


def _refusal(target: Path, reason: str, *, kept: str = "Nothing was changed") -> str:
    return (
        f"refusing to replace {_os.shown(target)}: {reason}. {kept}. overwrite=True only replaces "
        "a product this writer produced; move or delete the directory yourself, or choose "
        "another name"
    )


_MAX_TREE_ENTRIES = 1_000_000
"""Most entries :func:`_other_device` inspects before refusing (a recognised product is far
smaller: the predicates bound the tree by the read limits)."""


def _other_device(root: Path, root_device: int) -> str | None:
    """Why the tree under ``root`` is not entirely on device ``root_device`` (a mount point
    somewhere below, which deleting would cross), or ``None``. Does not follow symlinks."""
    count = 0
    stack = [root]
    while stack:
        with os.scandir(stack.pop()) as scan:
            for entry in scan:
                count += 1
                if count > _MAX_TREE_ENTRIES:
                    return f"it holds more than {_MAX_TREE_ENTRIES} entries"
                info = _os.entry_stat(entry)
                if info.st_dev != root_device:
                    return f"{_os.shown(entry.path)} is on another file system (a mount point)"
                if stat.S_ISDIR(info.st_mode):
                    stack.append(Path(entry.path))
    return None


def _check_replaceable(
    path: Path, replaceable: Replaceable, shown_as: Path, *, raced: bool = False
) -> None:
    info = os.lstat(path)
    reason = None if stat.S_ISDIR(info.st_mode) else "it is not a plain directory"
    if reason is None:
        reason = replaceable(path)
    if reason is None:  # deleting must never cross into another file system
        try:
            reason = _other_device(path, info.st_dev)
        except OSError as exc:
            reason = f"it cannot be inspected completely ({exc})"
    if reason is not None and raced:
        raise UnreplaceableTargetError(
            f"refusing to replace {_os.shown(shown_as)}: another process swapped it for something "
            f"else between the first check and the moment it was moved aside, and what was "
            f"moved is not a product this writer produced ({reason}). It is being put back "
            "unchanged and nothing was written. Look at who else writes there, then retry"
        )
    if reason is not None:
        raise UnreplaceableTargetError(_refusal(shown_as, reason))


def _refuse_all(_path: Path) -> str | None:
    return "this writer was not told which directories it may replace"


def _temp_name(name: str, suffix: str, *, writer: int | None = None) -> str:
    """A hidden sibling's name; ``writer`` (a process id) is kept in its first 8 hex digits."""
    token = secrets.token_hex(8) if writer is None else f"{writer:08x}{secrets.token_hex(4)}"
    return f".{name}.{token}.{suffix}"


def _wrap(exc: BaseException, target: Path) -> BaseException:
    if isinstance(exc, OrssError) or not isinstance(exc, Exception):
        return exc
    return ProductWriteError(f"writing {_os.shown(target)} failed: {exc}")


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
        with contextlib.suppress(OSError):
            os.close(fd)


def _fsync_tree(root: Path) -> None:
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            _fsync_path(Path(dirpath) / filename, directory=False)
        _fsync_path(Path(dirpath), directory=True)


def _put_back(target: Path, replaceable: Replaceable) -> None:
    """Put back the old directory that a writer killed between its two renames left aside."""
    if os.path.lexists(target):
        return
    left_by = re.compile(rf"\.{re.escape(target.name)}\.([0-9a-f]{{8}})[0-9a-f]{{8}}\.old")
    found = [
        path
        for path in target.parent.iterdir()
        if (match := left_by.fullmatch(path.name))
        and not _os.process_alive(int(match[1], 16))  # a live writer is between its renames
        and not _os.is_link_path(path)
        and path.is_dir()
    ]
    for old in sorted(found, key=lambda path: path.stat().st_mtime_ns, reverse=True):
        try:
            _check_replaceable(old, replaceable, target)
        except OrssError:
            continue
        _os.rename(old, target)
        _LOG.warning(
            "put back %s, which an interrupted write had left as %s",
            _os.shown(target),
            _os.shown(old),
        )
        return


@contextlib.contextmanager
def atomic_directory(
    directory: str | os.PathLike[str],
    name: str,
    *,
    overwrite: bool,
    replaceable: Replaceable | None = None,
) -> Iterator[Path]:
    """Yield an empty temporary directory; on success rename it to ``directory / name``.

    Returns (via the ``with`` target) the temporary directory to fill. After the block the
    final path is ``resolve_target(directory, name)``.

    Args:
        directory: an existing directory, resolved once.
        name: a single plain name (:data:`FILE_NAME_PATTERN`).
        overwrite: allow replacing an existing directory, but only one that ``replaceable``
            accepts.
        replaceable: required with ``overwrite=True`` (otherwise nothing is replaceable); see
            :data:`Replaceable`.

    Raises:
        UnsafePathError: bad name or symlinked target.
        WorkingDirectoryTargetError: the existing target is, or contains, the working directory.
        TargetExistsError: target exists (without ``overwrite``) or is not a directory.
        UnreplaceableTargetError: ``overwrite`` but the existing directory is not accepted.
        ProductWriteError: any operating-system failure; nothing partial remains.
    """
    accept: Replaceable = _refuse_all if replaceable is None else replaceable
    name = check_file_name(name)
    parent = _resolve_parent(directory)
    target = parent / name
    with _os_errors(f"cannot inspect {_os.shown(target)}"):
        if overwrite:
            _put_back(target, accept)
        if _check_existing(target, want_dir=True, overwrite=overwrite):
            _refuse_working_directory(target)
            _check_replaceable(target, accept, target)
    tmp = parent / _temp_name(name, "tmp")
    with _os_errors(f"cannot create a temporary directory in {_os.shown(parent)}"):
        tmp.mkdir(mode=0o777)
    try:
        yield tmp
        _fsync_tree(tmp)
        _commit_directory(tmp, target, overwrite=overwrite, replaceable=accept)
    except BaseException as exc:
        _os.remove_tree(tmp, ignore_errors=True)
        wrapped = _wrap(exc, target)
        if wrapped is exc:
            raise
        raise wrapped from exc
    _fsync_path(parent, directory=True)


def _remove_backup(backup: Path, target: Path) -> None:
    """Delete the backup directory; if any of it cannot be removed, raise
    :class:`ProductWriteError` naming what is left (never report success for it)."""
    problems: list[BaseException] = []
    try:
        _os.remove_tree(backup)  # waits for a file that is still open (Windows)
    except OSError:  # remove what can be, and record what cannot
        shutil.rmtree(backup, onexc=lambda _func, _path, exc: problems.append(exc))
    try:
        os.lstat(backup)
    except FileNotFoundError:
        if not problems:
            return
        left = "parts of it"
    except OSError as exc:
        problems.append(exc)
        left = "it"
    else:
        left = "it"
    detail = f": {problems[0]}" if problems else ""
    raise ProductWriteError(
        f"the new product is in place at {_os.shown(target)}, but the previous one could not be "
        f"removed completely ({left} remain at {_os.shown(backup)}){detail}. Delete "
        f"{_os.shown(backup)} yourself"
    )


def _restore(backup: Path, target: Path, cause: BaseException, *, superseded_ok: bool) -> None:
    """Put the backup back as ``target``; delete it only if that loses nothing.

    ``superseded_ok`` says the backup is a product this writer was about to delete anyway.
    Then, if the rename back fails with ``ENOTEMPTY`` or ``EEXIST`` (a non-empty *directory*
    occupies ``target``: another writer committed), the backup is superseded and goes. Only the
    *error number* of that rename decides, never a separate look at whether ``target`` exists:
    with concurrent writers the target comes and goes, so a look can disagree with the rename
    that just failed. Every other failure, in particular ``ENOTDIR`` (something that is not a
    directory, such as a file, a FIFO or a symlink, was put at ``target``), leaves the backup
    as the only copy of the old product: it is kept and named in the error.
    """
    try:
        _os.rename(backup, target)
        return
    except OSError as exc:
        restore_error = exc
    if superseded_ok and _os.directory_in_the_way(restore_error, target):
        _remove_backup(backup, target)
        return
    raise ProductWriteError(
        f"could not put the previous {_os.shown(target)} back ({restore_error}); it is kept at "
        f"{_os.shown(backup)}. Rename it back or delete it once you have checked it"
    ) from cause


def _commit_directory(
    tmp: Path, target: Path, *, overwrite: bool, replaceable: Replaceable
) -> None:
    for _attempt in range(_COMMIT_ATTEMPTS):
        exists = _check_existing(target, want_dir=True, overwrite=overwrite)
        if not exists:
            try:
                _os.rename(tmp, target)
            except OSError as exc:
                if exc.errno in _EXISTS_ERRNOS:
                    continue  # someone else created the target meanwhile; re-inspect it
                raise
            return
        _refuse_working_directory(target)
        backup = target.parent / _temp_name(target.name, "old", writer=os.getpid())
        try:
            _os.rename(target, backup)
        except FileNotFoundError:
            continue  # the target vanished meanwhile (another writer); re-inspect
        try:
            _check_replaceable(backup, replaceable, target, raced=True)  # what we really moved
        except BaseException as exc:
            _restore(backup, target, exc, superseded_ok=False)
            raise
        try:
            _os.rename(tmp, target)
        except OSError as exc:
            if _os.directory_in_the_way(exc, target):
                # A non-empty directory was at the target when we tried: another writer
                # committed first. Our backup is the old product we were about to delete, and
                # the target holds data, so nothing is lost. Do not look at the target again
                # to decide: it may have moved on already. Replace theirs.
                _remove_backup(backup, target)
                continue
            # Windows only (POSIX was answered above): whatever held the name may already have
            # been moved on by another writer. Then put ours back and look again.
            gone = exc.errno in (errno.EEXIST, errno.ENOTEMPTY) and not os.path.lexists(target)
            _restore(backup, target, exc, superseded_ok=True)
            if gone:
                continue
            raise
        except BaseException as exc:
            _restore(backup, target, exc, superseded_ok=True)
            raise
        _remove_backup(backup, target)
        return
    raise ProductWriteError(  # pragma: no cover - needs sustained concurrent interference
        f"could not commit {_os.shown(target)}: it kept changing during the write"
    )


@contextlib.contextmanager
def atomic_file(
    directory: str | os.PathLike[str], name: str, *, overwrite: bool
) -> Iterator[BinaryIO]:
    """Yield a binary file object for a temporary sibling; on success it becomes
    ``directory / name``. Same guarantees and errors as :func:`atomic_directory` (a file target
    is replaced whatever it holds, as long as it is a regular file)."""
    name = check_file_name(name)
    parent = _resolve_parent(directory)
    target = parent / name
    with _os_errors(f"cannot inspect {_os.shown(target)}"):
        _check_existing(target, want_dir=False, overwrite=overwrite)
    tmp = parent / _temp_name(name, "tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_BINARY
    with _os_errors(f"cannot create a temporary file in {_os.shown(parent)}"):
        fd = os.open(tmp, flags, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        _commit_file(tmp, target, overwrite=overwrite)
    except BaseException as exc:
        with contextlib.suppress(OSError):
            tmp.unlink()
        wrapped = _wrap(exc, target)
        if wrapped is exc:
            raise
        raise wrapped from exc
    _fsync_path(parent, directory=True)


def _commit_file(tmp: Path, target: Path, *, overwrite: bool) -> None:
    if overwrite:
        _check_existing(target, want_dir=False, overwrite=True)
        _os.replace(tmp, target)
        return
    try:
        os.link(tmp, target)
    except FileExistsError as exc:
        raise TargetExistsError(
            f"{_os.shown(target)} exists; pass overwrite=True to replace it"
        ) from exc
    except OSError as exc:  # pragma: no cover - file systems without hard links
        if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV):
            raise
        _check_existing(target, want_dir=False, overwrite=False)
        _os.rename(tmp, target)
        return
    with contextlib.suppress(OSError):  # committed already; a stray temporary is only clutter
        tmp.unlink()


# ---------------------------------------------------------------------- readers


def _access_error(
    exc: OSError, what: str, path: object, *, verb: str = "access"
) -> ProductNotFoundError | ProductAccessError:
    """``ProductNotFoundError`` only if ``path`` does not exist (``ENOENT``, or ``ENOTDIR``: a
    component is not a directory); any other ``OSError`` (permission, name too long, I/O) is
    :class:`ProductAccessError`. The caller raises it ``from exc``."""
    if exc.errno in (errno.ENOENT, errno.ENOTDIR):
        return ProductNotFoundError(f"{what} {_os.shown(path)} does not exist")
    return ProductAccessError(f"cannot {verb} {what} {_os.shown(path)}: {exc}")


def untrusted_directory(path: str | os.PathLike[str], what: str) -> Path:
    """Return the absolute path of an existing directory that is not itself a symlink.

    Raises:
        ProductNotFoundError, UnsafePathError.
        ProductAccessError: the operating system refused or failed the access.
    """
    candidate = Path(path)
    try:
        info = os.lstat(candidate)
    except OSError as exc:
        raise _access_error(exc, what, path) from exc
    if _os.is_link(info):
        raise UnsafePathError(f"refusing to read {what} through the symlink {_os.shown(path)}")
    if not stat.S_ISDIR(info.st_mode):
        raise UnsafePathError(f"{what} {_os.shown(path)} is not a directory")
    return candidate.absolute()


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
        raise _access_error(exc, what, path) from exc
    if _os.is_link(info):
        raise UnsafePathError(f"refusing to read {what} through the symlink {_os.shown(path)}")
    try:
        fd = _os.open(path, os.O_RDONLY | _O_NOFOLLOW | _O_BINARY | _O_NONBLOCK)
    except OSError as exc:
        if isinstance(exc, PermissionError) and stat.S_ISDIR(info.st_mode):  # Windows
            raise UnsafePathError(f"{what} {_os.shown(path)} is not a regular file") from exc
        if exc.errno == errno.ELOOP:
            raise UnsafePathError(f"refusing to read {what} through a symlink") from exc
        raise _access_error(exc, what, path, verb="open") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePathError(f"{what} {_os.shown(path)} is not a regular file")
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
                f"{what} {_os.shown(path)} is {size} bytes; the limit is {max_bytes}"
            )
        data = bytearray()
        try:
            while len(data) <= max_bytes:
                piece = handle.read(min(READ_PIECE_BYTES, max_bytes + 1 - len(data)))
                if not piece:
                    break
                data += piece
        except OSError as exc:
            raise ProductAccessError(f"cannot read {what} {_os.shown(path)}: {exc}") from exc
    if len(data) > max_bytes:  # grew after fstat
        raise LimitExceededError(f"{what} {_os.shown(path)} is larger than {max_bytes} bytes")
    return bytes(data)
