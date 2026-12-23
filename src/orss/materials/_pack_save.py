"""Atomic writing of a pack file."""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import pyarrow as pa

from orss import _os
from orss.errors import OrssError, PackExistsError, PackWriteError


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(directory, flags)
    except OSError:  # pragma: no cover - platform dependent
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)


def _check_target(target: Path, *, overwrite: bool) -> None:
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return
    if _os.is_link(info):
        raise PackWriteError(f"refusing to write through the symbolic link {_os.shown(target)}")
    if not stat.S_ISREG(info.st_mode):
        raise PackWriteError(
            f"{_os.shown(target)} exists and is not a regular file (a directory?); "
            "give the name of the pack file"
        )
    if not overwrite:
        raise PackExistsError(f"{target} exists; pass overwrite=True to replace it")


def _commit(temporary: Path, target: Path, *, overwrite: bool) -> None:
    if overwrite:
        _check_target(target, overwrite=True)
        _os.replace(temporary, target)
        return
    try:
        os.link(temporary, target)
    except FileExistsError:
        _check_target(target, overwrite=False)  # a directory or symlink: its own error
        raise PackExistsError(f"{target} exists; pass overwrite=True to replace it") from None
    except OSError as exc:
        if exc.errno not in (
            errno.EPERM,
            errno.ENOTSUP,
            errno.EOPNOTSUPP,
            errno.EXDEV,
            errno.ENOSYS,
        ):
            raise
        # A file system without hard links: not atomic against another creator of the name.
        _check_target(target, overwrite=False)
        _os.rename(temporary, target)
        return
    with contextlib.suppress(OSError):  # committed already; a stray temporary is only clutter
        _os.remove_file(temporary)


def atomic_write(target: Path, write: Callable[[BinaryIO], None], *, overwrite: bool) -> None:
    """Write through a hidden temporary sibling; see :meth:`MaterialPack.save`."""
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        _check_target(target, overwrite=overwrite)
        fd = os.open(temporary, flags | getattr(os, "O_BINARY", 0), 0o666)
    except OSError as exc:
        if isinstance(exc, OrssError):
            raise
        raise PackWriteError(f"cannot write {_os.shown(target)}: {exc}") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        _commit(temporary, target, overwrite=overwrite)
    except BaseException as exc:
        with contextlib.suppress(OSError):
            _os.remove_file(temporary)
        if isinstance(exc, OrssError) or not isinstance(exc, OSError | pa.ArrowException):
            raise
        raise PackWriteError(f"cannot write {_os.shown(target)}: {exc}") from exc
    _fsync_directory(target.parent)
