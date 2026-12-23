"""Directory access that cannot be redirected through a symbolic link.

A job writes into a directory somebody else (another process, another job, a person) can also
touch. Checking a path and then using it leaves a window in which a component can be replaced by
a symbolic link; the write then lands outside the project. Everything here walks the path one
component at a time with ``O_NOFOLLOW`` and ``dir_fd``, so a component that is a symbolic link is
refused at the moment it is opened and the descriptor that comes back is the real directory,
whatever happens to the path afterwards.

Paths given here must be absolute and already free of symbolic links (the runner stores
``os.path.realpath`` results).
"""

import contextlib
import errno
import os
import secrets
from pathlib import Path

from orss import _os
from orss.errors import UnsafeJobOutputError

__all__ = [
    "directory_is_empty",
    "open_chain",
    "open_subdirectory",
    "same_directory",
    "write_file_atomic_in",
]

_OPEN_DIR = os.O_RDONLY | _os.O_DIRECTORY | _os.O_NOFOLLOW | _os.O_CLOEXEC


def _parts(path: Path) -> tuple[str, ...]:
    if not path.is_absolute():
        raise UnsafeJobOutputError(f"output path {_os.shown(path)} must be absolute")
    return path.parts[1:]


def _open_component(fd: int, part: str, path: Path) -> int:
    try:
        return _os.open(part, _OPEN_DIR, dir_fd=fd)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise UnsafeJobOutputError(
                f"refusing output path {_os.shown(path)}: component {part!r} is a symbolic link or "
                "not a directory; outputs must stay inside their directory (was it replaced "
                "while the job ran?)"
            ) from exc
        raise


def open_chain(path: Path, *, create: bool = False) -> int:
    """Open the absolute, symlink-free directory ``path`` component by component without
    following symbolic links; with ``create`` missing directories are made (mode 0o755).

    Returns an open descriptor the caller must close.

    Raises:
        UnsafeJobOutputError: a component is a symbolic link or not a directory.
        FileNotFoundError: a component is missing and ``create`` is false.
    """
    fd = _os.open_root(path, _OPEN_DIR)
    try:
        for part in _parts(path):
            try:
                nxt = _open_component(fd, part, path)
            except FileNotFoundError:
                if not create:
                    raise
                with contextlib.suppress(FileExistsError):
                    _os.mkdir(part, 0o755, dir_fd=fd)
                nxt = _open_component(fd, part, path)
            _os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        _os.close(fd)
        raise


def open_subdirectory(parent_fd: int, name: str, *, create: bool = True) -> int:
    """Open (and with ``create`` make, mode 0o755) the directory ``name`` inside ``parent_fd``
    without following a symbolic link; returns a descriptor the caller must close.

    Raises:
        UnsafeJobOutputError: ``name`` is a symbolic link or not a directory.
        FileNotFoundError: it is missing and ``create`` is false.
    """
    path = Path(name)
    try:
        return _open_component(parent_fd, name, path)
    except FileNotFoundError:
        if not create:
            raise
    with contextlib.suppress(FileExistsError):
        _os.mkdir(name, 0o755, dir_fd=parent_fd)
    return _open_component(parent_fd, name, path)


def same_directory(path: Path, fd: int) -> bool:
    """True if ``path`` (walked without following symbolic links) is the directory ``fd`` holds."""
    try:
        probe = open_chain(path)
    except (UnsafeJobOutputError, OSError):
        return False
    try:
        a, b = _os.fstat(probe), _os.fstat(fd)
        return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)
    finally:
        _os.close(probe)


def directory_is_empty(fd: int) -> bool:
    """True if the directory open as ``fd`` has no entries."""
    return not _os.listdir(fd)


def write_file_atomic_in(dir_fd: int, name: str, text: str) -> None:
    """Create or replace ``name`` in the directory ``dir_fd`` atomically, never through a link.

    The content goes to a new temporary file (``O_EXCL | O_NOFOLLOW``) renamed over ``name``; a
    symbolic link planted at ``name`` is replaced, not followed.
    """
    tmp = f".{name}.{secrets.token_hex(4)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _os.O_NOFOLLOW | _os.O_CLOEXEC
    fd = _os.open(tmp, flags, 0o644, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        _os.rename_at(tmp, name, dir_fd=dir_fd)
    except BaseException:
        with contextlib.suppress(OSError):
            _os.unlink(tmp, dir_fd=dir_fd)
        raise


def check_free_output_dir(path: Path, jobs_root: Path, *, check_empty: bool) -> Path:
    """Validate a free output directory (a job without a project) and return its real path.

    Refused: the file system root, the home directory and its ancestors (``/Users``), the jobs
    directory and anything containing or inside it, an existing file, and with ``check_empty`` an
    existing directory that is not empty (an operation must not mix its files into somebody's
    data). A missing directory is fine; the worker creates it.

    Raises:
        UnsafeJobOutputError: the path is refused; the message says why and what is valid.
    """
    real = Path(os.path.realpath(path))
    home = Path(os.path.realpath(Path.home()))
    jobs = Path(os.path.realpath(jobs_root))
    if real == Path(real.anchor):
        raise UnsafeJobOutputError(
            "output_dir must not be the file system root; give a new or empty directory"
        )
    if real == home or real in home.parents:
        raise UnsafeJobOutputError(
            f"output_dir {_os.shown(real)} is the home directory or one of its parents; give a "
            "new or empty directory below it"
        )
    if real == jobs or jobs in real.parents or real in jobs.parents:
        raise UnsafeJobOutputError(
            f"output_dir {_os.shown(real)} overlaps the jobs directory {_os.shown(jobs)}; "
            "choose another"
        )
    if real.exists():
        if not real.is_dir():
            raise UnsafeJobOutputError(
                f"output_dir {_os.shown(real)} exists and is not a directory"
            )
        if check_empty and any(real.iterdir()):
            raise UnsafeJobOutputError(
                f"output_dir {_os.shown(real)} is an existing directory that is not empty; give a "
                "new or empty directory (jobs never write into existing data), or run the job "
                "in a project, where outputs get a directory of their own"
            )
    return real
