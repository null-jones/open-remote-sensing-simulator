"""Small file helpers for the jobs directory: atomic replace, bounded reads, advisory locks.

``orss.io._fs`` offers atomic writes, but importing it imports ``orss.io`` (zarr, numpy),
about 0.8 s on a warm cache, paid by every worker process and by every program that imports
``orss.services``. The job runner needs only the few lines below, so it has its own.
"""

import contextlib
import fcntl
import os
import secrets
from collections.abc import Iterator
from pathlib import Path

__all__ = ["file_lock", "lock_is_held", "read_bounded", "tail_lines", "write_atomic"]


def write_atomic(path: Path, text: str, *, durable: bool = True) -> None:
    """Replace ``path`` with ``text`` atomically (temporary sibling, ``os.replace``).

    A reader sees the old or the new content, never a mixture. ``durable`` also fsyncs the file
    before the rename (state files); progress updates skip that.
    """
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        tmp.replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def read_bounded(path: Path, max_bytes: int) -> str:
    """Read at most ``max_bytes`` of ``path`` as UTF-8 (undecodable bytes replaced)."""
    with path.open("rb") as handle:
        return handle.read(max_bytes).decode("utf-8", errors="replace")


def tail_lines(path: Path, max_lines: int, max_bytes: int = 1 << 16) -> list[str]:
    """The last ``max_lines`` lines of ``path``, reading at most ``max_bytes`` from its end."""
    if max_lines <= 0:
        return []
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - max_bytes))
            data = handle.read()
    except FileNotFoundError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]  # the first line is probably cut
    return lines[-max_lines:]


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive ``flock`` on ``path`` (created if needed) for the block.

    Each call opens its own descriptor, so the lock excludes other threads and processes alike
    but must not be nested. The kernel drops it if the holder dies.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def lock_is_held(path: Path) -> bool:
    """True if some open descriptor holds an ``flock`` on ``path`` (a missing file: False)."""
    try:
        fd = os.open(path, os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)
