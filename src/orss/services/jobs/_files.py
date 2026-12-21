"""Small file helpers for the jobs directory: text writes and reads, line tails, advisory locks.

Writes and bounded reads are :mod:`orss._fsutil` (dependency-free, so a worker pays nothing to
import it); the helpers here only adapt it to text and to the jobs directory's file names.
"""

import contextlib
import fcntl
import os
from collections.abc import Iterator
from pathlib import Path

from orss._fsutil import atomic_write, read_untrusted

__all__ = ["file_lock", "lock_is_held", "read_small_text", "tail_lines", "write_text"]


def write_text(path: Path, text: str, *, durable: bool = True) -> None:
    """Replace ``path`` with ``text`` atomically (:func:`orss._fsutil.atomic_write`).

    A reader sees the old or the new content, never a mixture, and a symbolic link or a
    directory at ``path`` is refused. ``durable`` also syncs the file and its directory to disk
    (state files); progress updates pass ``False``. ``path.name`` may have one leading dot
    (``.config.json``).

    Raises:
        OSError: the operating system failed; nothing is left behind.
        orss.errors.ProductError: ``path`` is a symbolic link or not a regular file.
    """
    atomic_write(
        path.parent,
        path.name,
        text.encode("utf-8"),
        overwrite=True,
        durable=durable,
        allow_hidden=True,
    )


def read_small_text(path: Path, max_bytes: int) -> str:
    """Read ``path`` as UTF-8 (undecodable bytes replaced), refusing more than ``max_bytes`` and
    never following a symbolic link (:func:`orss._fsutil.read_untrusted`).

    Raises:
        orss.errors.ProductError: it is missing (``ProductNotFoundError``), larger than
            ``max_bytes`` (``LimitExceededError``), a symbolic link or not a regular file
            (``UnsafePathError``) or unreadable (``ProductAccessError``).
    """
    return read_untrusted(path, "jobs directory file", max_bytes).decode("utf-8", errors="replace")


def tail_lines(path: Path, max_lines: int, max_bytes: int = 1 << 16) -> list[str]:
    """The last ``max_lines`` whole lines of ``path``, reading at most ``max_bytes`` from its end.

    A line is whole if it starts at the beginning of the file or just after a line feed. When
    the read window starts inside a line, that cut line is dropped; when it starts exactly at a
    line start, that line is kept. A last line without a line feed is kept (a process that
    died mid-line leaves one). Lines are split on ``\\n`` only.
    """
    if max_lines <= 0:
        return []
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            start = max(0, size - max_bytes)
            handle.seek(max(0, start - 1))
            data = handle.read()
    except FileNotFoundError:
        return []
    cut = False
    if start > 0:
        cut = (
            data[:1] != b"\n"
        )  # the byte before the window decides whether its first line is whole
        data = data[1:]
    pieces = data.split(b"\n")
    if pieces and pieces[-1] == b"":
        pieces.pop()
    if cut and pieces:
        pieces = pieces[1:]
    lines = [p.rstrip(b"\r").decode("utf-8", errors="replace") for p in pieces]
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
