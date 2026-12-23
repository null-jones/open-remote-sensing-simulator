"""Advisory locks between processes that share a folder."""

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from orss import _os

__all__ = ["held"]

_PAUSE_S = 0.2


@contextmanager
def held(path: Path, taken: Callable[[str], None], *, remove: bool = False) -> Iterator[None]:
    """Hold an exclusive lock on the file ``path``, which keeps the holder's process id.

    While another holds it, ``taken(its process id)`` is called, again and again: it raises
    to give up, or returns to try again shortly. The system frees the lock of a process that
    dies. With ``remove`` the file is deleted on release.
    """
    while True:
        descriptor = _os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        if not _os.lock(descriptor):
            owner = _os.pread(descriptor, 32, 0).decode(errors="replace").strip()
            _os.close(descriptor)
            taken(owner or "unknown")
            time.sleep(_PAUSE_S)
            continue
        try:
            current = path.stat().st_ino
        except FileNotFoundError:
            current = None
        if current == _os.fstat(descriptor).st_ino:
            break
        _os.close(descriptor)  # its holder removed it as we locked it
    try:
        os.ftruncate(descriptor, 0)
        _os.pwrite(descriptor, str(os.getpid()).encode(), 0)
        yield
    finally:
        if remove:
            _os.remove_locked(descriptor, path)
        else:
            _os.close(descriptor)
