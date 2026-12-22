"""Building the material library ahead of the first view that needs it.

With ``ORSS_OPENSPECLIB_DIR`` set (and no ``ORSS_MATERIAL_PACK``), the first use of a measured
material builds the starter pack, some 45 CPU seconds. :func:`warm_material_library` does that
in a separate process at low priority, so the server goes on answering meanwhile; the pack is
then read from the cache (:mod:`orss.services.pack_cache`). Without a cache there is nowhere
to leave it, and the first view builds it as before.

``python -m orss.services.material_library`` is that process.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import subprocess
import sys
import threading
from collections.abc import Iterator

from orss.errors import OrssError
from orss.services.pack_cache import cached_starter_pack, pack_cache_root, starter_pack_cached
from orss.services.run.plan import MATERIAL_PACK_VARIABLE

__all__ = [
    "MaterialLibraryBuilding",
    "material_library_building",
    "material_library_warming",
    "warm_material_library",
]

_OPENSPECLIB = "ORSS_OPENSPECLIB_DIR"
_NICENESS = 10


class MaterialLibraryBuilding(Exception):  # noqa: N818 - a state to wait out, not an error
    """A view needs the material library while the background build is still at it."""


_lock = threading.Lock()
_warming: threading.Thread | None = None
_warmed: set[str] = set()
_building = 0


def _wanted() -> str | None:
    """The release folder the library is built from, or ``None`` if none is to be built."""
    if os.environ.get(MATERIAL_PACK_VARIABLE):
        return None
    return os.environ.get(_OPENSPECLIB) or None


@contextlib.contextmanager
def building() -> Iterator[None]:
    """Count a build in progress, for :func:`material_library_building`."""
    global _building
    with _lock:
        _building += 1
    try:
        yield
    finally:
        with _lock:
            _building -= 1


def material_library_building() -> bool:
    """Whether the material library is being built now, here or in the background."""
    return _building > 0


def material_library_warming() -> bool:
    """Whether the background task has yet to finish."""
    thread = _warming
    return thread is not None and thread.is_alive()


def warm_material_library() -> None:
    """Start building the material library in the background, if one is configured, it is not
    cached yet and no build was started for it before. Returns at once."""
    global _warming
    folder = _wanted()
    with _lock:
        if folder is None or folder in _warmed or pack_cache_root() is None:
            return
        _warmed.add(folder)
        _warming = threading.Thread(target=_warm, name="orss-material-library", daemon=True)
        _warming.start()


def _warm() -> None:
    try:
        if starter_pack_cached():
            return
    except (OrssError, OSError):
        return  # the first view that needs the library says what is wrong
    with building():
        process = subprocess.Popen(  # noqa: S603 - this interpreter and this module
            [sys.executable, "-m", __name__],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(process.kill)
        process.wait()  # a failure shows again, with its message, when the library is used
        atexit.unregister(process.kill)


def main() -> None:
    """Build and cache the starter pack, giving way to everything else."""
    if hasattr(os, "nice"):
        # refused (macOS) where the priority cannot go that low: build all the same
        with contextlib.suppress(OSError):
            os.nice(_NICENESS)
    cached_starter_pack()


if __name__ == "__main__":
    main()
