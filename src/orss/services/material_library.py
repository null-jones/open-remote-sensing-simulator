"""Building the material library ahead of the first view that needs it.

With ``ORSS_OPENSPECLIB_DIR`` set (and no ``ORSS_MATERIAL_PACK``), the first use of a measured
material builds the starter pack, some 45 CPU seconds. :func:`warm_material_library` does that
in a separate process, so the server goes on answering meanwhile; the pack is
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
from orss.services.pack_cache import (
    build_share,
    cached_starter_pack,
    pack_cache_root,
    starter_pack_cached,
)
from orss.services.run.plan import MATERIAL_PACK_VARIABLE

__all__ = [
    "MaterialLibraryBuilding",
    "material_library_building",
    "material_library_share",
    "material_library_warming",
    "warm_material_library",
]

_OPENSPECLIB = "ORSS_OPENSPECLIB_DIR"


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
    """Whether the material library is being built now: here, in the background or by
    another process, such as a simulation."""
    return _building > 0 or (_wanted() is not None and build_share()[0])


def material_library_share() -> float | None:
    """How much of the build is done, 0 to 1, where that is known."""
    return None if _wanted() is None else build_share()[1]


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
        # -P: a json.py in the folder the server was started from is not run
        process = subprocess.Popen(  # noqa: S603 - this interpreter and this module
            [sys.executable, "-P", "-m", __name__],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(process.kill)
        process.wait()  # a failure shows again, with its message, when the library is used
        atexit.unregister(process.kill)


def main() -> None:
    """Build and cache the starter pack.

    At normal priority: a view or a simulation soon waits for it, and a process cannot raise
    its own priority again without privileges."""
    cached_starter_pack()


if __name__ == "__main__":
    main()
