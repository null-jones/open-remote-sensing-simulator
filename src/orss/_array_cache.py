"""A bounded directory of named arrays, shared by the caches of the 3D view and of the surface
calibration tables.

An entry is one ``<64 hex>.npz`` file. It is written to a temporary file and renamed, so
processes at the same time are safe, holds a digest of its arrays, and is read without pickle:
an entry that cannot be read or does not match its digest is removed and made again. A cache
that cannot be used costs time, never the result. The caller puts into the name everything the
arrays depend on, including the code that makes them.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["Arrays", "cache_root", "cached_in", "limit_bytes"]

Arrays = dict[str, NDArray[Any]]

_OFF = ("off", "0", "none")
_TABLE_CACHE_VARIABLE = "ORSS_TABLE_CACHE"
_ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.npz")
_STALE_S = 3600.0
_DIGEST = "_digest"


def cache_root(variable: str, folder: str) -> Path | None:
    """The directory ``variable`` names, else ``folder`` in the user's cache directory, or
    ``None`` when the cache is off or no home is known. ``off`` in ``variable`` switches it
    off; so does ``ORSS_TABLE_CACHE=off`` while ``variable`` says nothing."""
    given = os.environ.get(variable, "").strip()
    switch = given or os.environ.get(_TABLE_CACHE_VARIABLE, "").strip()
    if switch.lower() in _OFF:
        return None
    if given:
        return Path(given)
    try:
        if sys.platform == "darwin":
            base = Path.home() / "Library" / "Caches"
        else:
            base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    except RuntimeError:  # no home directory
        return None
    return base / "orss" / folder


def limit_bytes(variable: str, default_mb: int) -> int:
    """The size limit ``variable`` sets in megabytes, else ``default_mb``."""
    try:
        megabytes = int(os.environ.get(variable, default_mb))
    except ValueError:
        megabytes = default_mb
    return max(megabytes, 0) * 1_000_000


def _checksum(arrays: Arrays) -> NDArray[np.uint8]:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}:{array.dtype.str}{array.shape}:".encode())
        digest.update(array.tobytes())
    return np.frombuffer(digest.digest(), np.uint8)


def _read(path: Path) -> Arrays | None:
    try:
        if not path.is_file() or path.is_symlink():
            return None
        # opened here: numpy leaves a file it cannot parse open
        with path.open("rb") as source, np.load(source, allow_pickle=False) as found:
            arrays = {name: found[name] for name in found.files}
        stored = arrays.pop(_DIGEST)
        if not np.array_equal(stored, _checksum(arrays)):
            raise ValueError("the entry does not match its digest")
    except Exception:  # damaged bytes make zipfile and numpy raise many kinds
        with contextlib.suppress(OSError):
            path.unlink()
        return None
    with contextlib.suppress(OSError):
        os.utime(path)  # used now: trimmed last
    return arrays


def _write(path: Path, arrays: Arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as out:
            np.savez(out, **arrays, **{_DIGEST: _checksum(arrays)})  # type: ignore[arg-type]
        Path(name).replace(path)
    finally:
        with contextlib.suppress(OSError):
            Path(name).unlink()


def _trim(root: Path, limit: int) -> None:
    """Remove the entries unused longest until the cache fits, and temporary files left
    behind. Only files named like these are touched."""
    entries: list[tuple[float, int, Path]] = []
    with contextlib.suppress(OSError):
        for path in root.iterdir():
            with contextlib.suppress(OSError):
                stat = path.lstat()
                if _ENTRY_NAME.fullmatch(path.name):
                    entries.append((stat.st_mtime, stat.st_size, path))
                elif path.suffix == ".tmp" and time.time() - stat.st_mtime > _STALE_S:
                    path.unlink()
    total = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries):
        if total <= limit:
            break
        with contextlib.suppress(OSError):
            path.unlink()
            total -= size


def cached_in(root: Path | None, key: str, build: Callable[[], Arrays], limit: int) -> Arrays:
    """``build()``, through the cache in ``root`` (``None``: no cache) under ``key``, 64
    hexadecimal digits. ``limit`` is the size of the whole cache in bytes."""
    if root is None:
        return build()
    path = root / f"{key}.npz"
    found = _read(path)
    if found is not None:
        return found
    arrays = build()
    with contextlib.suppress(OSError, ValueError):
        _write(path, arrays)
        _trim(root, limit)
    return arrays
