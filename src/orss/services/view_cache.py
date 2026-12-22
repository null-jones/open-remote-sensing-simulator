"""The cache of what the 3D view takes long to make: baked surface textures and joined meshes.

An entry's name is a digest of everything its arrays are made from, together with
:data:`VERSION`, the code that makes them and the version of numpy, so a change to any of
these leaves old entries unused. It is written to a temporary file and renamed, so servers at
the same time are safe, and carries a digest of its arrays: a damaged entry is removed and
made again. A cache that cannot be used costs time, never the result.

``ORSS_VIEW_CACHE`` names the directory, or ``off``; default: the user's cache directory.
``ORSS_TABLE_CACHE=off`` turns it off too unless ``ORSS_VIEW_CACHE`` says otherwise.
``ORSS_VIEW_CACHE_MB`` bounds the size (default 300); the entries unused longest go first.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "VERSION",
    "VIEW_CACHE_SIZE_VARIABLE",
    "VIEW_CACHE_VARIABLE",
    "cached_arrays",
    "digest_of",
    "view_cache_root",
]

VERSION = 1
"""Of what an entry holds. Raise it when the baking or joining code changes what it makes."""
VIEW_CACHE_VARIABLE = "ORSS_VIEW_CACHE"
VIEW_CACHE_SIZE_VARIABLE = "ORSS_VIEW_CACHE_MB"
_TABLE_CACHE_VARIABLE = "ORSS_TABLE_CACHE"
_DEFAULT_SIZE_MB = 300
_OFF = ("off", "0", "none")
_ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.npz")
_STALE_S = 3600.0
_DIGEST = "_digest"

Arrays = dict[str, NDArray[Any]]


def view_cache_root() -> Path | None:
    """The cache directory, or ``None`` when the cache is off or no home is known."""
    given = os.environ.get(VIEW_CACHE_VARIABLE, "").strip()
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
    return base / "orss" / "view"


@lru_cache(maxsize=1)
def _fingerprint() -> str:
    """Of the code that decides what an entry holds."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(f"{VERSION};numpy={version('numpy')};{sys.version_info[:2]}".encode())
    sources = [*sorted((package / "scene").rglob("*.py"))]
    sources += [package / "services" / "scene3d" / name for name in ("view.py", "colour.py")]
    for source in sources:
        digest.update(source.relative_to(package).as_posix().encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def digest_of(*parts: bytes | str | NDArray[Any] | None) -> str:
    """A name for an entry made from ``parts``, :data:`VERSION` and the code."""
    digest = hashlib.sha256(_fingerprint().encode())
    for part in parts:
        if part is None:
            data, kind = b"", "none"
        elif isinstance(part, str):
            data, kind = part.encode(), "str"
        elif isinstance(part, bytes):
            data, kind = part, "bytes"
        else:
            data = np.ascontiguousarray(part).tobytes()
            kind = f"{part.dtype.str}{part.shape}"
        digest.update(f"{kind}:{len(data)}:".encode())
        digest.update(data)
    return digest.hexdigest()


def _checksum(arrays: Arrays) -> NDArray[np.uint8]:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}:{array.dtype.str}{array.shape}:".encode())
        digest.update(array.tobytes())
    return np.frombuffer(digest.digest(), np.uint8)


def _read(path: Path) -> Arrays | None:
    try:
        # opened here: numpy leaves a file it cannot parse open
        with path.open("rb") as source, np.load(source, allow_pickle=False) as found:
            arrays = {name: found[name] for name in found.files}
        stored = arrays.pop(_DIGEST)
        if not np.array_equal(stored, _checksum(arrays)):
            raise ValueError("the entry does not match its digest")
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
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


def _limit_bytes() -> int:
    try:
        megabytes = int(os.environ.get(VIEW_CACHE_SIZE_VARIABLE, _DEFAULT_SIZE_MB))
    except ValueError:
        megabytes = _DEFAULT_SIZE_MB
    return max(megabytes, 0) * 1_000_000


def _trim(root: Path, limit_bytes: int) -> None:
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
        if total <= limit_bytes:
            break
        with contextlib.suppress(OSError):
            path.unlink()
            total -= size


def cached_arrays(key: str, build: Callable[[], Arrays]) -> Arrays:
    """``build()``, through the cache, under ``key`` (:func:`digest_of`)."""
    root = view_cache_root()
    if root is None:
        return build()
    path = root / f"{key}.npz"
    if path.is_file() and not path.is_symlink():
        found = _read(path)
        if found is not None:
            return found
    arrays = build()
    with contextlib.suppress(OSError, ValueError):
        _write(path, arrays)
        _trim(root, _limit_bytes())
    return arrays
