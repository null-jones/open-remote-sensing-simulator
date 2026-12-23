"""The cache of what the 3D view takes long to make: baked surface textures and joined meshes.

An entry's name is a digest of everything its arrays are made from, together with
:data:`VERSION`, the code that makes them and the version of numpy, so a change to any of
these leaves old entries unused. The files are kept as :mod:`orss._array_cache` keeps them.

``ORSS_VIEW_CACHE`` names the directory, or ``off``; default: the user's cache directory.
``ORSS_TABLE_CACHE=off`` turns it off too unless ``ORSS_VIEW_CACHE`` says otherwise.
``ORSS_VIEW_CACHE_MB`` bounds the size (default 300); the entries unused longest go first.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss._array_cache import Arrays, cache_root, cached_in, limit_bytes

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
_DEFAULT_SIZE_MB = 300


def view_cache_root() -> Path | None:
    """The cache directory, or ``None`` when the cache is off or no home is known."""
    return cache_root(VIEW_CACHE_VARIABLE, "view")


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


def cached_arrays(key: str, build: Callable[[], Arrays]) -> Arrays:
    """``build()``, through the cache, under ``key`` (:func:`digest_of`)."""
    limit = limit_bytes(VIEW_CACHE_SIZE_VARIABLE, _DEFAULT_SIZE_MB)
    return cached_in(view_cache_root(), key, build, limit)
