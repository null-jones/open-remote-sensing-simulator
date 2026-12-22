"""The calibration tables of layered surfaces, kept between processes.

They take seconds to measure and depend only on their parameters, so each is stored under a
name made of the parameters and of the code, the core (Rust or Python) and the libraries that
compute it, in the user's cache directory (:mod:`orss._array_cache`). What is read back equals
what was computed to the bit.

``ORSS_SURFACE_CACHE`` names the directory, or ``off``; ``ORSS_TABLE_CACHE=off`` switches it
off too unless ``ORSS_SURFACE_CACHE`` says otherwise. ``ORSS_SURFACE_CACHE_MB`` bounds its
size (default 50); the entries unused longest go first.
"""

from __future__ import annotations

import hashlib
import platform
import sys
from collections.abc import Callable
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from orss import rust_core
from orss._array_cache import cache_root, cached_in, limit_bytes

SURFACE_CACHE_VARIABLE = "ORSS_SURFACE_CACHE"
SURFACE_CACHE_SIZE_VARIABLE = "ORSS_SURFACE_CACHE_MB"
_DEFAULT_SIZE_MB = 50
_SOURCES = ("_common.py", "noise.py", "weights.py")


@lru_cache(maxsize=1)
def _fingerprint() -> str:
    """Of what a table's values depend on besides its parameters."""
    digest = hashlib.sha256(
        f"numpy={version('numpy')};scipy={version('scipy')};{sys.version_info[:2]};"
        f"{platform.machine()}".encode()
    )
    for name in _SOURCES:
        digest.update(f"{name}\0".encode())
        digest.update((Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()


def stored_table(
    kind: str,
    parameters: tuple[object, ...],
    build: Callable[[], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """``build()``, through the cache; read-only. ``kind`` and ``parameters`` (nested tuples
    of Python floats) name the table among those of the same code."""
    core = rust_core.core_in_use()  # the last bits may differ between the cores
    key = hashlib.sha256(
        f"{_fingerprint()}\0{core['name']} {core['version']}\0{kind}\0{parameters!r}".encode()
    ).hexdigest()
    table = cached_in(
        cache_root(SURFACE_CACHE_VARIABLE, "surface-tables"),
        key,
        lambda: {"table": build()},
        limit_bytes(SURFACE_CACHE_SIZE_VARIABLE, _DEFAULT_SIZE_MB),
    )["table"]
    table.setflags(write=False)
    return table
