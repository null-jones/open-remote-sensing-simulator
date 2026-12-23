"""The cache of atmosphere tables that runs use: on by default, bounded, switchable.

:class:`~orss.atmosphere.cache.TableCache` keys an entry by the backend (its version holds
every setting, the solar spectrum's digest and the gas table's checksum), state, geometry and
grid, writes atomically and checks an entry's content hash on reading. This module adds where
it lives, a size limit, and a sub-directory per fingerprint of the code that computes the
tables, so that a changed program never reads an earlier program's results.

``ORSS_TABLE_CACHE`` names the directory, or ``off``; default: the user's cache directory.
``ORSS_TABLE_CACHE_MB`` bounds its size (default 500); the entries unused longest go first.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sys
import warnings
from collections.abc import Iterable
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from orss.atmosphere.cache import TableCache, backend_class_name, cache_key
from orss.atmosphere.model import AtmosphereState, AtmosphereTables, Backend, SunViewGeometry
from orss.atmosphere.views import VIEW_LATTICE_VERSION, ViewNode, view_nodes
from orss.core import SpectralGrid
from orss.errors import (
    CacheDirectoryError,
    CacheEntryPathError,
    CacheStoreError,
    CacheStoreWarning,
)

if TYPE_CHECKING:
    from orss.atmosphere.discrete_ordinates import DiscreteOrdinatesBackend

__all__ = [
    "TABLE_CACHE_SIZE_VARIABLE",
    "TABLE_CACHE_VARIABLE",
    "cache_problem",
    "cached_compute",
    "cached_views",
    "has_entry",
    "has_view_entries",
    "table_cache_root",
]

TABLE_CACHE_VARIABLE = "ORSS_TABLE_CACHE"
TABLE_CACHE_SIZE_VARIABLE = "ORSS_TABLE_CACHE_MB"
_DEFAULT_SIZE_MB = 500
_OFF = ("off", "0", "none")
_FINGERPRINT_NAME = re.compile(r"[0-9a-f]{16}")
_ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.npz")


def table_cache_root() -> Path | None:
    """The cache directory, or ``None`` when the cache is off or no home is known."""
    given = os.environ.get(TABLE_CACHE_VARIABLE, "").strip()
    if given.lower() in _OFF:
        return None
    if given:
        try:
            return Path(given).expanduser()
        except RuntimeError:  # no home directory
            return Path(given)
    try:
        if sys.platform == "darwin":
            base = Path.home() / "Library" / "Caches"
        else:
            base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    except RuntimeError:  # no home directory
        return None
    return base / "orss" / "atmosphere-tables"


@lru_cache(maxsize=1)
def _fingerprint() -> str:
    """Of the sources under ``orss.atmosphere`` and ``orss.core`` and of the numerical
    libraries' versions: what the tables' values depend on besides the request."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for part in ("atmosphere", "core"):
        for source in sorted((package / part).rglob("*.py")):
            digest.update(source.relative_to(package).as_posix().encode())
            digest.update(source.read_bytes())
    for name in ("numpy", "scipy", "PythonicDISORT"):
        digest.update(f"{name}={version(name)};".encode())
    digest.update(f"{sys.version_info[:2]}".encode())
    return digest.hexdigest()[:16]


def _limit_bytes() -> int:
    try:
        megabytes = int(os.environ.get(TABLE_CACHE_SIZE_VARIABLE, _DEFAULT_SIZE_MB))
    except ValueError:
        megabytes = _DEFAULT_SIZE_MB
    return max(megabytes, 0) * 1_000_000


def _trim(root: Path, limit_bytes: int) -> None:
    """Remove the entries unused longest until the cache fits. Only files named like entries,
    in directories named like fingerprints, are ever touched."""
    entries: list[tuple[float, int, Path]] = []
    with contextlib.suppress(OSError):
        for folder in root.iterdir():
            if not _FINGERPRINT_NAME.fullmatch(folder.name) or folder.is_symlink():
                continue
            for path in folder.iterdir():
                if _ENTRY_NAME.fullmatch(path.name):
                    with contextlib.suppress(OSError):
                        stat = path.lstat()
                        entries.append((stat.st_mtime, stat.st_size, path))
    total = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries):
        if total <= limit_bytes:
            break
        with contextlib.suppress(OSError):
            path.unlink()
            total -= size
            path.parent.rmdir()  # only if now empty


def has_entry(
    backend: Backend, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
) -> bool:
    """Whether :func:`cached_compute` will find these tables stored (the entry is not read,
    so a damaged one counts and is then computed again)."""
    root = table_cache_root()
    if root is None:
        return False
    key = cache_key(
        backend.name, backend.version, backend_class_name(backend), state, geometry, grid
    )
    return (root / _fingerprint() / f"{key}.npz").is_file()


def has_view_entries(
    backend: Backend,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
    nodes: Iterable[ViewNode],
) -> bool:
    """:func:`has_entry` for every node :func:`cached_views` would be asked for."""
    root = table_cache_root()
    if root is None:
        return False
    folder = root / _fingerprint()
    return all(
        (
            folder
            / (
                cache_key(
                    backend.name,
                    backend.version,
                    backend_class_name(backend),
                    state,
                    node.geometry(geometry),
                    grid,
                    _view_entry(node),
                )
                + ".npz"
            )
        ).is_file()
        for node in view_nodes(nodes)
    )


def _view_entry(node: ViewNode) -> tuple[int, int, int]:
    return (VIEW_LATTICE_VERSION, node.zenith_index, node.azimuth_index)


def cache_problem() -> str | None:
    """Why the cache that is switched on cannot be used, or ``None``."""
    root = table_cache_root()
    if root is None:
        return None
    try:
        TableCache(root / _fingerprint())
    except CacheDirectoryError as exc:
        return f"atmosphere tables are not kept, every run computes them again: {exc}"
    return None


def cached_compute(
    backend: Backend, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
) -> AtmosphereTables:
    """``backend.compute(...)`` through the cache. A cache that cannot be used (directory not
    writable) costs time, never the result."""
    root = table_cache_root()
    if root is None:
        return backend.compute(state, geometry, grid)
    try:
        cache = TableCache(root / _fingerprint())
    except CacheDirectoryError:
        return backend.compute(state, geometry, grid)
    tables = cache.get_or_compute(backend, state, geometry, grid)
    key = cache_key(
        backend.name, backend.version, backend_class_name(backend), state, geometry, grid
    )
    with contextlib.suppress(OSError):
        os.utime(cache.directory / f"{key}.npz")  # used now: trimmed last
    _trim(root, _limit_bytes())
    return tables


def cached_views(
    backend: DiscreteOrdinatesBackend,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
    nodes: Iterable[ViewNode],
) -> dict[ViewNode, AtmosphereTables]:
    """``backend.compute_views(...)`` through the cache, one entry per node: stored nodes are
    read, the others computed together. A node's tables do not depend on which were asked for
    with it, so neither does what is stored."""
    wanted = view_nodes(nodes)
    root = table_cache_root()
    cache = None
    if root is not None:
        with contextlib.suppress(CacheDirectoryError):
            cache = TableCache(root / _fingerprint())
    if root is None or cache is None:
        return backend.compute_views(state, geometry, grid, wanted)

    found = {
        node: cache.get(backend, state, node.geometry(geometry), grid, _view_entry(node))
        for node in wanted
    }
    missing = [node for node, tables in found.items() if tables is None]
    if missing:
        for node, tables in backend.compute_views(state, geometry, grid, missing).items():
            found[node] = tables
            try:
                cache.put(tables, backend, _view_entry(node))
            except (CacheStoreError, CacheEntryPathError) as exc:
                warnings.warn(
                    CacheStoreWarning(f"computed tables returned but not cached: {exc}"),
                    stacklevel=2,
                )
    for node in wanted:
        key = cache_key(
            backend.name,
            backend.version,
            backend_class_name(backend),
            state,
            node.geometry(geometry),
            grid,
            _view_entry(node),
        )
        with contextlib.suppress(OSError):
            os.utime(cache.directory / f"{key}.npz")  # used now: trimmed last
    _trim(root, _limit_bytes())
    return {node: tables for node, tables in found.items() if tables is not None}
