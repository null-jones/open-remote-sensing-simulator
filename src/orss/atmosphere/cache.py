"""A disk cache for atmosphere tables.

Backends can be slow, so their :class:`~orss.atmosphere.model.AtmosphereTables` are stored on
disk and reused when the same ``(backend name, backend version, state, geometry, grid)``
recurs. A wrong hit would silently corrupt every simulation that used it, so two things are
strict: the key (:func:`cache_key`) covers every input, and a stored entry is trusted only
after it has been validated against the request (see :meth:`TableCache.get`).

**Key encoding** (:func:`cache_key`): SHA-256 over, in this order,

1. text ``"orss.atmosphere.cache.v1"`` (the cache format version),
2. text backend name, text backend version,
3. the five :class:`AtmosphereState` fields in declaration order, each a little-endian
   float64,
4. the five :class:`SunViewGeometry` fields in declaration order, each a little-endian
   float64,
5. the grid wavelengths as an array.

A *text* is its UTF-8 byte length (u64 big-endian) then the bytes. An *array* is its number
of axes (u64 big-endian), each extent (u64 big-endian), then the values as little-endian
float64 in C order. Every float is first normalised (``-0.0`` becomes ``0.0``).

**File layout**: ``<directory>/<key>.npz``, an *uncompressed* ``numpy.savez`` archive (the
tables are small, and uncompressed keeps writes fast and byte-deterministic) holding the
eight table arrays under their field names, ``grid_wavelength_nm``, and ``metadata_json``, a
1-D ``uint8`` array of the UTF-8 JSON metadata. Loaded with ``allow_pickle=False`` only.

Entries are written with permissions ``0600`` (``mkstemp``); a cache is private to its user.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import struct
import tempfile
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    Backend,
    IsotropicSky,
    SkyBasis,
    SunViewGeometry,
)
from orss.core import SpectralGrid
from orss.errors import (
    BackendResultMismatchError,
    CacheDirectoryError,
    CacheEntryPathError,
    UnsupportedSkyBasisError,
)

__all__ = ["CACHE_FORMAT_VERSION", "TableCache", "cache_key"]

CACHE_FORMAT_VERSION = "orss.atmosphere.cache.v1"

_ARRAY_FIELDS = (
    "solar_irradiance_toa_w_m2_nm",
    "direct_irradiance_normal_w_m2_nm",
    "sky_radiance_coeff_w_m2_sr_nm",
    "transmittance_up",
    "path_radiance_w_m2_sr_nm",
    "spherical_albedo",
    "two_way_direct_w_m2_nm",
    "two_way_sky_w_m2_sr_nm",
)
_GRID_MEMBER = "grid_wavelength_nm"
_METADATA_MEMBER = "metadata_json"
_MEMBERS = (*_ARRAY_FIELDS, _GRID_MEMBER, _METADATA_MEMBER)
_METADATA_KEYS = frozenset(
    {
        "format_version",
        "key",
        "backend_name",
        "backend_version",
        "state",
        "geometry",
        "sky_basis_names",
        "two_way_resolved",
        "content_hash",
    }
)
_ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.npz")
_F8 = np.dtype("<f8")

# Sky bases are rebuilt from their names; only value objects without parameters belong here.
_SKY_BASIS_REGISTRY: dict[str, Callable[[], SkyBasis]] = {"isotropic": IsotropicSky}


def _update_text(digest: Any, value: str) -> None:
    raw = value.encode("utf-8")
    digest.update(struct.pack(">Q", len(raw)))
    digest.update(raw)


def _update_array(digest: Any, value: NDArray[np.float64]) -> None:
    digest.update(struct.pack(">Q", value.ndim))
    for extent in value.shape:
        digest.update(struct.pack(">Q", extent))
    digest.update((value + 0.0).astype("<f8").tobytes(order="C"))


def cache_key(
    backend_name: str,
    backend_version: str,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
) -> str:
    """SHA-256 hex digest identifying a table request; see the module docstring for the
    byte encoding. Identical across processes, platforms and ``PYTHONHASHSEED``.

    Args:
        backend_name: backend name.
        backend_version: backend version.
        state: atmosphere state (fields in their units).
        geometry: sun-view geometry (angles in degrees, distance in AU).
        grid: wavelength grid, nm.
    """
    digest = hashlib.sha256()
    _update_text(digest, CACHE_FORMAT_VERSION)
    _update_text(digest, backend_name)
    _update_text(digest, backend_version)
    for group in (state, geometry):
        for f in fields(group):
            digest.update(struct.pack("<d", getattr(group, f.name) + 0.0))
    _update_array(digest, grid.wavelength_nm)
    return digest.hexdigest()


def _group_dict(group: AtmosphereState | SunViewGeometry) -> dict[str, float]:
    return {f.name: float(getattr(group, f.name)) for f in fields(group)}


def _write_npz(file: IO[bytes], arrays: dict[str, NDArray[Any]]) -> None:
    """Write the archive members in the given (fixed) order. The zip entries carry the zip
    default timestamp (1980-01-01), so equal arrays give identical bytes."""
    np.savez(file, **arrays)  # type: ignore[arg-type]


def _entry_arrays(tables: AtmosphereTables, key: str) -> dict[str, NDArray[Any]]:
    metadata = {
        "format_version": CACHE_FORMAT_VERSION,
        "key": key,
        "backend_name": tables.backend_name,
        "backend_version": tables.backend_version,
        "state": _group_dict(tables.state),
        "geometry": _group_dict(tables.geometry),
        "sky_basis_names": [b.name for b in tables.sky_bases],
        "two_way_resolved": tables.two_way_resolved,
        "content_hash": tables.content_hash(),
    }
    text = json.dumps(metadata, sort_keys=True, allow_nan=False, separators=(",", ":"))
    arrays: dict[str, NDArray[Any]] = {
        name: np.ascontiguousarray(getattr(tables, name), dtype=_F8) for name in _ARRAY_FIELDS
    }
    arrays[_GRID_MEMBER] = np.ascontiguousarray(tables.grid.wavelength_nm, dtype=_F8)
    arrays[_METADATA_MEMBER] = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    return arrays


class TableCache:
    """A directory of cached atmosphere tables, one ``<key>.npz`` file per entry.

    The directory is always given explicitly (no default location). It is created, with
    parents, if it does not exist; a path that exists and is not a directory is refused.

    Args:
        directory: cache directory.

    Raises:
        CacheDirectoryError: ``directory`` is a file, or cannot be created.
    """

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        path = Path(directory)
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CacheDirectoryError(
                f"cache directory {str(path)!r} is not a directory and cannot be created: {exc}"
            ) from exc
        self._directory = path

    @property
    def directory(self) -> Path:
        """The cache directory."""
        return self._directory

    def _path(self, key: str) -> Path:
        return self._directory / f"{key}.npz"

    def keys(self) -> tuple[str, ...]:
        """Keys of the entries currently in the directory, sorted (not validated)."""
        names = [
            entry.name[: -len(".npz")]
            for entry in os.scandir(self._directory)
            if _ENTRY_NAME.fullmatch(entry.name)
        ]
        return tuple(sorted(names))

    def __len__(self) -> int:
        return len(self.keys())

    def clear(self) -> None:
        """Remove every entry (and only entries; a symlink entry is unlinked, never
        followed)."""
        for key in self.keys():
            self._path(key).unlink(missing_ok=True)

    def get(
        self,
        backend: Backend,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        grid: SpectralGrid,
    ) -> AtmosphereTables | None:
        """The cached tables for the request, or ``None``.

        An entry is trusted only if the file loads; the format version matches; the stored
        key equals the requested key; the stored backend name and version, state, geometry
        and grid equal the request exactly; every sky basis name is registered; the tables
        rebuild through the :class:`AtmosphereTables` constructor; and the rebuilt tables'
        ``content_hash()`` equals the stored one. Any failure is a miss and the bad file is
        removed. An entry path that is a symlink is a miss and is left alone.
        """
        key = cache_key(backend.name, backend.version, state, geometry, grid)
        path = self._path(key)
        if path.is_symlink() or not path.exists():
            return None
        tables = self._load(path, key, backend.name, backend.version, state, geometry, grid)
        if tables is None:
            # An OSError (e.g. a directory in the entry's place) is still just a miss.
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        return tables

    def put(self, tables: AtmosphereTables) -> None:
        """Store ``tables`` under the key of their own backend, state, geometry and grid.

        The write is atomic: a uniquely named temporary file in the same directory is
        written, flushed and fsynced, then moved into place with :func:`os.replace`; on any
        failure (including ``KeyboardInterrupt``) it is removed. The tables are not modified.

        Raises:
            UnsupportedSkyBasisError: a sky basis name is not in the registry (the entry
                could never be read back).
            CacheEntryPathError: the entry path is a symlink.
        """
        for basis in tables.sky_bases:
            if basis.name not in _SKY_BASIS_REGISTRY:
                raise UnsupportedSkyBasisError(
                    f"sky basis {basis.name!r} is not registered in the cache; "
                    f"registered: {sorted(_SKY_BASIS_REGISTRY)}"
                )
        key = cache_key(
            tables.backend_name, tables.backend_version, tables.state, tables.geometry, tables.grid
        )
        path = self._path(key)
        if path.is_symlink():
            raise CacheEntryPathError(f"cache entry {str(path)!r} is a symlink; refusing to write")
        arrays = _entry_arrays(tables, key)
        fd, tmp_name = tempfile.mkstemp(dir=self._directory, prefix=".tmp-", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as handle:
                _write_npz(handle, arrays)
                handle.flush()
                os.fsync(handle.fileno())
            Path(tmp_name).replace(path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def get_or_compute(
        self,
        backend: Backend,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        grid: SpectralGrid,
    ) -> AtmosphereTables:
        """The cached tables, or ``backend.compute(...)`` stored and returned.

        Raises:
            BackendResultMismatchError: the computed tables' backend name, version, state,
                geometry or grid differ from the request; nothing is stored.
            UnsupportedSkyBasisError: the computed tables use an unregistered sky basis.
        """
        cached = self.get(backend, state, geometry, grid)
        if cached is not None:
            return cached
        computed = backend.compute(state, geometry, grid)
        mismatches = [
            name
            for name, ok in (
                ("backend_name", computed.backend_name == backend.name),
                ("backend_version", computed.backend_version == backend.version),
                ("state", computed.state == state),
                ("geometry", computed.geometry == geometry),
                ("grid", computed.grid == grid),
            )
            if not ok
        ]
        if mismatches:
            raise BackendResultMismatchError(
                f"backend {backend.name!r} returned tables whose {', '.join(mismatches)} "
                "differ from the request; not cached"
            )
        self.put(computed)
        return computed

    @staticmethod
    def _load(
        path: Path,
        key: str,
        backend_name: str,
        backend_version: str,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        grid: SpectralGrid,
    ) -> AtmosphereTables | None:
        # A damaged or hostile file can raise many exception types (BadZipFile, zlib.error,
        # ValueError, OSError, EOFError, ...); every one of them is by definition a miss.
        try:
            # Opened here (not by np.load, which can leak its handle on a malformed file),
            # and without following a symlink that appeared since the check in ``get``.
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with (
                os.fdopen(fd, "rb") as handle,
                np.load(handle, allow_pickle=False) as archive,
            ):
                if set(archive.files) != set(_MEMBERS):
                    return None
                members = {name: archive[name] for name in _MEMBERS}
            return _validate(members, key, backend_name, backend_version, state, geometry, grid)
        except Exception:
            return None


def _validate(
    members: dict[str, NDArray[Any]],
    key: str,
    backend_name: str,
    backend_version: str,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
) -> AtmosphereTables | None:
    for name in (*_ARRAY_FIELDS, _GRID_MEMBER):
        if members[name].dtype != _F8:
            return None
    meta_raw = members[_METADATA_MEMBER]
    if meta_raw.dtype != np.uint8 or meta_raw.ndim != 1:
        return None
    meta = json.loads(meta_raw.tobytes().decode("utf-8"))
    if not isinstance(meta, dict) or set(meta) != _METADATA_KEYS:
        return None
    if meta["format_version"] != CACHE_FORMAT_VERSION or meta["key"] != key:
        return None
    if meta["backend_name"] != backend_name or meta["backend_version"] != backend_version:
        return None
    if meta["state"] != _group_dict(state) or meta["geometry"] != _group_dict(geometry):
        return None
    if not np.array_equal(members[_GRID_MEMBER], grid.wavelength_nm):
        return None
    names = meta["sky_basis_names"]
    two_way_resolved = meta["two_way_resolved"]
    stored_hash = meta["content_hash"]
    if (
        not isinstance(names, list)
        or not all(isinstance(n, str) and n in _SKY_BASIS_REGISTRY for n in names)
        or not isinstance(two_way_resolved, bool)
        or not isinstance(stored_hash, str)
    ):
        return None
    bases = tuple(_SKY_BASIS_REGISTRY[n]() for n in names)
    if [b.name for b in bases] != names:
        return None
    tables = AtmosphereTables(
        grid=grid,
        sky_bases=bases,
        two_way_resolved=two_way_resolved,
        state=state,
        geometry=geometry,
        backend_name=backend_name,
        backend_version=backend_version,
        **{name: members[name] for name in _ARRAY_FIELDS},
    )
    if tables.content_hash() != stored_hash:
        return None
    return tables
