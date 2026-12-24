"""A disk cache for atmosphere tables.

Backends can be slow, so their :class:`~orss.atmosphere.model.AtmosphereTables` are stored on
disk and reused when the same ``(backend class, backend name, backend version, state,
geometry, grid)`` recurs. A wrong hit would silently corrupt every simulation that used it, so
two things are strict: the key (:func:`cache_key`) covers every input, and a stored entry is
trusted only after it has been validated against the request (see :meth:`TableCache.get`).

**Key encoding** (:func:`cache_key`): SHA-256 over, in this order,

1. text ``"orss.atmosphere.cache.v3"`` (the cache format version),
2. text backend name, text backend version, text backend class (``"<module>.<qualname>"`` of
   the backend's class, see :func:`backend_class_name`),
3. the :class:`AtmosphereState` numbers (``canonical_bytes``), each a little-endian
   float64,
4. the :class:`SunViewGeometry` (:meth:`SunViewGeometry.canonical_bytes`): five
   little-endian float64, then ``sensor_altitude_m`` as a presence byte and, if present, a
   float64,
5. the grid wavelengths as an array,
6. only for a node of the view lattice (:mod:`orss.atmosphere.views`), the text
   ``"view node <version> <zenith index> <azimuth index>"``: its tables agree with those of a
   single view of the same geometry only to rounding, so the two never share an entry.

The class is in the key so that a subclass never receives its parent's tables even when it
inherits ``name`` and ``version``. A change to a backend's *output* still needs a new
``version`` (see :class:`~orss.atmosphere.model.Backend` and
``docs/science/physics/atmosphere.md``);
the cache cannot detect it.

A *text* is its UTF-8 byte length (u64 big-endian) then the bytes. An *array* is its number
of axes (u64 big-endian), each extent (u64 big-endian), then the values as little-endian
float64 in C order. Every float is first normalised (``-0.0`` becomes ``0.0``).

**File layout**: ``<directory>/<key>.npz``, an *uncompressed* ``numpy.savez`` archive (the
tables are small, and uncompressed keeps writes fast and byte-deterministic) holding the
nine table arrays under their field names, ``grid_wavelength_nm``, and ``metadata_json``, a
1-D ``uint8`` array of the UTF-8 JSON metadata (``format_version``, ``key``, ``content_hash``
and :meth:`AtmosphereTables.to_metadata`; sky bases are rebuilt from the registry of
:func:`orss.atmosphere.register_sky_basis`). Loaded with ``allow_pickle=False`` only.

Entries are written with permissions ``0600`` (``mkstemp``); a cache is private to its user.

**Failures.** A cache never loses a computed result: if :meth:`TableCache.get_or_compute`
cannot store the tables (disk full, permission denied, ...) it returns them and emits a
:class:`~orss.errors.CacheStoreWarning`; :meth:`TableCache.put` called directly raises
:class:`~orss.errors.CacheStoreError`. An unreadable or invalid entry is a miss and is removed;
an unexpected error (``MemoryError``, ``KeyboardInterrupt``, a bug) propagates. The one
exception is an entry that uses a sky basis this process has not registered
(:class:`~orss.errors.UnsupportedSkyBasisError`): another process may have written it with a
basis registered, so it is a miss and the file is kept.

**Format versions.** :data:`CACHE_FORMAT_VERSION` is part of every key, so an entry of an
earlier format is never requested again. :meth:`TableCache.keys` and ``len()`` count only
entries of the current format (read from each file's metadata); :meth:`TableCache.prune`
removes the others and the unreadable files.

**Custom sky bases and worker processes.** An entry or a pickled table that uses a custom sky
basis can be read only in a process where that basis is registered
(:func:`orss.atmosphere.register_sky_basis`). Register it **when the module that defines the
basis is imported** (at module level), so that a worker process started with ``spawn`` (which
imports the module again) has it before it unpickles tables or reads entries.

**Processes and threads: what the cache does not protect against.**

* ``fork`` while another thread holds a key lock of a :class:`TableCache` copies the locked
  lock into the child, where no thread can release it: the child can deadlock in
  :meth:`TableCache.get_or_compute` for that key. Start worker processes with ``spawn`` (or
  ``forkserver``), or fork before any thread uses the cache.
* The key contains the backend's class as ``"<module>.<qualname>"``. Two classes with the same
  qualified name, for example two ``Backend`` classes in different scripts that both run as
  ``__main__``, or two classes defined inside functions with the same ``<locals>`` name, share
  cache entries. A backend defined in a script must therefore change its ``version`` whenever
  its output changes (the cache cannot see the code).
* A backend must not ask the cache for the key it is computing (it would wait on its own lock
  forever): the cache raises :class:`~orss.errors.CacheReentryError` instead. A backend may
  ask for a different key.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import struct
import tempfile
import threading
import warnings
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray

from orss import _os
from orss.atmosphere.model import (
    LINE_ARRAY_FIELDS,
    TABLE_ARRAY_FIELDS,
    AtmosphereState,
    AtmosphereTables,
    Backend,
    SunViewGeometry,
)
from orss.atmosphere.views import INTERPOLATED_NOTE, ViewNode
from orss.core import SpectralGrid
from orss.errors import (
    AtmosphereError,
    BackendResultMismatchError,
    CacheDirectoryError,
    CacheEntryPathError,
    CacheKeyError,
    CacheReentryError,
    CacheStoreError,
    CacheStoreWarning,
    UnsupportedSkyBasisError,
)

__all__ = ["CACHE_FORMAT_VERSION", "TableCache", "backend_class_name", "cache_key"]

CACHE_FORMAT_VERSION = "orss.atmosphere.cache.v3"

# The errors that mean "this entry is unreadable or invalid": the file cannot be opened or read
# (OSError), is not a zip or numpy archive or is truncated (BadZipFile, EOFError, zlib.error,
# ValueError, which also covers JSON and UTF-8 decoding and a refused pickle), lacks a member or
# metadata key (KeyError), uses an unsupported zip feature (NotImplementedError), or fails the
# tables' own validation (AtmosphereError). Anything else is a bug or an environment failure
# (MemoryError, KeyboardInterrupt, ...) and must propagate.
_UNREADABLE_ENTRY_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    EOFError,
    zipfile.BadZipFile,
    zlib.error,
    NotImplementedError,
    AtmosphereError,
)

_ARRAY_FIELDS = TABLE_ARRAY_FIELDS
_GRID_MEMBER = "grid_wavelength_nm"
_METADATA_MEMBER = "metadata_json"
_MEMBERS = (*_ARRAY_FIELDS, _GRID_MEMBER, _METADATA_MEMBER)
# The cache's own keys; the rest of the metadata is AtmosphereTables.to_metadata().
_CACHE_META_KEYS = frozenset({"format_version", "key", "content_hash", "backend_class"})
_ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.npz")
_F8 = np.dtype("<f8")


def backend_class_name(backend: object) -> str:
    """The fully qualified class name of ``backend``, ``"<module>.<qualname>"``: the part of
    the cache key that keeps a subclass from sharing entries with its parent."""
    cls = type(backend)
    return f"{cls.__module__}.{cls.__qualname__}"


def _update_text(digest: Any, value: str, field: str) -> None:
    try:
        raw = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CacheKeyError(
            f"{field} contains text that cannot be encoded as UTF-8 (position {exc.start}: "
            f"{value[exc.start : exc.end]!r}, a lone surrogate); use text that is valid Unicode"
        ) from exc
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
    backend_class: str,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
    view_node: tuple[int, int, int] | None = None,
) -> str:
    """SHA-256 hex digest identifying a table request; see the module docstring for the
    byte encoding. Identical across processes, platforms and ``PYTHONHASHSEED``.

    Args:
        backend_name: backend name.
        backend_version: backend version.
        backend_class: fully qualified class name of the backend
            (:func:`backend_class_name`).
        state: atmosphere state (fields in their units).
        geometry: sun-view geometry (angles in degrees, distance in AU).
        grid: wavelength grid, nm.
        view_node: ``(lattice version, zenith index, azimuth index)`` for the tables of a
            node of the view lattice (:mod:`orss.atmosphere.views`), else ``None``.

    Raises:
        CacheKeyError: ``backend_name``, ``backend_version`` or ``backend_class`` contains text
            that cannot be encoded as UTF-8 (a lone surrogate).
    """
    digest = hashlib.sha256()
    _update_text(digest, CACHE_FORMAT_VERSION, "format version")
    _update_text(digest, backend_name, "backend_name")
    _update_text(digest, backend_version, "backend_version")
    _update_text(digest, backend_class, "backend_class")
    digest.update(state.canonical_bytes())
    digest.update(geometry.canonical_bytes())
    _update_array(digest, grid.wavelength_nm)
    if view_node is not None:
        _update_text(digest, "view node {} {} {}".format(*view_node), "view_node")
    return digest.hexdigest()


def _group_dict(group: AtmosphereState | SunViewGeometry) -> dict[str, Any]:
    """The fields as JSON holds them; measurements that are not given are left out, so that
    entries written before there were any stay readable."""
    values = {f.name: getattr(group, f.name) for f in fields(group)}
    if values.get("aod_measured") is None:
        values.pop("aod_measured", None)
    else:
        values["aod_measured"] = [list(pair) for pair in values["aod_measured"]]
    return values


def _write_npz(file: IO[bytes], arrays: dict[str, NDArray[Any]]) -> None:
    """Write the archive members in the given (fixed) order. The zip entries carry the zip
    default timestamp (1980-01-01), so equal arrays give identical bytes."""
    np.savez(file, **arrays)  # type: ignore[arg-type]


def _entry_arrays(
    tables: AtmosphereTables, key: str, backend_class: str
) -> dict[str, NDArray[Any]]:
    metadata = {
        "format_version": CACHE_FORMAT_VERSION,
        "key": key,
        "backend_class": backend_class,
        "content_hash": tables.content_hash(),
        **tables.to_metadata(),
    }
    text = json.dumps(metadata, sort_keys=True, allow_nan=False, separators=(",", ":"))
    arrays: dict[str, NDArray[Any]] = {
        name: np.ascontiguousarray(array, dtype=_F8) for name, array in tables.to_arrays().items()
    }
    arrays[_GRID_MEMBER] = np.ascontiguousarray(tables.grid.wavelength_nm, dtype=_F8)
    arrays[_METADATA_MEMBER] = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    return arrays


def _check_storable(tables: AtmosphereTables, view_node: tuple[int, int, int] | None) -> None:
    """Only tables that are what their key says are stored."""
    if INTERPOLATED_NOTE in tables.approximation:
        raise CacheKeyError(
            "tables interpolated between views are not stored: under this key they would stand "
            "in for a solution"
        )
    if view_node is None:
        return
    _, zenith_index, azimuth_index = view_node
    node = ViewNode(zenith_index, azimuth_index)
    if node.geometry(tables.geometry) != tables.geometry:
        raise CacheKeyError(f"the tables' view is not that of {node}: {tables.geometry}")


class TableCache:
    """A directory of cached atmosphere tables, one ``<key>.npz`` file per entry.

    The directory is always given explicitly (no default location). It is made absolute at
    construction (a later change of working directory does not move the cache), and created,
    with parents, if it does not exist; a path that exists and is not a directory is refused.
    If the directory is deleted while the cache is in use, reads treat it as an empty cache and
    writes recreate it.

    Thread safety: one instance may be shared by threads; see :meth:`get_or_compute`.

    Args:
        directory: cache directory.

    Raises:
        CacheDirectoryError: ``directory`` is a file, or cannot be created.
    """

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        path = Path(directory).absolute()
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CacheDirectoryError(
                f"cache directory {_os.shown(path)} is not a directory and cannot be created: {exc}"
            ) from exc
        self._directory = path
        # Per-key locks for get_or_compute. ``_registry_lock`` guards only the dict and the
        # reference counts and is never held while computing.
        self._registry_lock = threading.Lock()
        self._key_locks: dict[str, list[Any]] = {}
        # Keys the current thread is computing, to refuse a re-entrant request for one.
        self._computing = threading.local()

    @property
    def directory(self) -> Path:
        """The cache directory (absolute)."""
        return self._directory

    def _path(self, key: str) -> Path:
        return self._directory / f"{key}.npz"

    def _entry_names(self) -> list[str]:
        """Keys of every ``<64 hex>.npz`` file in the directory, whatever its format."""
        try:
            return sorted(
                entry.name[: -len(".npz")]
                for entry in os.scandir(self._directory)
                if _ENTRY_NAME.fullmatch(entry.name)
            )
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise CacheDirectoryError(
                f"cache directory {_os.shown(self._directory)} cannot be listed: {exc}"
            ) from exc

    def _is_current(self, key: str) -> bool:
        """Whether the file is a readable regular file whose metadata says current format and
        this key (the rest is validated by :meth:`get`)."""
        path = self._path(key)
        if _os.is_link_path(path):
            return False
        try:
            fd = os.open(
                path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            )
            with (
                os.fdopen(fd, "rb") as handle,
                np.load(handle, allow_pickle=False) as archive,
            ):
                raw = archive[_METADATA_MEMBER]
                meta = json.loads(raw.tobytes().decode("utf-8"))
            return (
                isinstance(meta, dict)
                and meta.get("format_version") == CACHE_FORMAT_VERSION
                and meta.get("key") == key
            )
        except _UNREADABLE_ENTRY_ERRORS:
            return False

    def keys(self) -> tuple[str, ...]:
        """Keys of the entries of the current format version in the directory, sorted (their
        metadata is read, the arrays are not validated). Entries of earlier format versions,
        unreadable files and symbolic links are not listed (see :meth:`prune`). A missing
        directory is an empty cache.

        Raises:
            CacheDirectoryError: the directory exists but cannot be listed.
        """
        return tuple(key for key in self._entry_names() if self._is_current(key))

    def __len__(self) -> int:
        return len(self.keys())

    def clear(self) -> None:
        """Remove every entry of any format version (and only entries; a symlink entry is
        unlinked, never followed)."""
        for key in self._entry_names():
            self._path(key).unlink(missing_ok=True)

    def prune(self) -> tuple[str, ...]:
        """Remove the entries that can never be a hit: those of another format version and the
        unreadable files (not a numpy archive, truncated, no metadata). Returns the file names
        removed, sorted. Entries of the current format are kept even if their content would
        fail validation (:meth:`get` removes those when it meets them), and so are an entry
        that uses an unregistered sky basis (another process may need it) and symbolic links.

        Raises:
            CacheDirectoryError: the directory exists but cannot be listed.
        """
        removed: list[str] = []
        for key in self._entry_names():
            path = self._path(key)
            if _os.is_link_path(path) or self._is_current(key):
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                continue
            removed.append(path.name)
        return tuple(removed)

    def get(
        self,
        backend: Backend,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        grid: SpectralGrid,
        view_node: tuple[int, int, int] | None = None,
    ) -> AtmosphereTables | None:
        """The cached tables for the request, or ``None`` (``view_node`` as in
        :func:`cache_key`).

        An entry is trusted only if the file loads; the format version matches; the stored
        key equals the requested key; the stored backend class, name and version, state,
        geometry and grid equal the request exactly; every sky basis name is registered; the
        tables rebuild through the :class:`AtmosphereTables` constructor; and the rebuilt
        tables' ``content_hash()`` equals the stored one. Any such failure is a miss and the
        bad file is removed. An entry path that is a symlink is a miss and is left alone. A
        missing directory is a miss. Errors that do not mean "this entry is unreadable"
        (``MemoryError``, ``KeyboardInterrupt``, programming errors) propagate.

        Raises:
            CacheKeyError: the backend's name or version cannot be encoded as UTF-8.
        """
        key = cache_key(
            backend.name,
            backend.version,
            backend_class_name(backend),
            state,
            geometry,
            grid,
            view_node,
        )
        path = self._path(key)
        if _os.is_link_path(path) or not path.exists():
            return None
        tables, remove = self._load(
            path,
            key,
            backend.name,
            backend.version,
            backend_class_name(backend),
            state,
            geometry,
            grid,
        )
        if tables is None and remove:
            # An OSError (e.g. a directory in the entry's place) is still just a miss.
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        return tables

    def put(
        self,
        tables: AtmosphereTables,
        backend: Backend,
        view_node: tuple[int, int, int] | None = None,
    ) -> None:
        """Store ``tables``, which ``backend`` computed, under the key of the backend's class,
        the tables' backend name and version, state, geometry and grid.

        The write is atomic: the directory is (re)created if missing, a uniquely named
        temporary file in it is written, flushed and fsynced, then moved into place with
        :func:`os.replace`. On any failure (including ``KeyboardInterrupt``) the temporary
        file is removed. The tables are not modified.

        Every sky basis of the tables is reproducible from the registry of
        :func:`orss.atmosphere.register_sky_basis` (the tables' constructor guarantees it),
        so the entry can always be read back.

        Raises:
            CacheEntryPathError: the entry path is a symlink.
            CacheKeyError: the backend name or version cannot be encoded as UTF-8; the tables
                are interpolated between views; or ``view_node`` is not the node of the tables'
                view.
            CacheStoreError: the file system refused the write (disk full, permission
                denied, ...); the original ``OSError`` is ``__cause__``.
        """
        _check_storable(tables, view_node)
        backend_class = backend_class_name(backend)
        key = cache_key(
            tables.backend_name,
            tables.backend_version,
            backend_class,
            tables.state,
            tables.geometry,
            tables.grid,
            view_node,
        )
        path = self._path(key)
        if _os.is_link_path(path):
            raise CacheEntryPathError(
                f"cache entry {_os.shown(path)} is a symlink; refusing to write"
            )
        arrays = _entry_arrays(tables, key, backend_class)
        tmp_name: str | None = None
        try:
            self._directory.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=self._directory, prefix=".tmp-", suffix=".part")
            with os.fdopen(fd, "wb") as handle:
                _write_npz(handle, arrays)
                handle.flush()
                os.fsync(handle.fileno())
            _os.replace(tmp_name, path)
        except OSError as exc:
            self._discard(tmp_name)
            raise CacheStoreError(
                f"cannot store cache entry {_os.shown(path)}: {exc}; the tables themselves are "
                "unaffected"
            ) from exc
        except BaseException:
            self._discard(tmp_name)
            raise

    @staticmethod
    def _discard(tmp_name: str | None) -> None:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                Path(tmp_name).unlink(missing_ok=True)

    @contextlib.contextmanager
    def _key_lock(self, key: str) -> Iterator[None]:
        with self._registry_lock:
            entry = self._key_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._key_locks[key] = entry
            entry[1] += 1
        try:
            with entry[0]:
                yield
        finally:
            with self._registry_lock:
                entry[1] -= 1
                if entry[1] == 0:
                    del self._key_locks[key]

    def get_or_compute(
        self,
        backend: Backend,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        grid: SpectralGrid,
    ) -> AtmosphereTables:
        """The cached tables, or ``backend.compute(...)`` stored and returned.

        **Concurrency.** Within one process, threads asking for the same missing key compute
        it once: the first runs the backend, the others wait on a per-key lock (no lock is
        shared between different keys, and none is held while the registry is touched) and
        then read the stored entry. If the first computation raises, nothing is stored and
        every waiter in turn computes for itself, so each either succeeds or receives its own
        error; none waits forever. If the store failed (see below) a waiter also computes for
        itself. Across processes there is no locking: two processes that miss together both
        compute, and the last atomic rename wins with identical content.

        **Storage failures never lose the result.** If the tables cannot be stored (disk full,
        permission denied, entry path a symlink) they are returned anyway and a
        :class:`~orss.errors.CacheStoreWarning` is emitted (``warnings.warn``) naming the
        entry and the cause. Callers who want to treat it as an error can use
        ``warnings.simplefilter("error", CacheStoreWarning)``.

        Raises:
            BackendResultMismatchError: the computed tables' backend name, version, state,
                geometry or grid differ from the request; nothing is stored.
            CacheKeyError: the backend's name or version cannot be encoded as UTF-8.
            CacheReentryError: the backend, while computing this key, asked this thread's
                cache for the same key. (Another key works.)

        Any other exception from the backend or from :meth:`put` (for example a
        ``ValueError`` that is not a storage failure) propagates unchanged.
        """
        cached = self.get(backend, state, geometry, grid)
        if cached is not None:
            return cached
        key = cache_key(
            backend.name, backend.version, backend_class_name(backend), state, geometry, grid
        )
        active: set[str] | None = getattr(self._computing, "keys", None)
        if active is None:
            active = set()
            self._computing.keys = active
        if key in active:
            raise CacheReentryError(
                f"backend {backend.name!r} asked the cache for the entry it is computing "
                f"(key {key[:12]}...): waiting for itself would never end. A backend must not "
                "call get_or_compute for its own request; ask for a different key or compute "
                "directly"
            )
        with self._key_lock(key):
            cached = self.get(backend, state, geometry, grid)
            if cached is not None:
                return cached
            active.add(key)
            try:
                computed = backend.compute(state, geometry, grid)
            finally:
                active.discard(key)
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
            try:
                self.put(computed, backend)
            except (CacheStoreError, CacheEntryPathError) as exc:
                warnings.warn(
                    CacheStoreWarning(f"computed tables returned but not cached: {exc}"),
                    stacklevel=2,
                )
            return computed

    @staticmethod
    def _load(
        path: Path,
        key: str,
        backend_name: str,
        backend_version: str,
        backend_class: str,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        grid: SpectralGrid,
    ) -> tuple[AtmosphereTables | None, bool]:
        """``(tables, remove)``: the tables or ``None`` for a miss, and whether a missed file
        is to be removed (not when it needs a sky basis this process has not registered)."""
        # A damaged or hostile file can raise several exception types; exactly those listed in
        # _UNREADABLE_ENTRY_ERRORS mean "this entry is unusable" and are a miss. Anything else
        # propagates.
        try:
            # Opened here (not by np.load, which can leak its handle on a malformed file),
            # and without following a symlink that appeared since the check in ``get``.
            fd = os.open(
                path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            )
            with (
                os.fdopen(fd, "rb") as handle,
                np.load(handle, allow_pickle=False) as archive,
            ):
                found = set(archive.files)
                if found not in (set(_MEMBERS), set(_MEMBERS) | set(LINE_ARRAY_FIELDS)):
                    return None, True
                members = {name: archive[name] for name in found}
            tables = _validate(
                members, key, backend_name, backend_version, backend_class, state, geometry, grid
            )
            return tables, True
        except UnsupportedSkyBasisError:
            return None, False
        except _UNREADABLE_ENTRY_ERRORS:
            return None, True


def _validate(
    members: dict[str, NDArray[Any]],
    key: str,
    backend_name: str,
    backend_version: str,
    backend_class: str,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
) -> AtmosphereTables | None:
    names = [name for name in members if name != _METADATA_MEMBER]
    for name in names:
        if members[name].dtype != _F8:
            return None
    meta_raw = members[_METADATA_MEMBER]
    if meta_raw.dtype != np.uint8 or meta_raw.ndim != 1:
        return None
    meta = json.loads(meta_raw.tobytes().decode("utf-8"))
    if not isinstance(meta, dict) or not set(meta) >= _CACHE_META_KEYS:
        return None
    if meta["format_version"] != CACHE_FORMAT_VERSION or meta["key"] != key:
        return None
    if meta["backend_name"] != backend_name or meta["backend_version"] != backend_version:
        return None
    if meta["backend_class"] != backend_class:
        return None
    if meta.get("state") != _group_dict(state) or meta.get("geometry") != _group_dict(geometry):
        return None
    if not np.array_equal(members[_GRID_MEMBER], grid.wavelength_nm):
        return None
    stored_hash = meta["content_hash"]
    if not isinstance(stored_hash, str):
        return None
    tables_meta = {k: v for k, v in meta.items() if k not in _CACHE_META_KEYS}
    entries = tables_meta.get("sky_bases")
    if isinstance(entries, list) and any(
        not isinstance(e, dict) or not isinstance(e.get("name"), str) for e in entries
    ):
        # A damaged entry (not an entry whose basis is merely unregistered here).
        return None
    tables = AtmosphereTables.from_arrays_and_metadata(
        {name: members[name] for name in names if name != _GRID_MEMBER}, tables_meta, grid
    )
    if tables.content_hash() != stored_hash:
        return None
    return tables
