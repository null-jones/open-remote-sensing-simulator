"""Zarr v3 product store: one group per product, one array per layer.

Layout (``<name>`` is the store directory given to :func:`write_zarr`)::

    <name>/zarr.json            group: attributes orss_product, provenance, georeference
    <name>/<layer>/zarr.json    array: attributes orss_layer (kind, unit, bands, nodata, ...)
    <name>/<layer>/c/<i>/<j>[/0] chunks

Arrays are chunked along rows and columns with all bands in each chunk
(:func:`default_chunk_shape`), every chunk is written (``write_empty_chunks``), and the codec
chain is ``bytes`` (little-endian) -> ``zstd`` (level :data:`ZSTD_LEVEL`) -> ``crc32c``, all
core Zarr v3 codecs that need no extra dependency. Float layers are stored as float32 unless
``keep_dtype=True``; integer and bool layers always keep their dtype.

:func:`read_zarr` treats the store as untrusted: it walks the directory (no symlinks, no
special files, bounded counts and sizes), parses every ``zarr.json`` itself against an
allow-list of keys and values (so ``consolidated_metadata``, sharding and every other codec
chain are refused), and hands Zarr only those validated bytes through a guarded store. The
guarded store opens every chunk without following symlinks relative to a directory handle
pinned at open time, and refuses any zstd frame that is not exactly one frame declaring the
chunk's decoded size (so decoding is bounded by the declared chunk size). Every lazy read
re-checks that the store is the one that was opened. Layers are returned lazily
(:class:`ZarrLayer`); call :meth:`ZarrLayer.load` or :meth:`ZarrProduct.load` to read them
into memory.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import math
import os
import re
import stat
import threading
import weakref
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from numpy.typing import NDArray
from zarr.abc.store import Store
from zarr.codecs import BytesCodec, Crc32cCodec, ZstdCodec
from zarr.core.buffer import Buffer, BufferPrototype
from zarr.core.buffer.core import default_buffer_prototype
from zarr.storage import LocalStore, MemoryStore

from orss import _os
from orss.errors import (
    CompressedChunkError,
    CorruptProductError,
    InvalidProductError,
    LimitExceededError,
    MissingChunkError,
    OrssError,
    ProductAccessError,
    ProductClosedError,
    ProductNotFoundError,
    SourceOverwriteError,
    StoreChangedError,
    TruncatedDataError,
    UnknownMetadataKeyError,
    UnsafePathError,
    UnsupportedCodecError,
    UnsupportedProductError,
)
from orss.io._fs import (
    _os_errors,
    atomic_directory,
    check_path_arg,
    read_untrusted,
    resolve_target,
    untrusted_directory,
)
from orss.io._json import JSONValue, freeze_json, strict_loads, thaw_json
from orss.io.limits import (
    DEFAULT_READ_LIMITS,
    LimitProblem,
    ReadLimits,
    check_layer_size,
    layer_problems,
    metadata_problems,
    stored_chunk_limit,
)
from orss.io.product import (
    ALLOWED_DTYPES,
    BandTable,
    Layer,
    LayerKind,
    LayerSource,
    Product,
    ProductSource,
    check_layer_metadata,
    check_layer_name,
    check_layer_source,
    read_block_checked,
    require_provenance,
)
from orss.io.provenance import Provenance

__all__ = [
    "DEFAULT_CHUNK_SIDE",
    "MAX_DEFAULT_CHUNK_BYTES",
    "ZARR_FORMAT_NAME",
    "ZARR_FORMAT_VERSION",
    "ZARR_WRITE_BLOCK_BYTES",
    "ZSTD_LEVEL",
    "ZarrLayer",
    "ZarrProduct",
    "ZarrWriter",
    "default_chunk_shape",
    "open_zarr_writer",
    "read_zarr",
    "store_problems",
    "write_zarr",
]

ZARR_FORMAT_NAME = "orss.product"
ZARR_FORMAT_VERSION = 1
DEFAULT_CHUNK_SIDE = 256
"""Starting rows and columns per chunk; halved (down to :data:`MIN_CHUNK_SIDE`) until a
chunk holds at most :data:`MAX_DEFAULT_CHUNK_BYTES`."""
MIN_CHUNK_SIDE = 16
MAX_DEFAULT_CHUNK_BYTES = 16 * 2**20
ZSTD_LEVEL = 3
ZARR_WRITE_BLOCK_BYTES = 16 * 2**20
"""Most bytes (in the source dtype) that :func:`write_zarr` reads in one block; a block is never
smaller than one chunk, so a chunk larger than this is read whole."""

_PRODUCT_KEYS = frozenset({"format", "format_version", "layers"})
_LAYER_KEYS = frozenset({"bands", "description", "kind", "nodata", "source_dtype", "unit"})
_GROUP_ATTR_KEYS = frozenset({"orss_product", "provenance", "georeference"})


def default_chunk_shape(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """Default chunks: ``side x side`` pixels with all bands, ``side`` starting at 256 and
    halved while a chunk exceeds 16 MiB (not below 16); never larger than the array.

    For a 1024 x 1024 x 200 float32 cube: 128 x 128 x 200 (12.5 MiB per chunk)."""
    bands = shape[2] if len(shape) == 3 else 1
    side = DEFAULT_CHUNK_SIDE
    while side > MIN_CHUNK_SIDE and side * side * bands * itemsize > MAX_DEFAULT_CHUNK_BYTES:
        side //= 2
    return (min(side, shape[0]), min(side, shape[1]), *shape[2:])


def _stored_dtype(layer: LayerSource, keep_dtype: bool) -> np.dtype[Any]:
    native = layer.dtype.newbyteorder("=")
    if native.kind == "f" and not keep_dtype:
        return np.dtype(np.float32)
    return native


def _convert_block(block: NDArray[Any], dtype: np.dtype[Any], layer: str) -> NDArray[Any]:
    if block.dtype == dtype:
        return block
    with np.errstate(over="ignore", invalid="ignore"):
        converted = block.astype(dtype)
    if dtype.kind == "f" and block.dtype.itemsize > dtype.itemsize:
        overflow = np.isinf(converted) & np.isfinite(block)
        if overflow.any():
            raise InvalidProductError(
                f"layer {layer!r} has finite values outside the float32 range; "
                "write it with keep_dtype=True"
            )
    return converted


def _nodata_json(nodata: int | float | None) -> JSONValue:
    if nodata is None:
        return None
    if isinstance(nodata, float):
        return "NaN"
    return nodata


def _layer_attrs(layer: LayerSource) -> dict[str, Any]:
    return {
        "orss_layer": {
            "bands": None if layer.bands is None else layer.bands.to_dict(),
            "description": layer.description,
            "kind": layer.kind.value,
            "nodata": _nodata_json(layer.nodata),
            "source_dtype": layer.dtype.name,
            "unit": layer.unit,
        }
    }


def _fill_value(layer: LayerSource, dtype: np.dtype[Any]) -> Any:
    if dtype.kind == "f":
        return float("nan")
    if dtype.kind == "b":
        return False
    return 0 if layer.nodata is None else int(layer.nodata)


_CHUNK_NAME = re.compile(r"0|[1-9][0-9]*")
"""A chunk key component: a canonical non-negative integer (the only names under ``c/``)."""


def _strict_store_listing(path: Path, limits: ReadLimits) -> str | None:
    """Why the tree under ``path`` is not exactly what :func:`write_zarr` writes, or ``None``.

    The whole tree is inspected (bounded by ``limits.max_files`` entries): the root holds
    ``zarr.json`` and the layer directories the group lists, nothing else (not even hidden
    files); each layer directory holds ``zarr.json`` and ``c``; everything under ``c`` is a
    regular file or directory named as a canonical integer; no symlinks, no special files.
    """
    meta = strict_loads(read_untrusted(path / "zarr.json", "Zarr metadata", 1 << 24), "zarr.json")
    layers = meta["attributes"]["orss_product"]["layers"]
    if not isinstance(layers, list) or not layers or not all(isinstance(n, str) for n in layers):
        return "its zarr.json lists no ORSS layers"
    count = 0
    seen_layers: set[str] = set()
    stack: list[tuple[Path, tuple[str, ...]]] = [(path, ())]
    while stack:
        current, rel = stack.pop()
        names: set[str] = set()
        with os.scandir(current) as scan:
            for entry in scan:
                count += 1
                if count > limits.max_files:
                    return f"it holds more than {limits.max_files} entries"
                names.add(entry.name)
                info = entry.stat(follow_symlinks=False)
                kind = stat.S_IFMT(info.st_mode)
                where = (*rel, entry.name)
                if kind not in (stat.S_IFDIR, stat.S_IFREG):
                    return f"{'/'.join(where)!r} is a symlink or special file"
                if len(rel) == 0:
                    if entry.name == "zarr.json" and kind == stat.S_IFREG:
                        continue
                    if entry.name not in layers or kind != stat.S_IFDIR:
                        return (
                            f"it holds {entry.name!r}, which a Zarr product written by ORSS "
                            "does not"
                        )
                    seen_layers.add(entry.name)
                    stack.append((Path(entry.path), where))
                elif len(rel) == 1:
                    if not (
                        (entry.name == "zarr.json" and kind == stat.S_IFREG)
                        or (entry.name == "c" and kind == stat.S_IFDIR)
                    ):
                        return f"layer {rel[0]!r} holds {entry.name!r}, not written by ORSS"
                    if kind == stat.S_IFDIR:
                        stack.append((Path(entry.path), where))
                else:  # below <layer>/c
                    if not _CHUNK_NAME.fullmatch(entry.name):
                        return f"{'/'.join(where)!r} is not a chunk name"
                    if kind == stat.S_IFDIR:
                        stack.append((Path(entry.path), where))
        if len(rel) == 1 and names != {"zarr.json", "c"}:
            return f"layer {rel[0]!r} must hold exactly 'zarr.json' and 'c'"
    if seen_layers != set(layers):
        return "a layer the product lists has no directory"
    return None


def _replaceable_store(path: Path) -> str | None:
    """Why ``path`` is not a store :func:`write_zarr` produced, or ``None`` if it is one.

    The rule is the reader's, plus strictness about what a deletion may take: the tree is
    exactly what the writer writes (:func:`_strict_store_listing`: nothing hidden, nothing
    foreign, every name under ``c/`` a chunk name, no symlinks or special files, bounded by the
    default read limits), and :func:`read_zarr` opens it with the default limits (a group with
    the ORSS marker and at least one layer, each layer with valid metadata and all its chunks).
    A store the reader refuses is never replaced, and neither is one that merely has an ORSS
    marker.
    """
    try:
        reason = _strict_store_listing(path, DEFAULT_READ_LIMITS)
        if reason is not None:
            return reason
        read_zarr(path).close()
    except OrssError as exc:
        return f"it does not open as an ORSS Zarr product ({type(exc).__name__}: {exc})"
    except (OSError, LookupError, TypeError):
        return "it is not a Zarr product written by ORSS (no readable ORSS marker in zarr.json)"
    return None


def _read_steps(
    shape: tuple[int, ...], chunks: tuple[int, ...], itemsize: int, budget: int
) -> tuple[int, int]:
    """Rows and columns per source read: one row of chunks, and as many whole chunk columns as
    fit in ``budget`` bytes (all columns when the full width fits; never fewer than one chunk).
    """
    bands = math.prod(shape[2:])
    one_chunk = chunks[0] * chunks[1] * bands * itemsize
    full_width = chunks[0] * shape[1] * bands * itemsize
    if full_width <= budget:
        return chunks[0], shape[1]
    return chunks[0], min(shape[1], max(1, budget // one_chunk) * chunks[1])


def _copy_layer(
    layer: LayerSource, array: Any, chunks: tuple[int, ...], dtype: np.dtype[Any]
) -> None:
    """Write ``layer`` into ``array`` block by block: each block is the rows of one chunk row
    and a whole number of chunk columns, read once, converted and written chunk by chunk.

    Every block is checked (:func:`~orss.io.product.read_block_checked`: the requested shape
    and the layer's declared dtype, never converted), and the number of samples written is
    checked against the layer's shape before the caller commits.
    """
    rows_total, cols_total = layer.shape[0], layer.shape[1]
    row_step, col_step = _read_steps(
        layer.shape, chunks, layer.dtype.itemsize, ZARR_WRITE_BLOCK_BYTES
    )
    bands = slice(0, layer.shape[2]) if len(layer.shape) == 3 else None
    written = 0
    for r0 in range(0, rows_total, row_step):
        rows = slice(r0, min(r0 + row_step, rows_total))
        for g0 in range(0, cols_total, col_step):
            group = slice(g0, min(g0 + col_step, cols_total))
            block = read_block_checked(layer, rows, group, bands)
            for c0 in range(g0, group.stop, chunks[1]):
                cols = slice(c0, min(c0 + chunks[1], group.stop))
                piece = block[:, c0 - g0 : cols.stop - g0]
                array[rows, cols] = _convert_block(piece, dtype, layer.name)
                written += piece.size
            del block
    if written != math.prod(layer.shape):
        raise InvalidProductError(
            f"layer {layer.name!r}: {written} samples were written but its shape "
            f"{tuple(layer.shape)} holds {math.prod(layer.shape)}; the source did not deliver "
            "the layer it declares"
        )


def _chunks_for(shape: tuple[int, ...], itemsize: int, chunk_side: int | None) -> tuple[int, ...]:
    if chunk_side is None:
        return default_chunk_shape(shape, itemsize)
    side = (min(chunk_side, shape[0]), min(chunk_side, shape[1]))
    return (*side, *shape[2:])


def _store_entries(shape: tuple[int, ...], chunks: tuple[int, ...]) -> int:
    """Files and directories one layer adds to a store: the layer directory, its ``zarr.json``,
    ``c``, the directories of the chunk key tree and the chunk files."""
    grid = [-(-n // c) for n, c in zip(shape, chunks, strict=True)]
    dirs = grid[0] + (grid[0] * grid[1] if len(grid) == 3 else 0)
    return 3 + dirs + math.prod(grid)


def store_problems(
    layers: Sequence[tuple[str, tuple[int, ...], int]],
    *,
    limits: ReadLimits | None = None,
    chunk_side: int | None = None,
) -> list[LimitProblem]:
    """Everything a reader with ``limits`` (default :data:`~orss.io.limits.DEFAULT_READ_LIMITS`)
    would refuse in the sizes of a store, from ``(name, shape, stored item size)`` per layer
    alone: number of layers, dimensions, layer bytes, chunk bytes and files.

    :func:`write_zarr` refuses with the first of these, and a run is refused with them when it
    is planned, so the two cannot disagree.
    """
    limits = DEFAULT_READ_LIMITS if limits is None else limits
    found: list[LimitProblem] = []
    if len(layers) > limits.max_layers:
        message = (
            f"{len(layers)} layers exceed ReadLimits.max_layers = {limits.max_layers}, "
            "which readers apply by default; this product could not be read back"
        )
        found.append(LimitProblem("max_layers", None, len(layers), limits.max_layers, message))
    entries = 1  # the group's zarr.json
    for name, shape, itemsize in layers:
        found += layer_problems(name, shape, itemsize, limits)
        chunks = _chunks_for(shape, itemsize, chunk_side)
        chunk_bytes = math.prod(chunks) * itemsize
        if chunk_bytes > limits.max_chunk_bytes:
            message = (
                f"layer {name!r}: chunks of {chunks} are {chunk_bytes} bytes, above "
                f"ReadLimits.max_chunk_bytes = {limits.max_chunk_bytes}, which readers apply by "
                "default; use a smaller chunk_side"
            )
            found.append(
                LimitProblem("max_chunk_bytes", name, chunk_bytes, limits.max_chunk_bytes, message)
            )
        before = entries
        entries += _store_entries(shape, chunks)
        if before <= limits.max_files < entries:
            message = (
                f"layer {name!r}: the store would hold more than ReadLimits.max_files = "
                f"{limits.max_files} files and directories (chunks of {chunks}), which readers "
                "apply by default; use a larger chunk_side"
            )
            found.append(LimitProblem("max_files", name, entries, limits.max_files, message))
    return found


def _check_writable(
    layers: Sequence[LayerSource], keep_dtype: bool, chunk_side: int | None
) -> dict[str, tuple[np.dtype[Any], tuple[int, ...]]]:
    """Everything a reader would refuse, found before anything is written: layer metadata (the
    same function the reader uses) and sizes (:func:`store_problems`). Returns each layer's
    stored dtype and chunk shape."""
    dtypes: dict[str, np.dtype[Any]] = {}
    for layer in layers:
        check_layer_source(layer)
        dtypes[layer.name] = _stored_dtype(layer, keep_dtype)
    declared = [(layer.name, tuple(layer.shape), dtypes[layer.name].itemsize) for layer in layers]
    for problem in store_problems(declared, chunk_side=chunk_side):
        raise InvalidProductError(problem.message)
    return {
        name: (dtypes[name], _chunks_for(shape, size, chunk_side)) for name, shape, size in declared
    }


def _refuse_source_overwrite(product: ProductSource, target: Path) -> None:
    """Raise :class:`SourceOverwriteError` if ``target`` is the store ``product`` is read from
    (compared by device and inode, so another path to the same directory is caught too)."""
    identities = {
        guard.identity
        for guard in (getattr(layer, "_guard", None) for layer in product.layers)
        if isinstance(guard, _StoreGuard)
    }
    if isinstance(product, ZarrProduct):
        identities.add(product.store_identity)
    if not identities:
        return
    try:
        info = os.lstat(target)
    except OSError:
        return  # no such target: it cannot be the source
    if (info.st_dev, info.st_ino) in identities:
        raise SourceOverwriteError(
            f"refusing to write the product over {_os.shown(target)}, the store it is being read "
            "from: the source would be replaced while it is read. Nothing was written. Write "
            "to another name and rename it afterwards"
        )


def write_zarr(
    product: ProductSource,
    directory: str | os.PathLike[str],
    name: str,
    *,
    overwrite: bool = False,
    keep_dtype: bool = False,
    chunk_side: int | None = None,
) -> Path:
    """Write ``product`` as a Zarr v3 store at ``directory / name``, atomically.

    Args:
        product: a :class:`~orss.io.Product` or a lazy :class:`ZarrProduct` (copy, re-chunk);
            must have provenance. Its layers are read through
            :meth:`~orss.io.product.LayerSource.read_block`.
        directory: an existing directory; resolved once.
        name: the store's directory name (a single plain name, recommended ``*.zarr``).
        overwrite: replace an existing store (never a file or a symlink).
        keep_dtype: store float64 layers as float64; by default floats are stored as
            float32 (a finite value beyond the float32 range is an error, never ``inf``).
            A lazy layer is written in the dtype it reports (a layer stored as float32 stays
            float32 whatever this says).
        chunk_side: rows and columns per chunk instead of :func:`default_chunk_shape`.

    Memory: each layer is read in blocks of one chunk row (``chunks[0]`` rows) by as many whole
    chunk columns as fit in :data:`ZARR_WRITE_BLOCK_BYTES` of source data, at least one chunk.
    Peak extra memory is about ``max(ZARR_WRITE_BLOCK_BYTES, one chunk)`` for the block, plus a
    converted copy of one chunk and Zarr's encoder buffers (a few chunks), whatever the size of
    the layer. Each source row is read once when a chunk row spans the layer's full width
    within the budget (``chunks[0] x cols x bands x itemsize <= ZARR_WRITE_BLOCK_BYTES``), and
    otherwise once per group of chunk columns.

    Returns:
        The store's absolute path.

    Everything a reader would refuse is refused first, before anything is read or written
    (:class:`~orss.errors.InvalidProductError`): layer metadata (the function the reader uses),
    and sizes beyond the default :class:`~orss.io.ReadLimits` (dimensions, layer bytes, chunk
    bytes, entries in the store, number of layers), naming the limit. Every block a source
    returns is checked against the requested shape and the layer's declared dtype (never
    converted), and the number of samples written against the layer's shape.
    ``overwrite=True`` replaces only a store the reader would read (see
    ``docs/guides/products.md``).

    Raises:
        MissingProvenanceError, InvalidProductError (including a source that lies about its
        shape or dtype and a bad ``directory``), UnsafePathError, TargetExistsError,
        SourceOverwriteError (``product`` is lazy and ``directory / name`` is its own store),
        UnreplaceableTargetError, ProductWriteError (also: the new store is in place but the
        old one could not be removed completely). Any :class:`~orss.errors.ProductReadError`
        that reading a lazy layer raises (a closed product, a store changed while it is copied)
        is passed on. On any failure nothing partial remains and an existing store is
        unchanged.
    """
    directory = check_path_arg(directory, "directory")
    provenance = require_provenance(product)
    if chunk_side is not None and (type(chunk_side) is not int or chunk_side < 1):
        raise InvalidProductError(f"chunk_side must be a positive int, got {chunk_side!r}")
    plan = _check_writable(product.layers, keep_dtype, chunk_side)
    group_attrs = _group_attributes(product, provenance)
    target = resolve_target(directory, name)  # before the commit: nothing can fail after it
    _refuse_source_overwrite(product, target)
    declare = partial(_declare_store, attributes=group_attrs, layers=product.layers, plan=plan)
    _check_metadata_sizes(declare(MemoryStore()))
    with atomic_directory(
        target.parent, name, overwrite=overwrite, replaceable=_replaceable_store
    ) as tmp:
        _, arrays = declare(LocalStore(tmp))
        for layer, array in zip(product.layers, arrays, strict=True):
            dtype, chunks = plan[layer.name]
            _copy_layer(layer, array, chunks, dtype)
    return target


@dataclass
class _OpenChunk:
    values: NDArray[Any]
    covered: NDArray[np.bool_]
    missing: int


class ZarrWriter:
    """A store being written a block at a time, from :func:`open_zarr_writer`.

    Blocks may come in any order and need not follow the chunks. A chunk is held until every
    pixel of it has arrived and is then written once, so the files are the ones
    :func:`write_zarr` writes and the memory held is that of the chunks not yet complete.
    Not safe to use from more than one thread.
    """

    def __init__(
        self,
        tmp: Path,
        layers: Sequence[Layer],
        plan: Mapping[str, tuple[np.dtype[Any], tuple[int, ...]]],
    ) -> None:
        self._tmp = tmp
        self._layers = {layer.name: layer for layer in layers}
        self._plan = plan
        _, arrays = _declare_store(LocalStore(tmp), attributes={}, layers=layers, plan=plan)
        self._arrays = dict(zip(self._layers, arrays, strict=True))
        self._open: dict[str, dict[tuple[int, int], _OpenChunk]] = {n: {} for n in self._layers}
        self._done: dict[str, set[tuple[int, int]]] = {n: set() for n in self._layers}
        self.finished = False

    def chunks(self, name: str) -> tuple[int, ...]:
        """The chunk shape of layer ``name``. Reads that follow it decode each chunk once."""
        return self._plan[name][1]

    def write(self, name: str, rows: slice, cols: slice, block: NDArray[Any]) -> None:
        """Give the pixels ``rows`` x ``cols`` (with every band) of layer ``name``.

        Raises:
            InvalidProductError: an unknown layer, a block of another shape or dtype than the
                layer declares, outside the image or over pixels already given.
            ProductWriteError: the operating system refused the write (a full disk, say).
        """
        if name not in self._layers or self.finished:
            raise InvalidProductError(f"layer {name!r} is not one this writer is writing")
        layer = self._layers[name]
        dtype, chunks = self._plan[name]
        shape = tuple(layer.shape)
        r0, r1 = rows.start, rows.stop
        c0, c1 = cols.start, cols.stop
        if not (0 <= r0 < r1 <= shape[0] and 0 <= c0 < c1 <= shape[1]):
            raise InvalidProductError(
                f"layer {name!r}: rows {r0}:{r1}, columns {c0}:{c1} are not inside {shape[:2]}"
            )
        expected = (r1 - r0, c1 - c0, *shape[2:])
        same_type = block.dtype.newbyteorder("=") == layer.dtype.newbyteorder("=")
        if block.shape != expected or not same_type:
            raise InvalidProductError(
                f"layer {name!r}: a block of shape {block.shape} and dtype {block.dtype} was "
                f"given where {expected} of {layer.dtype} belongs"
            )
        values = _convert_block(block, dtype, name)
        side_r, side_c = chunks[0], chunks[1]
        for i in range(r0 // side_r, -(-r1 // side_r)):
            for j in range(c0 // side_c, -(-c1 // side_c)):
                top, left = i * side_r, j * side_c
                bottom, right = min(top + side_r, shape[0]), min(left + side_c, shape[1])
                part_r = slice(max(r0, top), min(r1, bottom))
                part_c = slice(max(c0, left), min(c1, right))
                piece = values[
                    part_r.start - r0 : part_r.stop - r0, part_c.start - c0 : part_c.stop - c0
                ]
                if (i, j) in self._done[name]:
                    raise InvalidProductError(f"layer {name!r}: pixels given twice")
                chunk = self._open[name].get((i, j))
                whole = piece.shape[:2] == (bottom - top, right - left)
                if chunk is None and whole:
                    self._store(name, part_r, part_c, piece)
                    self._done[name].add((i, j))
                    continue
                if chunk is None:
                    chunk = _OpenChunk(
                        np.empty((bottom - top, right - left, *shape[2:]), dtype),
                        np.zeros((bottom - top, right - left), np.bool_),
                        (bottom - top) * (right - left),
                    )
                    self._open[name][(i, j)] = chunk
                inside = (
                    slice(part_r.start - top, part_r.stop - top),
                    slice(part_c.start - left, part_c.stop - left),
                )
                if chunk.covered[inside].any():
                    raise InvalidProductError(f"layer {name!r}: pixels given twice")
                chunk.covered[inside] = True
                chunk.values[inside] = piece
                chunk.missing -= piece.shape[0] * piece.shape[1]
                if chunk.missing == 0:
                    self._store(name, slice(top, bottom), slice(left, right), chunk.values)
                    del self._open[name][(i, j)]
                    self._done[name].add((i, j))

    def _store(self, name: str, rows: slice, cols: slice, values: NDArray[Any]) -> None:
        with _os_errors(f"writing layer {name!r} of the product failed"):
            self._arrays[name][rows, cols] = values

    def _incomplete(self, name: str) -> bool:
        shape = tuple(self._layers[name].shape)
        chunks = self._plan[name][1]
        grid = -(-shape[0] // chunks[0]) * -(-shape[1] // chunks[1])
        return len(self._done[name]) != grid

    def read_block(
        self,
        name: str,
        rows: slice,
        cols: slice = slice(None),
        bands: slice | list[int] = slice(None),
    ) -> NDArray[Any]:
        """Read back a layer that is complete, in its stored dtype.

        Raises:
            InvalidProductError: pixels of the layer are still missing.
        """
        if self._incomplete(name):
            raise InvalidProductError(f"layer {name!r} is not complete yet")
        array = self._arrays[name]
        if len(array.shape) == 2:
            return np.asarray(array[rows, cols])
        if isinstance(bands, list):
            return np.asarray(array.oindex[rows, cols, np.asarray(bands)])
        return np.asarray(array[rows, cols, bands])

    def finish(self, provenance: Provenance, georeference: Mapping[str, Any] | None = None) -> None:
        """Write the product's provenance, which may depend on what was computed, and mark it
        complete. The store appears at its target when :func:`open_zarr_writer` closes.

        Raises:
            InvalidProductError: pixels are missing, or metadata a reader would refuse.
        """
        for name in self._layers:
            if self._incomplete(name):
                raise InvalidProductError(f"layer {name!r}: not every pixel was given")
        layers = tuple(self._layers.values())
        product = Product(layers, provenance, georeference)
        attributes = _group_attributes(product, provenance)
        declare = partial(_declare_store, attributes=attributes, layers=layers, plan=self._plan)
        _check_metadata_sizes(declare(MemoryStore()))
        group = zarr.open_group(
            store=MemoryStore(), mode="w-", zarr_format=3, attributes=attributes
        )
        document = group.metadata.to_buffer_dict(default_buffer_prototype())["zarr.json"]
        with _os_errors("writing the product's metadata failed"):
            (self._tmp / "zarr.json").write_bytes(document.to_bytes())
        self.finished = True


@contextmanager
def open_zarr_writer(
    directory: str | os.PathLike[str],
    name: str,
    layers: Sequence[Layer],
    *,
    overwrite: bool = False,
    chunk_side: int | None = None,
) -> Iterator[ZarrWriter]:
    """Write a product at ``directory / name`` as its blocks are made, atomically.

    Args:
        layers: the layers to come: names, shapes, dtypes and metadata. Their data is never
            read, so a zero-stride array serves. Floats are stored as float32, as by
            :func:`write_zarr`.
        directory, name, overwrite, chunk_side: as for :func:`write_zarr`.

    Call :meth:`ZarrWriter.finish` before the block ends; if it is not called, or an exception
    leaves the block, nothing is left at the target.

    Raises:
        The errors of :func:`write_zarr`, at the start for what a reader would refuse.
    """
    directory = check_path_arg(directory, "directory")
    if chunk_side is not None and (type(chunk_side) is not int or chunk_side < 1):
        raise InvalidProductError(f"chunk_side must be a positive int, got {chunk_side!r}")
    plan = _check_writable(layers, False, chunk_side)
    target = resolve_target(directory, name)
    theirs: list[BaseException] = []
    try:
        with atomic_directory(
            target.parent, name, overwrite=overwrite, replaceable=_replaceable_store
        ) as tmp:
            writer = ZarrWriter(tmp, layers, plan)
            try:
                yield writer
            except BaseException as exc:
                theirs.append(exc)
                raise
            if not writer.finished:
                raise InvalidProductError("the product was not finished; nothing was written")
    except BaseException as exc:
        # what the caller raised (a cancelled run, say) is not a fault in writing
        if theirs and theirs[0] is not exc:
            raise theirs[0] from None
        raise


def _group_attributes(product: ProductSource, provenance: Provenance) -> dict[str, Any]:
    return {
        "georeference": None if product.georeference is None else thaw_json(product.georeference),
        "orss_product": {
            "format": ZARR_FORMAT_NAME,
            "format_version": ZARR_FORMAT_VERSION,
            "layers": list(product.names),
        },
        "provenance": provenance.to_dict(),
    }


def _declare_store(
    store: Store,
    *,
    attributes: dict[str, Any],
    layers: Sequence[LayerSource],
    plan: Mapping[str, tuple[np.dtype[Any], tuple[int, ...]]],
) -> tuple[zarr.Group, list[zarr.Array[Any]]]:
    """The group and the empty arrays of a product in ``store``: its metadata, no data."""
    group = zarr.open_group(store=store, mode="w-", zarr_format=3, attributes=attributes)
    arrays = []
    for layer in layers:
        dtype, chunks = plan[layer.name]
        arrays.append(
            group.create_array(
                name=layer.name,
                shape=layer.shape,
                chunks=chunks,
                dtype=dtype,
                serializer=BytesCodec(endian="little"),
                compressors=(ZstdCodec(level=ZSTD_LEVEL), Crc32cCodec()),
                filters=(),
                fill_value=_fill_value(layer, dtype),
                attributes=_layer_attrs(layer),
                dimension_names=("row", "col", "band")[: len(layer.shape)],
                config={"write_empty_chunks": True},
            )
        )
    return group, arrays


def _check_metadata_sizes(declared: tuple[zarr.Group, list[zarr.Array[Any]]]) -> None:
    """Refuse a ``zarr.json`` larger than a reader accepts, at the size it will be stored."""
    group, arrays = declared
    prototype = default_buffer_prototype()
    sizes = {"zarr.json": len(group.metadata.to_buffer_dict(prototype)["zarr.json"])}
    for array in arrays:
        key = f"{array.basename}/zarr.json"
        sizes[key] = len(array.metadata.to_buffer_dict(prototype)["zarr.json"])
    for problem in metadata_problems(sizes):
        raise InvalidProductError(problem.message)


# ---------------------------------------------------------------------- reading

_O_NOFOLLOW = _os.O_NOFOLLOW
_O_DIRECTORY = _os.O_DIRECTORY
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)

_GROUP_KEYS = frozenset({"attributes", "node_type", "zarr_format"})
_ARRAY_KEYS = frozenset(
    {
        "attributes",
        "chunk_grid",
        "chunk_key_encoding",
        "codecs",
        "data_type",
        "dimension_names",
        "fill_value",
        "node_type",
        "shape",
        "storage_transformers",
        "zarr_format",
    }
)
_ARRAY_ATTR_KEYS = frozenset({"orss_layer"})
_CHUNK_KEY_ENCODING = {"name": "default", "configuration": {"separator": "/"}}
_CRC32C_BYTES = 4

_ZSTD_MAGIC = 0xFD2FB528
_ZSTD_MAX_BLOCK_BYTES = 128 * 1024  # Block_Maximum_Size (RFC 8878 section 3.1.1.2.3)
_ZSTD_MIN_BYTES_PER_BLOCK = 512
"""A frame may have at most ``decoded_bytes // 512 + 4`` blocks. zstd's encoder emits blocks of
up to 128 KiB (a block splitter may cut them smaller, never near 512 bytes on average); the
bound keeps the pure-Python block walk linear in the chunk size, not in the file size."""


def _check_keys(document: Mapping[str, Any], allowed: frozenset[str], what: str) -> None:
    """Refuse any key outside ``allowed`` (naming it) and any allowed key that is missing."""
    unknown = sorted(set(document) - allowed)
    if unknown:
        raise UnknownMetadataKeyError(
            f"{what}: unknown metadata key {unknown[0]!r}"
            + (f" (and {len(unknown) - 1} more)" if len(unknown) > 1 else "")
            + f"; the only keys ORSS reads are {sorted(allowed)}. Keys such as "
            "'consolidated_metadata' would replace the documents that were validated"
        )
    missing = sorted(allowed - set(document))
    if missing:
        raise CorruptProductError(f"{what}: missing metadata key {missing[0]!r}")


def check_zstd_frame(payload: bytes | memoryview, decoded_bytes: int, what: str) -> None:
    """Refuse ``payload`` unless it is exactly one zstd frame that declares ``decoded_bytes``.

    Why: ``numcodecs.Zstd.decode`` (used by Zarr) allocates the *declared* content size of the
    first frame, sums the sizes of concatenated frames, skips a leading skippable frame, and
    for a frame with no declared size grows its output buffer geometrically until the data
    ends (all measured in WP-1.7e). Requiring one frame whose declared size equals the chunk's
    decoded size bounds the allocation by that size, and the decoder itself refuses a frame
    that expands beyond its declared size.

    Checked (RFC 8878 section 3.1.1): magic number at offset 0 (no skippable frame), no
    dictionary, a content-size field present and equal to ``decoded_bytes``, every block
    header walked (no reserved block type, no block above 128 KiB, a bounded block count,
    the sum of raw and RLE block sizes not above ``decoded_bytes``), the last block, the
    optional content checksum, and no byte after the frame.

    Args:
        payload: the stored chunk without the 4-byte crc32c trailer.
        decoded_bytes: the chunk's decoded size in bytes (``prod(chunk_shape) * itemsize``).
        what: for messages.

    Raises:
        TruncatedDataError: the frame is cut short (the same class the ENVI reader raises for a
            data file shorter than its header declares).
        CompressedChunkError: any other of the above fails.
    """
    n = len(payload)

    def refuse(reason: str) -> CompressedChunkError:
        return CompressedChunkError(f"{what}: {reason}")

    def cut_short(reason: str) -> TruncatedDataError:
        return TruncatedDataError(f"{what}: {reason}")

    if n < 6:
        raise cut_short("too short to be a zstd frame")
    if int.from_bytes(payload[:4], "little") != _ZSTD_MAGIC:
        raise refuse("not a single zstd frame (bad magic number, or a skippable frame first)")
    descriptor = payload[4]
    size_flag, single_segment = descriptor >> 6, (descriptor >> 5) & 1
    has_checksum = (descriptor >> 2) & 1
    if (descriptor >> 3) & 1:
        raise refuse("reserved bit set in the zstd frame header")
    if descriptor & 3:
        raise refuse("the zstd frame uses a dictionary")
    size_bytes = (1 if single_segment else 0, 2, 4, 8)[size_flag]
    if size_bytes == 0:
        raise refuse(
            f"the zstd frame does not declare its decoded size (expected {decoded_bytes} bytes)"
        )
    pos = 5 + (0 if single_segment else 1)
    if n < pos + size_bytes:
        raise cut_short("truncated zstd frame header")
    declared = int.from_bytes(payload[pos : pos + size_bytes], "little")
    if size_flag == 1:
        declared += 256
    pos += size_bytes
    if declared != decoded_bytes:
        raise refuse(
            f"the zstd frame declares {declared} decoded bytes but a chunk is {decoded_bytes}"
        )
    max_blocks = decoded_bytes // _ZSTD_MIN_BYTES_PER_BLOCK + 4
    blocks = 0
    known_bytes = 0
    while True:
        if pos + 3 > n:
            raise cut_short("truncated zstd frame (block header missing)")
        header = int.from_bytes(payload[pos : pos + 3], "little")
        pos += 3
        blocks += 1
        if blocks > max_blocks:
            raise refuse(f"the zstd frame has more than {max_blocks} blocks")
        block_type, block_size = (header >> 1) & 3, header >> 3
        if block_type == 3:
            raise refuse("reserved zstd block type")
        if block_size > _ZSTD_MAX_BLOCK_BYTES:
            raise refuse(f"zstd block of {block_size} bytes exceeds {_ZSTD_MAX_BLOCK_BYTES}")
        if block_type != 2:  # raw (0) and RLE (1) blocks regenerate exactly block_size bytes
            known_bytes += block_size
            if known_bytes > decoded_bytes:
                raise refuse("the zstd blocks regenerate more than the declared size")
        pos += 1 if block_type == 1 else block_size
        if pos > n:
            raise cut_short("truncated zstd frame (block data missing)")
        if header & 1:
            break
    if has_checksum:
        pos += 4
        if pos > n:
            raise cut_short("truncated zstd frame (content checksum missing)")
    if pos != n:
        raise refuse(
            f"{n - pos} bytes follow the first zstd frame (concatenated or trailing frames)"
        )


def _read_beneath(root_fd: int, parts: Sequence[str], max_bytes: int, what: str) -> bytes:
    """Read the regular file ``parts`` below the directory handle ``root_fd``.

    Every directory on the way and the file are opened with ``O_NOFOLLOW`` relative to the
    previous handle, so no symlink is followed at any component (a path-based open follows
    symlinks in the middle of a path). Reads exactly the file's size.

    Raises:
        FileNotFoundError: a component does not exist.
        UnsafePathError: a symlink, or a non-regular file.
        LimitExceededError: the file is larger than ``max_bytes`` (or grew while read).
    """
    opened: list[int] = []
    current = root_fd
    try:
        for index, part in enumerate(parts):
            is_leaf = index == len(parts) - 1
            flags = os.O_RDONLY | _O_NOFOLLOW | _O_BINARY
            flags |= _O_NONBLOCK if is_leaf else _O_DIRECTORY
            try:
                current_next = _os.open(part, flags, dir_fd=current)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
                    try:
                        found = _os.lstat(part, dir_fd=current)
                    except OSError:
                        raise FileNotFoundError(what) from exc
                    if _os.is_link(found):
                        raise UnsafePathError(f"{what}: {part!r} is a symlink") from exc
                    raise UnsafePathError(f"{what}: {part!r} is not a regular entry") from exc
                if isinstance(exc, PermissionError) and is_leaf:  # Windows: a directory
                    with contextlib.suppress(OSError):
                        if stat.S_ISDIR(_os.lstat(part, dir_fd=current).st_mode):
                            raise UnsafePathError(f"{what} is not a regular file") from exc
                raise
            opened.append(current_next)
            current = current_next
        info = os.fstat(current)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePathError(f"{what} is not a regular file")
        size = int(info.st_size)
        if size > max_bytes:
            raise LimitExceededError(f"{what} is {size} bytes; the limit is {max_bytes}")
        parts_read: list[bytes] = []
        remaining = size + 1
        while remaining > 0:
            block = os.read(current, min(remaining, 1 << 24))
            if not block:
                break
            parts_read.append(block)
            remaining -= len(block)
        data = b"".join(parts_read)
        if len(data) > size:
            raise LimitExceededError(f"{what} grew while it was being read")
        return data
    finally:
        for fd in opened:
            _os.close(fd)


@dataclass(frozen=True)
class _ChunkSpec:
    """What a layer's chunk keys and bytes must look like."""

    grid: tuple[int, ...]  # chunks along each axis
    decoded_bytes: int


class _StoreGuard:
    """The identity of an opened store and the validated bytes Zarr is allowed to see.

    Identity: a directory handle on the store root is opened at the start (``O_NOFOLLOW``)
    and kept; its ``(st_dev, st_ino)`` is recorded. While the handle is open the directory's
    inode cannot be reused, so a path that later resolves to the same ``(st_dev, st_ino)`` is
    the opened directory. Every read compares ``lstat(root path)`` with it (a store replaced
    by renaming another directory into place, deleted, or swapped for a symlink fails) and
    compares the SHA-256 of the group and layer ``zarr.json`` documents with the digests taken
    at open. Every chunk is opened relative to the handle with no symlink followed.

    Known limits: a chunk file whose bytes are edited in place keeps the inode and is only
    caught by Zarr's crc32c (an integrity check, not authentication); a store renamed away
    and back, or an attacker who can write inside the store, are out of scope.
    """

    def __init__(self, root: Path, limits: ReadLimits) -> None:
        self.root = root
        self.limits = limits
        self._fd = _os.open(root, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_BINARY)
        self._finalizer = weakref.finalize(self, _os.close, self._fd)
        self.closed = False
        self._lock = threading.Lock()
        self._in_flight = 0
        self.documents: dict[str, bytes] = {}
        self._digests: dict[str, str] = {}
        self.chunk_specs: dict[str, _ChunkSpec] = {}
        self._metadata_total = 0
        try:
            info = _os.fstat(self._fd)
            self.identity = (info.st_dev, info.st_ino)
            self.check_identity()
        except BaseException:
            self._finalizer()  # a guard that never finished opening must not keep the handle
            raise

    def close(self) -> None:
        """Mark the guard closed and release the directory handle: at once if no read is in
        flight, otherwise when the last one finishes (a read that was already running completes
        with the data of the opened store; reads started afterwards raise
        :class:`~orss.errors.ProductClosedError`). The handle's number is never released while a
        read can still use it, so it cannot be reused by another file under a running read.
        Idempotent."""
        with self._lock:
            self.closed = True
            release = self._in_flight == 0
        if release:
            self._finalizer()

    @contextlib.contextmanager
    def hold(self, *, nested: bool = False) -> Iterator[None]:
        """Keep the directory handle open for the duration of a read.

        Raises :class:`~orss.errors.ProductClosedError` if the guard is closed, unless
        ``nested`` and a read is already in flight (a chunk fetched by the read that holds the
        guard; Zarr runs those in other threads).
        """
        with self._lock:
            if self.closed and not (nested and self._in_flight > 0):
                raise ProductClosedError(
                    f"the product at {_os.shown(self.root)} is closed; reopen it with read_zarr"
                )
            self._in_flight += 1
        try:
            yield
        finally:
            with self._lock:
                self._in_flight -= 1
                release = self.closed and self._in_flight == 0
            if release:
                self._finalizer()

    def check_identity(self) -> None:
        try:
            info = os.lstat(self.root)
        except OSError as exc:
            raise StoreChangedError(
                f"the store {_os.shown(self.root)} no longer exists ({exc}); reopen the product"
            ) from exc
        if _os.is_link(info) or (info.st_dev, info.st_ino) != self.identity:
            raise StoreChangedError(
                f"the store {_os.shown(self.root)} has been replaced since it was opened; "
                "reopen the product"
            )

    def read_document(self, key: str) -> bytes:
        """Read ``key`` (``zarr.json`` or ``<layer>/zarr.json``) and remember its digest."""
        data = self._read_document(key)
        self._metadata_total += len(data)
        if self._metadata_total > self.limits.max_total_metadata_bytes:
            raise LimitExceededError(
                f"the store's zarr.json documents total more than "
                f"{self.limits.max_total_metadata_bytes} bytes"
            )
        self.documents[key] = data
        self._digests[key] = hashlib.sha256(data).hexdigest()
        return data

    def _read_document(self, key: str) -> bytes:
        what = f"Zarr metadata {key!r}"
        try:
            return _read_beneath(self._fd, key.split("/"), self.limits.max_metadata_bytes, what)
        except FileNotFoundError as exc:
            raise ProductNotFoundError(f"{what} does not exist") from exc
        except OSError as exc:
            raise ProductAccessError(
                f"cannot read {what} in {_os.shown(self.root)}: {exc}"
            ) from exc

    def check_unchanged(self, layer: str) -> None:
        """Raise StoreChangedError unless the store and the group and layer metadata are the
        ones recorded at open. The caller holds the guard (:meth:`hold`)."""
        self.check_identity()
        for key in ("zarr.json", f"{layer}/zarr.json"):
            try:
                data = self._read_document(key)
            except ProductNotFoundError as exc:
                raise StoreChangedError(f"{exc}: the store changed since it was opened") from exc
            if hashlib.sha256(data).hexdigest() != self._digests[key]:
                raise StoreChangedError(
                    f"Zarr metadata {key!r} changed since the store was opened; reopen it"
                )

    def read_chunk(self, key: str) -> bytes:
        """Return the validated stored bytes of chunk ``key`` (``<layer>/c/<i>/<j>[/<k>]``)."""
        with self.hold(nested=True):
            return self._read_chunk(key)

    def _read_chunk(self, key: str) -> bytes:
        parts = key.split("/")
        spec = self.chunk_specs.get(parts[0])
        indices = parts[2:]
        if (
            spec is None
            or len(parts) != 2 + len(spec.grid)
            or parts[1] != "c"
            or not all(
                p.isascii() and p.isdigit() and str(int(p)) == p and int(p) < g
                for p, g in zip(indices, spec.grid, strict=True)
            )
        ):
            raise CorruptProductError(f"Zarr asked for the unexpected chunk key {key!r}")
        self.check_identity()
        what = f"chunk {key!r}"
        try:
            data = _read_beneath(
                self._fd, parts, stored_chunk_limit(self.limits.max_chunk_bytes), what
            )
        except FileNotFoundError as exc:
            raise MissingChunkError(
                f"{what} is missing from {_os.shown(self.root)}; ORSS writes every chunk, so the "
                "store is damaged or was changed after it was opened"
            ) from exc
        except OSError as exc:
            raise ProductAccessError(
                f"cannot read {what} in {_os.shown(self.root)}: {exc}"
            ) from exc
        self.check_identity()
        if len(data) <= _CRC32C_BYTES:
            raise TruncatedDataError(f"{what} is too short to hold a zstd frame and a checksum")
        check_zstd_frame(memoryview(data)[:-_CRC32C_BYTES], spec.decoded_bytes, what)
        return data


class _GuardedStore(LocalStore):
    """A read-only Zarr store that serves only validated documents and checked chunks."""

    def __init__(self, guard: _StoreGuard) -> None:
        super().__init__(guard.root, read_only=True)
        self._guard = guard

    def with_read_only(self, read_only: bool = False) -> _GuardedStore:
        if not read_only:
            raise UnsupportedProductError("an opened product store is read-only")
        return self

    def _fetch(self, key: str, prototype: BufferPrototype | None, byte_range: Any) -> Buffer | None:
        if prototype is None:
            prototype = default_buffer_prototype()
        if byte_range is not None:
            raise UnsupportedProductError("partial chunk reads are not supported")
        if key.endswith("zarr.json"):
            document = self._guard.documents.get(key)
            return None if document is None else prototype.buffer.from_bytes(document)
        return prototype.buffer.from_bytes(self._guard.read_chunk(key))

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: Any = None,
    ) -> Buffer | None:
        return await asyncio.to_thread(self._fetch, key, prototype, byte_range)

    def get_sync(
        self,
        key: str,
        *,
        prototype: BufferPrototype | None = None,
        byte_range: Any = None,
    ) -> Buffer | None:
        return self._fetch(key, prototype, byte_range)

    async def get_partial_values(
        self, prototype: BufferPrototype, key_ranges: Any
    ) -> list[Buffer | None]:
        return [await self.get(key, prototype, byte_range) for key, byte_range in key_ranges]

    async def exists(self, key: str) -> bool:
        return key in self._guard.documents


@dataclass(frozen=True, eq=False)
class ZarrLayer:
    """A layer of a Zarr product, read lazily.

    Indexing (``layer[r0:r1, c0:c1]``) reads only the chunks it touches and returns a NumPy
    array; :meth:`load` reads the whole layer into a read-only :class:`Layer`. Every read
    either returns data of the product that was opened or raises: a missing chunk is
    :class:`~orss.errors.MissingChunkError` (never the fill value), a symlinked chunk is
    :class:`~orss.errors.UnsafePathError`, and a store deleted, replaced or edited since it
    was opened is :class:`~orss.errors.StoreChangedError`.
    """

    name: str
    kind: LayerKind
    unit: str
    bands: BandTable | None
    nodata: int | float | None
    description: str
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    source_dtype: str
    """The dtype the layer had before writing (``float64`` for a layer narrowed to float32)."""
    chunks: tuple[int, ...]
    _array: Any
    _guard: Any

    @property
    def n_bands(self) -> int | None:
        return self.shape[2] if len(self.shape) == 3 else None

    def read_block(
        self, rows: slice, cols: slice = slice(None), bands: slice = slice(None)
    ) -> NDArray[Any]:
        """The :class:`~orss.io.product.LayerSource` read: ``layer[rows, cols, bands]``."""
        if len(self.shape) == 2:
            if bands != slice(None):
                raise InvalidProductError(f"layer {self.name!r} is 2-D and has no bands to select")
            return self[rows, cols]
        return self[rows, cols, bands]

    def __getitem__(self, key: Any) -> NDArray[Any]:
        with self._guard.hold():  # close() from another thread waits for this read
            self._guard.check_unchanged(self.name)
            try:
                return np.asarray(self._array[key])
            except OrssError:
                raise
            except (IndexError, TypeError) as exc:
                raise InvalidProductError(
                    f"layer {self.name!r}: invalid selection {key!r}: {exc}"
                ) from exc
            except Exception as exc:
                raise CorruptProductError(
                    f"layer {self.name!r}: reading chunks failed: {exc}"
                ) from exc

    def load(self) -> Layer:
        """Read the whole layer into memory (one allocation of its size)."""
        return Layer(
            self.name,
            self[...],
            self.kind,
            self.unit,
            self.bands,
            self.nodata,
            self.description,
            copy=False,
        )


@dataclass(frozen=True, eq=False)
class ZarrProduct:
    """A product opened from a Zarr store; layers are lazy (:class:`ZarrLayer`).

    ``name in product``, ``iter(product)`` (layer names) and ``len(product)`` (number of
    layers) behave as on :class:`~orss.io.Product`, except that iteration yields names.
    """

    path: Path
    layers: tuple[ZarrLayer, ...]
    provenance: Provenance
    georeference: Mapping[str, JSONValue] | None
    _guard: Any = field(default=None, repr=False)

    @property
    def store_identity(self) -> tuple[int, int]:
        """``(st_dev, st_ino)`` of the store directory that was opened."""
        identity: tuple[int, int] = self._guard.identity
        return identity

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has been called."""
        return bool(self._guard.closed)

    def close(self) -> None:
        """Release the store's directory handle now. Later layer reads raise
        :class:`~orss.errors.ProductClosedError`; layers already loaded into memory are
        unaffected. A read running in another thread finishes first (the handle is released
        when the last one ends) and returns its data. Calling it again does nothing. A product
        that is never closed releases its handle when it is garbage-collected."""
        self._guard.close()

    def __enter__(self) -> ZarrProduct:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(layer.name for layer in self.layers)

    @property
    def rows(self) -> int:
        return self.layers[0].shape[0]

    @property
    def cols(self) -> int:
        return self.layers[0].shape[1]

    def __getitem__(self, name: str) -> ZarrLayer:
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise KeyError(f"no layer {name!r}; layers are {list(self.names)}")

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.layers)

    def load(self) -> Product:
        """Read every layer into memory and return a :class:`Product`."""
        return Product(
            tuple(layer.load() for layer in self.layers), self.provenance, self.georeference
        )


def _corrupt(what: str, exc: Exception) -> CorruptProductError:
    return CorruptProductError(f"{what}: {exc}")


@dataclass(frozen=True)
class _WalkResult:
    chunk_files: Mapping[str, Counter[int]]
    """Per top-level directory: regular files by depth below the store root (a chunk of a
    3-D layer is at depth 5: ``<layer>/c/<i>/<j>/<k>``), excluding ``<layer>/zarr.json``.
    Hidden regular files (names starting with ``.``, such as macOS ``.DS_Store``) are not
    counted: the reader ignores them."""
    chunk_dirs: Mapping[str, Counter[int]]
    """Per top-level directory: directories by depth below the store root."""


def _walk_store(root: Path, limits: ReadLimits) -> _WalkResult:
    """Refuse symlinks, special files, oversized files and too many entries anywhere; count
    chunk files per layer directory (one linear pass)."""
    count = 0
    metadata_total = 0
    chunk_files: dict[str, Counter[int]] = {}
    chunk_dirs: dict[str, Counter[int]] = {}
    stack: list[tuple[Path, tuple[str, ...]]] = [(root, ())]
    while stack:
        current, rel = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError as exc:
            raise ProductAccessError(f"cannot list {_os.shown(current)}: {exc}") from exc
        for entry in entries:
            count += 1
            if count > limits.max_files:
                raise LimitExceededError(
                    f"store {_os.shown(root)} has more than {limits.max_files} entries"
                )
            info = entry.stat(follow_symlinks=False)
            entry_rel = (*rel, entry.name)
            if _os.is_link(info):
                raise UnsafePathError(f"store contains a symlink: {_os.shown(entry.path)}")
            if stat.S_ISDIR(info.st_mode):
                stack.append((Path(entry.path), entry_rel))
                if len(entry_rel) >= 2:
                    chunk_dirs.setdefault(entry_rel[0], Counter())[len(entry_rel)] += 1
                    if (
                        len(entry_rel) >= 3
                        and entry_rel[1] == "c"
                        and not _CHUNK_NAME.fullmatch(entry.name)
                    ):
                        raise CorruptProductError(
                            f"{_os.shown(entry.path)} is not a chunk key: only integers are "
                            "named below c/"
                        )
            elif not stat.S_ISREG(info.st_mode):
                raise UnsafePathError(f"store contains a special file: {_os.shown(entry.path)}")
            elif entry.name.startswith("."):
                continue  # hidden regular file (.DS_Store): not part of the product, ignored
            elif entry.name == "zarr.json" and len(entry_rel) > 2:
                raise CorruptProductError(
                    f"{_os.shown(entry.path)}: a zarr.json below a layer's c/ directory is "
                    "not part of "
                    "an ORSS product (nested Zarr nodes are refused)"
                )
            elif (
                len(entry_rel) >= 3
                and entry_rel[1] == "c"
                and not _CHUNK_NAME.fullmatch(entry.name)
            ):
                raise CorruptProductError(
                    f"{_os.shown(entry.path)} is not a chunk file: only integers are named below c/"
                )
            elif entry.name == "zarr.json" and len(entry_rel) <= 2:
                if info.st_size > limits.max_metadata_bytes:
                    raise LimitExceededError(
                        f"{_os.shown(entry.path)} is {info.st_size} bytes; the metadata limit is "
                        f"{limits.max_metadata_bytes}"
                    )
                metadata_total += info.st_size
                if metadata_total > limits.max_total_metadata_bytes:
                    raise LimitExceededError(
                        f"the zarr.json files of {_os.shown(root)} total more than "
                        f"{limits.max_total_metadata_bytes} bytes"
                    )
            else:
                stored_limit = stored_chunk_limit(limits.max_chunk_bytes)
                if info.st_size > stored_limit:
                    raise LimitExceededError(
                        f"{_os.shown(entry.path)} is {info.st_size} bytes; the stored-chunk "
                        "limit is "
                        f"{stored_limit} (the zstd worst case for ReadLimits.max_chunk_bytes = "
                        f"{limits.max_chunk_bytes}, plus the 4-byte checksum)"
                    )
                if len(entry_rel) >= 2:
                    chunk_files.setdefault(entry_rel[0], Counter())[len(entry_rel)] += 1
    return _WalkResult(chunk_files, chunk_dirs)


def _read_metadata(guard: _StoreGuard, key: str, node_type: str) -> Mapping[str, Any]:
    data = guard.read_document(key)
    path = f"{key!r}"
    try:
        parsed = strict_loads(data, path)
    except InvalidProductError as exc:
        raise _corrupt("invalid Zarr metadata", exc) from exc
    if not isinstance(parsed, Mapping):
        raise CorruptProductError(f"{path} is not a JSON object")
    if parsed.get("zarr_format") != 3:
        raise UnsupportedProductError(f"{path} is not Zarr format 3")
    _check_keys(parsed, _GROUP_KEYS if node_type == "group" else _ARRAY_KEYS, path)
    return parsed


def _int_list(value: object, what: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(type(v) is int and v >= 1 for v in value):
        raise CorruptProductError(f"{what} must be a list of positive integers")
    return tuple(value)


def _parse_nodata(value: object, what: str) -> int | float | None:
    if value is None:
        return None
    if value == "NaN":
        return math.nan
    if type(value) is int:
        return value
    raise CorruptProductError(f'{what}: nodata must be null, "NaN" or an integer')


def _expected_codecs(itemsize: int, level: int) -> list[dict[str, Any]]:
    """The codec chain the ORSS writer produces, as Zarr serialises it."""
    serializer: dict[str, Any] = {"name": "bytes"}
    if itemsize > 1:
        serializer["configuration"] = {"endian": "little"}
    return [
        serializer,
        {"name": "zstd", "configuration": {"level": level, "checksum": False}},
        {"name": "crc32c"},
    ]


def _check_codecs(codecs: object, itemsize: int, what: str) -> list[dict[str, Any]]:
    """Require exactly ``bytes`` -> ``zstd`` -> ``crc32c`` (what :func:`write_zarr` writes)."""
    if not isinstance(codecs, list):
        raise CorruptProductError(f"{what}: codecs must be a list")
    names = [c.get("name") if isinstance(c, Mapping) else None for c in codecs]
    if names != ["bytes", "zstd", "crc32c"]:
        raise UnsupportedCodecError(
            f"{what}: codec chain {names} is not supported; ORSS reads only "
            "['bytes', 'zstd', 'crc32c'] (sharding and other codecs are refused)"
        )
    zstd = codecs[1].get("configuration")
    level = zstd.get("level") if isinstance(zstd, Mapping) else None
    if type(level) is not int or not 1 <= level <= 22:
        raise CorruptProductError(f"{what}: zstd level must be an integer from 1 to 22")
    expected = _expected_codecs(itemsize, level)
    if codecs != expected:
        raise UnsupportedCodecError(
            f"{what}: codecs {codecs} differ from the chain ORSS writes, {expected}"
        )
    return expected


def _expected_fill(dtype: np.dtype[Any], nodata: int | float | None) -> Any:
    if dtype.kind == "f":
        return "NaN"
    if dtype.kind == "b":
        return False
    return 0 if nodata is None else int(nodata)


def _check_fill(value: object, expected: object, what: str) -> None:
    ok = (
        value == "NaN"
        if expected == "NaN"
        else value is False
        if expected is False
        else type(value) is int and value == expected
    )
    if not ok:
        raise CorruptProductError(f"{what}: fill_value must be {expected!r}, got {value!r}")


def _parse_layer(
    guard: _StoreGuard,
    name: str,
    rows_cols: tuple[int, int] | None,
    walk: _WalkResult,
    limits: ReadLimits,
) -> dict[str, Any]:
    meta = _read_metadata(guard, f"{name}/zarr.json", "array")
    what = f"layer {name!r}"
    if meta.get("node_type") != "array":
        raise CorruptProductError(f"{what} is not a Zarr array")
    shape = _int_list(meta.get("shape"), f"{what} shape")
    if len(shape) not in (2, 3):
        raise CorruptProductError(f"{what} must be 2-D or 3-D, got shape {shape}")
    data_type = meta.get("data_type")
    if not isinstance(data_type, str) or data_type not in ALLOWED_DTYPES:
        raise UnsupportedProductError(f"{what}: unsupported data type {data_type!r}")
    dtype = np.dtype(data_type)
    check_layer_size(shape, dtype.itemsize, limits, what)
    if rows_cols is not None and shape[:2] != rows_cols:
        raise CorruptProductError(
            f"{what} has (rows, cols) {shape[:2]}, other layers have {rows_cols}"
        )
    grid = meta.get("chunk_grid")
    if not isinstance(grid, Mapping) or grid.get("name") != "regular":
        raise UnsupportedProductError(f"{what}: only regular chunk grids are supported")
    _check_keys(grid, frozenset({"name", "configuration"}), f"{what} chunk_grid")
    configuration = grid.get("configuration")
    if not isinstance(configuration, Mapping):
        raise CorruptProductError(f"{what}: chunk grid has no configuration")
    _check_keys(configuration, frozenset({"chunk_shape"}), f"{what} chunk_grid configuration")
    chunks = _int_list(configuration.get("chunk_shape"), f"{what} chunk shape")
    if len(chunks) != len(shape):
        raise CorruptProductError(f"{what}: chunk shape {chunks} does not match shape {shape}")
    decoded_bytes = math.prod(chunks) * dtype.itemsize
    if decoded_bytes > limits.max_chunk_bytes:
        raise LimitExceededError(
            f"{what}: chunks of {chunks} exceed the chunk limit of {limits.max_chunk_bytes} bytes"
        )
    grid_shape = tuple(-(-n // c) for n, c in zip(shape, chunks, strict=True))
    n_chunks = math.prod(grid_shape)
    if n_chunks > limits.max_files:
        raise LimitExceededError(
            f"{what}: shape {shape} in chunks of {chunks} is {n_chunks} chunks, more than the "
            f"limit of {limits.max_files} files"
        )
    if meta.get("chunk_key_encoding") != _CHUNK_KEY_ENCODING:
        raise UnsupportedProductError(
            f"{what}: chunk_key_encoding must be {_CHUNK_KEY_ENCODING}, "
            f"got {meta.get('chunk_key_encoding')!r}"
        )
    if meta.get("storage_transformers") != []:
        raise UnsupportedProductError(f"{what}: storage_transformers must be an empty list")
    if meta.get("dimension_names") != ["row", "col", "band"][: len(shape)]:
        raise CorruptProductError(
            f"{what}: dimension_names must be {['row', 'col', 'band'][: len(shape)]}"
        )
    codecs = _check_codecs(meta.get("codecs"), dtype.itemsize, what)
    attributes = meta.get("attributes")
    if not isinstance(attributes, Mapping):
        raise CorruptProductError(f"{what}: attributes must be an object")
    _check_keys(attributes, _ARRAY_ATTR_KEYS, f"{what} attributes")
    info = attributes["orss_layer"]
    if not isinstance(info, Mapping) or set(info) != _LAYER_KEYS:
        raise CorruptProductError(
            f"{what}: attribute orss_layer must be an object with keys {sorted(_LAYER_KEYS)}"
        )
    source_dtype = info["source_dtype"]
    if not isinstance(source_dtype, str) or source_dtype not in ALLOWED_DTYPES:
        raise CorruptProductError(f"{what}: invalid source_dtype {source_dtype!r}")
    try:
        bands = None if info["bands"] is None else BandTable.from_dict(info["bands"])
        nodata = _parse_nodata(info["nodata"], what)
        # Validate kind, unit, bands, nodata and description against the declared dtype and
        # shape, before any data is read: the same function the writers call.
        check_layer_metadata(
            name,
            shape,
            dtype,
            info["kind"],
            info["unit"],
            bands,
            nodata,
            info["description"],
        )
    except InvalidProductError as exc:
        raise _corrupt(f"invalid metadata for {what}", exc) from exc
    fill_value = _expected_fill(dtype, nodata)
    _check_fill(meta.get("fill_value"), fill_value, what)
    present = walk.chunk_files.get(name, Counter())
    depth = 2 + len(shape)
    if walk.chunk_dirs.get(name, Counter())[depth]:
        raise UnsafePathError(
            f"{what}: a directory sits where a chunk file is expected "
            f"(at depth {depth} below {name!r}/c)"
        )
    if present[depth] < n_chunks:
        raise MissingChunkError(
            f"{what}: {n_chunks - present[depth]} of {n_chunks} chunks are missing"
        )
    if sum(present.values()) != n_chunks:
        raise CorruptProductError(
            f"{what}: the store has {sum(present.values())} files besides zarr.json where "
            f"{n_chunks} chunks are expected"
        )
    guard.chunk_specs[name] = _ChunkSpec(grid_shape, decoded_bytes)
    return {
        "name": name,
        "kind": LayerKind(info["kind"]),
        "unit": info["unit"],
        "bands": bands,
        "nodata": nodata,
        "description": info["description"],
        "shape": shape,
        "dtype": dtype,
        "source_dtype": source_dtype,
        "chunks": chunks,
        "_codecs": codecs,
        "_fill_value": fill_value,
        "_attributes": attributes,
    }


def _open_array(store: _GuardedStore, name: str) -> Any:
    """Open one array through the guarded store (never through the group, so consolidated
    metadata is never consulted). A seam for tests."""
    return zarr.open_array(store=store, path=name, mode="r", zarr_format=3)


def _check_zarr_view(array: Any, parsed: Mapping[str, Any]) -> None:
    """Refuse the layer unless the metadata Zarr holds equals what ORSS parsed and validated."""
    name = parsed["name"]
    md = array.metadata
    expected_fill = parsed["_fill_value"]
    fill = md.fill_value
    fill_ok = (
        bool(np.isnan(fill))
        if expected_fill == "NaN"
        else bool(fill == expected_fill and type(fill.item()) is type(expected_fill))
    )
    mismatches = []
    if tuple(array.shape) != parsed["shape"]:
        mismatches.append(f"shape {tuple(array.shape)} vs {parsed['shape']}")
    if array.dtype != parsed["dtype"]:
        mismatches.append(f"dtype {array.dtype} vs {parsed['dtype']}")
    if tuple(array.chunks) != parsed["chunks"] or getattr(array, "shards", None) is not None:
        mismatches.append(f"chunk grid {tuple(array.chunks)} vs {parsed['chunks']}")
    if [c.to_dict() for c in md.codecs] != parsed["_codecs"]:
        mismatches.append("codec chain")
    if not fill_ok:
        mismatches.append(f"fill value {fill!r} vs {expected_fill!r}")
    if tuple(md.dimension_names or ()) != ("row", "col", "band")[: len(parsed["shape"])]:
        mismatches.append(f"dimension names {md.dimension_names}")
    if md.chunk_key_encoding.to_dict() != _CHUNK_KEY_ENCODING:
        mismatches.append("chunk key encoding")
    if tuple(md.storage_transformers) != ():
        mismatches.append("storage transformers")
    if dict(md.attributes) != dict(parsed["_attributes"]):
        mismatches.append("attributes")
    if mismatches:
        raise CorruptProductError(
            f"layer {name!r}: the metadata Zarr holds differs from the validated metadata: "
            + "; ".join(mismatches)
        )


def read_zarr(
    path: str | os.PathLike[str], *, limits: ReadLimits = DEFAULT_READ_LIMITS
) -> ZarrProduct:
    """Open a product store written by :func:`write_zarr`, as untrusted input.

    Nothing is allocated for layer data until a layer is indexed or loaded. Metadata is read
    once through a directory handle and validated against an allow-list; Zarr is given only
    those bytes (see :class:`ZarrLayer` for what every later read guarantees). The product
    holds a directory handle until :meth:`ZarrProduct.close` (or ``with read_zarr(p) as
    product:``, or garbage collection).

    Raises:
        InvalidProductError: ``path`` is not a path (an int, ``None``, bytes, a NUL character)
            or ``limits`` is not a :class:`~orss.io.ReadLimits`.
        ProductNotFoundError: no such store.
        UnsafePathError: a symlink or special file (a FIFO at the store's path too) in or at
            the store, or a directory where a chunk file is expected.
        ProductAccessError: the operating system refused or failed an access (no permission to
            search a directory or read a file, a path longer than the system limit, an I/O
            error); the ``OSError`` is the ``__cause__`` and the path is in the message.
        LimitExceededError: declared sizes, file counts or metadata bytes beyond ``limits``.
        CorruptProductError: malformed metadata, inconsistent layers, invalid provenance, a
            path that is a regular file, a file in the store that is not the product's (a hidden
            regular file such as ``.DS_Store`` is ignored), names under ``c/`` that are not
            chunk keys, a ``zarr.json`` below ``c/``.
        MissingChunkError: a chunk is absent (a :class:`~orss.errors.MissingDataError`).
        StoreChangedError: the store was replaced while it was being opened.
        TruncatedDataError: a chunk cut short (raised when the layer is read).
        UnknownMetadataKeyError: a metadata key outside the allow-list (for example
            ``consolidated_metadata``).
        UnsupportedCodecError: a codec chain other than bytes, zstd, crc32c (for example
            sharding).
        UnsupportedProductError: a newer format version, a newer provenance schema, an
            unsupported data type or grid, or a directory that is an ENVI bundle or a Zarr
            v2 store.
    """
    path = check_path_arg(path, "path")
    try:
        return _read_zarr(path, limits)
    except OSError as exc:
        raise ProductAccessError(f"cannot read Zarr product {_os.shown(path)}: {exc}") from exc


def _looks_like_envi_bundle(root: Path) -> bool:
    with os.scandir(root) as scan:
        return any(entry.name.endswith(".hdr") for entry in scan)


def _read_zarr(path: str | os.PathLike[str], limits: ReadLimits) -> ZarrProduct:
    if not isinstance(limits, ReadLimits):
        raise InvalidProductError("limits must be a ReadLimits")
    try:
        mode = os.lstat(path).st_mode
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ProductNotFoundError(f"Zarr store {_os.shown(path)} does not exist") from exc
    # any other OSError (permission, path too long, ...) propagates to read_zarr's wrapper
    if not (stat.S_ISDIR(mode) or stat.S_ISLNK(mode) or stat.S_ISREG(mode)):
        raise UnsafePathError(
            f"{_os.shown(path)} is a special file (a FIFO, device or socket), not a store"
        )
    if not stat.S_ISDIR(mode) and not stat.S_ISLNK(mode):
        raise CorruptProductError(
            f"{_os.shown(path)} is not a directory; a Zarr product is a directory (a .zarr store)"
        )
    root = untrusted_directory(path, "Zarr store")
    if not (root / "zarr.json").exists() and _looks_like_envi_bundle(root):
        raise UnsupportedProductError(
            f"{_os.shown(root)} is an ENVI bundle, not a Zarr product; read it with read_envi"
        )
    guard = _StoreGuard(root, limits)
    try:
        return _open_store(root, guard, limits)
    except BaseException:
        guard.close()  # the exception (and its traceback) must not keep the handle alive
        raise


def _open_store(root: Path, guard: _StoreGuard, limits: ReadLimits) -> ZarrProduct:
    walk = _walk_store(root, limits)
    if not (root / "zarr.json").exists() and any(
        (root / marker).exists() for marker in (".zgroup", ".zarray", ".zmetadata")
    ):
        raise UnsupportedProductError(
            f"{_os.shown(root)} is a Zarr v2 store; only Zarr format 3 products are supported"
        )
    meta = _read_metadata(guard, "zarr.json", "group")
    if meta.get("node_type") != "group":
        raise CorruptProductError(f"{_os.shown(root)} is not a Zarr group")
    attributes = meta.get("attributes")
    if not isinstance(attributes, Mapping) or set(attributes) != _GROUP_ATTR_KEYS:
        raise CorruptProductError(
            f"{_os.shown(root)} is not an ORSS product: group attributes must be exactly "
            f"{sorted(_GROUP_ATTR_KEYS)}"
        )
    info = attributes["orss_product"]
    if not isinstance(info, Mapping) or set(info) != _PRODUCT_KEYS:
        raise CorruptProductError(
            f"orss_product must be an object with keys {sorted(_PRODUCT_KEYS)}"
        )
    if info["format"] != ZARR_FORMAT_NAME:
        raise CorruptProductError(f"unknown product format {info['format']!r}")
    version = info["format_version"]
    if type(version) is not int or version < 1:
        raise CorruptProductError(f"invalid format_version {version!r}")
    if version > ZARR_FORMAT_VERSION:
        raise UnsupportedProductError(
            f"product format version {version} is newer than the supported {ZARR_FORMAT_VERSION}"
        )
    names = info["layers"]
    if not isinstance(names, list) or not names:
        raise CorruptProductError("orss_product.layers must be a non-empty list")
    if len(names) > limits.max_layers:
        raise LimitExceededError(f"{len(names)} layers exceed the limit of {limits.max_layers}")
    try:
        for layer_name in names:
            check_layer_name(layer_name)
        provenance = Provenance.from_dict(attributes["provenance"])
    except InvalidProductError as exc:
        raise _corrupt("invalid product metadata", exc) from exc
    if len(set(names)) != len(names):
        raise CorruptProductError("orss_product.layers has duplicate names")
    entries = {e.name for e in root.iterdir() if not e.name.startswith(".")} - {"zarr.json"}
    if entries != set(names):
        raise CorruptProductError(
            f"store entries {sorted(entries)} do not match the declared layers {names}"
        )
    georeference = attributes["georeference"]
    if georeference is not None and not isinstance(georeference, Mapping):
        raise CorruptProductError("georeference must be an object or null")

    parsed: list[dict[str, Any]] = []
    rows_cols: tuple[int, int] | None = None
    for layer_name in names:
        layer_info = _parse_layer(guard, layer_name, rows_cols, walk, limits)
        rows_cols = layer_info["shape"][:2]
        parsed.append(layer_info)

    store = _GuardedStore(guard)
    layers = []
    for layer_info in parsed:
        layer_name = layer_info["name"]
        try:
            array = _open_array(store, layer_name)
        except OrssError:
            raise
        except Exception as exc:
            raise _corrupt(f"cannot open layer {layer_name!r}", exc) from exc
        _check_zarr_view(array, layer_info)
        public = {k: v for k, v in layer_info.items() if not k.startswith("_")}
        layers.append(ZarrLayer(**public, _array=array, _guard=guard))
    guard.check_identity()  # the store was not swapped while it was being opened
    frozen: Mapping[str, JSONValue] | None = None
    if georeference is not None:
        try:
            value = freeze_json(georeference, "georeference")
        except InvalidProductError as exc:
            raise _corrupt("invalid georeference", exc) from exc
        assert isinstance(value, Mapping)  # noqa: S101 - checked above
        frozen = value
    return ZarrProduct(root, tuple(layers), provenance, frozen, guard)
