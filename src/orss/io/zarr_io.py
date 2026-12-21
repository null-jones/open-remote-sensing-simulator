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
special files, bounded counts and sizes), parses every ``zarr.json`` itself with limits
before Zarr sees it, checks that every chunk exists, and wraps every Zarr failure in an
:mod:`orss.errors` exception. Layers are returned lazily (:class:`ZarrLayer`); call
:meth:`ZarrLayer.load` or :meth:`ZarrProduct.load` to read them into memory.
"""

from __future__ import annotations

import math
import os
import stat
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from numpy.typing import NDArray
from zarr.codecs import BytesCodec, Crc32cCodec, ZstdCodec
from zarr.storage import LocalStore

from orss.errors import (
    CorruptProductError,
    InvalidProductError,
    LimitExceededError,
    MissingProvenanceError,
    OrssError,
    UnsafePathError,
    UnsupportedProductError,
)
from orss.io._fs import (
    atomic_directory,
    open_untrusted,
    read_untrusted,
    resolve_target,
    untrusted_directory,
)
from orss.io._json import JSONValue, freeze_json, strict_loads, thaw_json
from orss.io.limits import DEFAULT_READ_LIMITS, ReadLimits, check_layer_size
from orss.io.product import (
    ALLOWED_DTYPES,
    BandTable,
    Layer,
    LayerKind,
    Product,
    check_layer_name,
)
from orss.io.provenance import Provenance

__all__ = [
    "DEFAULT_CHUNK_SIDE",
    "MAX_DEFAULT_CHUNK_BYTES",
    "ZARR_FORMAT_NAME",
    "ZARR_FORMAT_VERSION",
    "ZSTD_LEVEL",
    "ZarrLayer",
    "ZarrProduct",
    "default_chunk_shape",
    "read_zarr",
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


def _chunk_regions(
    rows: int, cols: int, chunk_rows: int, chunk_cols: int
) -> Iterator[tuple[slice, slice]]:
    for r0 in range(0, rows, chunk_rows):
        for c0 in range(0, cols, chunk_cols):
            yield slice(r0, min(r0 + chunk_rows, rows)), slice(c0, min(c0 + chunk_cols, cols))


def _stored_dtype(layer: Layer, keep_dtype: bool) -> np.dtype[Any]:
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


def _layer_attrs(layer: Layer) -> dict[str, Any]:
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


def _fill_value(layer: Layer, dtype: np.dtype[Any]) -> Any:
    if dtype.kind == "f":
        return float("nan")
    if dtype.kind == "b":
        return False
    return 0 if layer.nodata is None else int(layer.nodata)


def require_provenance(product: Product) -> Provenance:
    """Return the product's provenance.

    Raises:
        InvalidProductError: ``product`` is not a Product.
        MissingProvenanceError: it has none.
    """
    if not isinstance(product, Product):
        raise InvalidProductError(f"expected a Product, got {type(product).__name__}")
    if product.provenance is None:
        raise MissingProvenanceError(
            "the product has no provenance; every written product needs one "
            "(product.with_provenance(Provenance(...)))"
        )
    return product.provenance


def _replaceable_store(path: Path) -> str | None:
    """Why ``path`` is not a store :func:`write_zarr` produced, or ``None`` if it is one.

    The rule: ``zarr.json`` is a regular file holding a Zarr v3 group whose attributes carry
    ``orss_product`` with ``format == "orss.product"`` and a ``layers`` list; the only other
    entries are directories named in that list, each a real directory holding at most
    ``zarr.json`` and ``c`` (the chunks). Anything else (extra files, hidden files, symlinks)
    means someone else's data may be in there.
    """
    try:
        meta = strict_loads(
            read_untrusted(path / "zarr.json", "Zarr metadata", 1 << 24), "zarr.json"
        )
        marker = meta["attributes"]["orss_product"]
        layers = marker["layers"]
        if meta["node_type"] != "group" or marker["format"] != ZARR_FORMAT_NAME:
            return "its zarr.json is not an ORSS product group"
        if not isinstance(layers, list) or not all(isinstance(n, str) for n in layers):
            return "its zarr.json lists no ORSS layers"
        with os.scandir(path) as scan:
            for entry in scan:
                if entry.name == "zarr.json":
                    continue
                if entry.name not in layers or not entry.is_dir(follow_symlinks=False):
                    return f"it holds {entry.name!r}, which a Zarr product written by ORSS does not"
                with os.scandir(entry.path) as inner:
                    for item in inner:
                        if item.name not in ("zarr.json", "c") or item.is_symlink():
                            return f"layer {entry.name!r} holds {item.name!r}, not written by ORSS"
    except (OrssError, OSError, LookupError, TypeError):
        return "it is not a Zarr product written by ORSS (no readable ORSS marker in zarr.json)"
    return None


def write_zarr(
    product: Product,
    directory: str | os.PathLike[str],
    name: str,
    *,
    overwrite: bool = False,
    keep_dtype: bool = False,
    chunk_side: int | None = None,
) -> Path:
    """Write ``product`` as a Zarr v3 store at ``directory / name``, atomically.

    Args:
        product: must have provenance.
        directory: an existing directory; resolved once.
        name: the store's directory name (a single plain name, recommended ``*.zarr``).
        overwrite: replace an existing store (never a file or a symlink).
        keep_dtype: store float64 layers as float64; by default floats are stored as
            float32 (a finite value beyond the float32 range is an error, never ``inf``).
        chunk_side: rows and columns per chunk instead of :func:`default_chunk_shape`.

    Memory: one chunk at a time is converted and written, so extra memory is a few chunks.

    Returns:
        The store's absolute path.

    Raises:
        MissingProvenanceError, InvalidProductError, UnsafePathError, TargetExistsError,
        ProductWriteError. On any failure nothing partial remains and an existing store is
        unchanged.
    """
    provenance = require_provenance(product)
    if chunk_side is not None and (type(chunk_side) is not int or chunk_side < 1):
        raise InvalidProductError(f"chunk_side must be a positive int, got {chunk_side!r}")
    group_attrs: dict[str, Any] = {
        "georeference": None if product.georeference is None else thaw_json(product.georeference),
        "orss_product": {
            "format": ZARR_FORMAT_NAME,
            "format_version": ZARR_FORMAT_VERSION,
            "layers": list(product.names),
        },
        "provenance": provenance.to_dict(),
    }
    target = resolve_target(directory, name)  # before the commit: nothing can fail after it
    with atomic_directory(
        target.parent, name, overwrite=overwrite, replaceable=_replaceable_store
    ) as tmp:
        store = LocalStore(tmp)
        group = zarr.open_group(store=store, mode="w-", zarr_format=3, attributes=group_attrs)
        for layer in product.layers:
            dtype = _stored_dtype(layer, keep_dtype)
            if chunk_side is None:
                chunks = default_chunk_shape(layer.shape, dtype.itemsize)
            else:
                chunks = (min(chunk_side, layer.shape[0]), min(chunk_side, layer.shape[1]))
                chunks = (*chunks, *layer.shape[2:])
            array = group.create_array(
                name=layer.name,
                shape=layer.shape,
                chunks=chunks,
                dtype=dtype,
                serializer=BytesCodec(endian="little"),
                compressors=(ZstdCodec(level=ZSTD_LEVEL), Crc32cCodec()),
                filters=(),
                fill_value=_fill_value(layer, dtype),
                attributes=_layer_attrs(layer),
                dimension_names=("row", "col", "band")[: layer.data.ndim],
                config={"write_empty_chunks": True},
            )
            rows_total, cols_total = layer.shape[0], layer.shape[1]
            for rows, cols in _chunk_regions(rows_total, cols_total, chunks[0], chunks[1]):
                array[rows, cols] = _convert_block(layer.data[rows, cols], dtype, layer.name)
    return target


# ---------------------------------------------------------------------- reading


@dataclass(frozen=True, eq=False)
class ZarrLayer:
    """A layer of a Zarr product, read lazily.

    Indexing (``layer[r0:r1, c0:c1]``) reads only the chunks it touches and returns a NumPy
    array; :meth:`load` reads the whole layer into a read-only :class:`Layer`.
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

    @property
    def n_bands(self) -> int | None:
        return self.shape[2] if len(self.shape) == 3 else None

    def __getitem__(self, key: Any) -> NDArray[Any]:
        try:
            return np.asarray(self._array[key])
        except OrssError:  # pragma: no cover - zarr never raises ours
            raise
        except (IndexError, TypeError) as exc:
            raise InvalidProductError(
                f"layer {self.name!r}: invalid selection {key!r}: {exc}"
            ) from exc
        except Exception as exc:
            raise CorruptProductError(f"layer {self.name!r}: reading chunks failed: {exc}") from exc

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
    """A product opened from a Zarr store; layers are lazy (:class:`ZarrLayer`)."""

    path: Path
    layers: tuple[ZarrLayer, ...]
    provenance: Provenance
    georeference: Mapping[str, JSONValue] | None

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

    def load(self) -> Product:
        """Read every layer into memory and return a :class:`Product`."""
        return Product(
            tuple(layer.load() for layer in self.layers), self.provenance, self.georeference
        )


def _corrupt(what: str, exc: Exception) -> CorruptProductError:
    return CorruptProductError(f"{what}: {exc}")


def _walk_store(root: Path, limits: ReadLimits) -> None:
    """Refuse symlinks, special files, oversized files and too many entries anywhere."""
    count = 0
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError as exc:
            raise CorruptProductError(f"cannot list {str(current)!r}: {exc}") from exc
        for entry in entries:
            count += 1
            if count > limits.max_files:
                raise LimitExceededError(
                    f"store {str(root)!r} has more than {limits.max_files} entries"
                )
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise UnsafePathError(f"store contains a symlink: {entry.path!r}")
            if stat.S_ISDIR(info.st_mode):
                stack.append(Path(entry.path))
            elif not stat.S_ISREG(info.st_mode):
                raise UnsafePathError(f"store contains a special file: {entry.path!r}")
            elif entry.name == "zarr.json":
                if info.st_size > limits.max_metadata_bytes:
                    raise LimitExceededError(
                        f"{entry.path!r} is {info.st_size} bytes; the metadata limit is "
                        f"{limits.max_metadata_bytes}"
                    )
            elif info.st_size > limits.max_chunk_bytes:
                raise LimitExceededError(
                    f"{entry.path!r} is {info.st_size} bytes; the chunk limit is "
                    f"{limits.max_chunk_bytes}"
                )


def _read_metadata(path: Path, limits: ReadLimits) -> Mapping[str, Any]:
    # Read exactly the file's size: BufferedReader.read(n) allocates n bytes up front, so a
    # read of ``max_metadata_bytes + 1`` would allocate the whole limit for a tiny file.
    handle, size = open_untrusted(path, "Zarr metadata")
    with handle:
        if size > limits.max_metadata_bytes:
            raise LimitExceededError(
                f"Zarr metadata {str(path)!r} is {size} bytes; the limit is "
                f"{limits.max_metadata_bytes}"
            )
        data = handle.read(size + 1)
    if len(data) > size:  # grew after fstat
        raise LimitExceededError(f"Zarr metadata {str(path)!r} grew while it was being read")
    try:
        parsed = strict_loads(data, f"{str(path)!r}")
    except InvalidProductError as exc:
        raise _corrupt("invalid Zarr metadata", exc) from exc
    if not isinstance(parsed, Mapping):
        raise CorruptProductError(f"{str(path)!r} is not a JSON object")
    if parsed.get("zarr_format") != 3:
        raise UnsupportedProductError(f"{str(path)!r} is not Zarr format 3")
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


def _parse_layer(
    root: Path, name: str, rows_cols: tuple[int, int] | None, limits: ReadLimits
) -> dict[str, Any]:
    meta = _read_metadata(root / name / "zarr.json", limits)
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
    configuration = grid.get("configuration")
    if not isinstance(configuration, Mapping):
        raise CorruptProductError(f"{what}: chunk grid has no configuration")
    chunks = _int_list(configuration.get("chunk_shape"), f"{what} chunk shape")
    if len(chunks) != len(shape):
        raise CorruptProductError(f"{what}: chunk shape {chunks} does not match shape {shape}")
    if math.prod(chunks) * dtype.itemsize > limits.max_chunk_bytes:
        raise LimitExceededError(
            f"{what}: chunks of {chunks} exceed the chunk limit of {limits.max_chunk_bytes} bytes"
        )
    n_chunks = math.prod(-(-n // c) for n, c in zip(shape, chunks, strict=True))
    if n_chunks > limits.max_files:
        raise LimitExceededError(
            f"{what}: shape {shape} in chunks of {chunks} is {n_chunks} chunks, more than the "
            f"limit of {limits.max_files} files"
        )
    attributes = meta.get("attributes")
    info = attributes.get("orss_layer") if isinstance(attributes, Mapping) else None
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
        # shape with a one-element stand-in, before any data is read.
        stand_in = np.zeros((1,) * len(shape), dtype=dtype)
        stand_in = np.broadcast_to(stand_in, shape)
        Layer(
            name,
            stand_in,
            info["kind"],
            info["unit"],
            bands,
            nodata,
            info["description"],
            copy=False,
        )
    except InvalidProductError as exc:
        raise _corrupt(f"invalid metadata for {what}", exc) from exc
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
    }


def read_zarr(
    path: str | os.PathLike[str], *, limits: ReadLimits = DEFAULT_READ_LIMITS
) -> ZarrProduct:
    """Open a product store written by :func:`write_zarr`, as untrusted input.

    Nothing is allocated for layer data until a layer is indexed or loaded.

    Raises:
        ProductNotFoundError: no such store.
        UnsafePathError: a symlink or special file in or at the store.
        LimitExceededError: declared sizes or file counts beyond ``limits``.
        CorruptProductError: malformed metadata, inconsistent layers, missing chunks.
        UnsupportedProductError: a newer format version or unsupported data type or grid.
    """
    if not isinstance(limits, ReadLimits):
        raise InvalidProductError("limits must be a ReadLimits")
    root = untrusted_directory(path, "Zarr store")
    _walk_store(root, limits)
    if not (root / "zarr.json").exists() and any(
        (root / marker).exists() for marker in (".zgroup", ".zarray", ".zmetadata")
    ):
        raise UnsupportedProductError(
            f"{str(root)!r} is a Zarr v2 store; only Zarr format 3 products are supported"
        )
    meta = _read_metadata(root / "zarr.json", limits)
    if meta.get("node_type") != "group":
        raise CorruptProductError(f"{str(root)!r} is not a Zarr group")
    attributes = meta.get("attributes")
    if not isinstance(attributes, Mapping) or set(attributes) != _GROUP_ATTR_KEYS:
        raise CorruptProductError(
            f"{str(root)!r} is not an ORSS product: group attributes must be exactly "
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
    except UnsupportedProductError:
        raise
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
        layer_info = _parse_layer(root, layer_name, rows_cols, limits)
        rows_cols = layer_info["shape"][:2]
        parsed.append(layer_info)

    try:
        group = zarr.open_group(store=LocalStore(root, read_only=True), mode="r")
    except Exception as exc:
        raise _corrupt(f"cannot open {str(root)!r} as a Zarr group", exc) from exc
    layers = []
    for layer_info in parsed:
        layer_name = layer_info["name"]
        try:
            array = group[layer_name]
            if not isinstance(array, zarr.Array):
                raise CorruptProductError(f"layer {layer_name!r} is not an array")
            initialised = array.nchunks_initialized
            total = array.nchunks
        except CorruptProductError:
            raise
        except Exception as exc:
            raise _corrupt(f"cannot open layer {layer_name!r}", exc) from exc
        if tuple(array.shape) != layer_info["shape"] or array.dtype != layer_info["dtype"]:
            raise CorruptProductError(f"layer {layer_name!r} changed while it was being opened")
        if initialised != total:
            raise CorruptProductError(
                f"layer {layer_name!r}: {total - initialised} of {total} chunks are missing"
            )
        layers.append(ZarrLayer(**layer_info, _array=array))
    frozen: Mapping[str, JSONValue] | None = None
    if georeference is not None:
        try:
            value = freeze_json(georeference, "georeference")
        except InvalidProductError as exc:
            raise _corrupt("invalid georeference", exc) from exc
        assert isinstance(value, Mapping)  # noqa: S101 - checked above
        frozen = value
    return ZarrProduct(root, tuple(layers), provenance, frozen)
