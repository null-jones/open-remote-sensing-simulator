"""ENVI raw binary with a text header, for one 3-D layer at a time.

:func:`write_envi` writes a bundle directory ``directory / name`` (atomically) holding::

    <layer>.img              raw samples, no header bytes
    <layer>.hdr              ENVI text header
    <layer>.provenance.json  canonical provenance JSON (the header points to it by name and
                             SHA-256)

The header has ``samples`` (columns), ``lines`` (rows), ``bands``, ``header offset = 0``,
``file type = ENVI Standard``, ``data type``, ``interleave`` (bsq, bil or bip), ``byte order``
(0 little-endian, 1 big-endian), ``wavelength units = Nanometers``, ``wavelength``, ``fwhm``
and ``band names`` (when the layer has them), ``data ignore value`` (``nan`` for floats with
missing values), ``data units``, a ``description`` naming the provenance file,
and ``orss ...`` keys carrying the layer's name, kind, unit, nodata, the provenance
pointer and the SHA-256 of the data file (``orss data sha256``, verified on a read into
memory). Data types: 1 uint8, 2 int16, 3 int32, 4 float32, 5 float64, 12 uint16.

:func:`read_envi` reads such bundles and third-party ENVI files. It treats every file as
untrusted: the header is read with a size limit and parsed strictly, declared dimensions are
checked against :class:`~orss.io.limits.ReadLimits`, and the data file's size must equal
``header offset + lines x samples x bands x item size`` before anything is mapped or
allocated. Files are looked up only in the header's directory, never through symlinks.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
from numpy.typing import NDArray

from orss import _os
from orss.errors import (
    CorruptProductError,
    InvalidProductError,
    LimitExceededError,
    MissingDataError,
    OrssError,
    ProductAccessError,
    ProductNotFoundError,
    StoreChangedError,
    TruncatedDataError,
    UnsupportedProductError,
)
from orss.io._blocks import aligned_rows
from orss.io._fs import (
    atomic_directory,
    check_file_name,
    check_path_arg,
    open_untrusted,
    read_untrusted,
    resolve_target,
    untrusted_directory,
)
from orss.io.limits import (
    DEFAULT_READ_LIMITS,
    ReadLimits,
    check_layer_size,
    check_writable_layer,
    metadata_problems,
)
from orss.io.product import (
    LAYER_NAME_PATTERN,
    BandTable,
    Layer,
    LayerKind,
    LayerSource,
    Product,
    ProductSource,
    check_layer_name,
    check_layer_source,
    read_block_checked,
    require_provenance,
)
from orss.io.provenance import Provenance

__all__ = [
    "ENVI_DATA_TYPES",
    "ENVI_FORMAT_VERSION",
    "WRITE_BLOCK_BYTES",
    "ByteOrder",
    "EnviHeader",
    "Interleave",
    "parse_envi_header",
    "read_envi",
    "write_envi",
]

type Interleave = Literal["bsq", "bil", "bip"]
type ByteOrder = Literal["little", "big"]

ENVI_DATA_TYPES: Mapping[int, np.dtype[Any]] = {
    1: np.dtype(np.uint8),
    2: np.dtype(np.int16),
    3: np.dtype(np.int32),
    4: np.dtype(np.float32),
    5: np.dtype(np.float64),
    12: np.dtype(np.uint16),
}
"""Supported ENVI ``data type`` codes and their NumPy dtypes."""

_CODE_BY_NAME = {dtype.name: code for code, dtype in ENVI_DATA_TYPES.items()}
_NATIVE_GSD_FIELD = "orss band native gsd m"
ENVI_FORMAT_VERSION = 1
WRITE_BLOCK_BYTES = 16 * 2**20
"""The writer reads, converts and writes blocks of at most this many bytes (in the layer's
dtype); one row is the smallest block of ``bil`` and ``bip`` unless a row is larger, then a
piece of a row."""

DATA_SUFFIX = ".img"
HEADER_SUFFIX = ".hdr"
PROVENANCE_SUFFIX = ".provenance.json"
_MAX_HEADER_OFFSET = 2**30
_VALUES_PER_LINE = 8
_INTERLEAVES = ("bsq", "bil", "bip")
_WAVELENGTH_SCALE = {
    "nanometers": 1.0,
    "nanometer": 1.0,
    "nm": 1.0,
    "micrometers": 1000.0,
    "micrometer": 1000.0,
    "microns": 1000.0,
    "micron": 1000.0,
    "um": 1000.0,
}
_INT_PATTERN = re.compile(r"[0-9]{1,15}")
_LONG_INT_PATTERN = re.compile(r"[0-9]{16,}")
_THIRD_PARTY_DATA_SUFFIXES = ("", ".img", ".dat", ".raw", ".bin")
_MAX_BUNDLE_ENTRIES = 8
_MAX_HIDDEN_ENTRIES = 32
_INT_TEXT = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]{1,3})?")
_FLOAT_TEXT = _INT_TEXT


# ---------------------------------------------------------------------- writing


def _map_fields(georeference: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``map info`` and ``coordinate system string`` of a georeference with a map transform
    that has no rotation; empty otherwise (ENVI's rotation is read differently by different
    programs)."""
    block = georeference.get("map")
    if not isinstance(block, Mapping) or block.get("transform") is None:
        return []
    x0, a, b, y0, d, e = (float(v) for v in block["transform"])
    if b != 0.0 or d != 0.0 or a <= 0.0 or e >= 0.0:
        return []
    crs = block["crs"]
    tied = f"1, 1, {x0!r}, {y0!r}, {a!r}, {-e!r}"
    epsg = crs.get("epsg")
    if epsg is None:
        info = f"{{Transverse Mercator, {tied}, WGS-84, units=Meters}}"
    else:
        hemisphere = "South" if int(epsg) >= 32700 else "North"
        info = f"{{UTM, {tied}, {int(epsg) % 100}, {hemisphere}, WGS-84, units=Meters}}"
    return [("map info", info), ("coordinate system string", f"{{{crs['wkt']}}}")]


def _format_list(values: list[str]) -> str:
    lines = [
        ", ".join(values[i : i + _VALUES_PER_LINE]) for i in range(0, len(values), _VALUES_PER_LINE)
    ]
    return "{\n  " + ",\n  ".join(lines) + "}"


def _header_text(
    layer: LayerSource,
    *,
    code: int,
    interleave: Interleave,
    byte_order: ByteOrder,
    provenance_file: str,
    provenance_sha256: str,
    data_sha256: str,
) -> str:
    rows, cols, bands = layer.shape
    fields: list[tuple[str, str]] = [
        (
            "description",
            "{ORSS product layer "
            f"{layer.name} (kind {layer.kind.value}, unit {layer.unit}). "
            f"Provenance: {provenance_file}}}",
        ),
        ("samples", str(cols)),
        ("lines", str(rows)),
        ("bands", str(bands)),
        ("header offset", "0"),
        ("file type", "ENVI Standard"),
        ("data type", str(code)),
        ("interleave", interleave),
        ("byte order", "0" if byte_order == "little" else "1"),
    ]
    if layer.bands is not None:
        fields.append(("wavelength units", "Nanometers"))
        fields.append(("wavelength", _format_list([repr(v) for v in layer.bands.centre_nm])))
        if layer.bands.fwhm_nm is not None:
            fields.append(("fwhm", _format_list([repr(v) for v in layer.bands.fwhm_nm])))
        if layer.bands.names is not None:
            fields.append(("band names", _format_list(list(layer.bands.names))))
        if layer.bands.native_gsd_m is not None:
            native = [repr(v) for v in layer.bands.native_gsd_m]
            fields.append((_NATIVE_GSD_FIELD, _format_list(native)))
    if isinstance(layer.nodata, int):
        fields.append(("data ignore value", str(layer.nodata)))
    elif isinstance(layer.nodata, float):
        fields.append(("data ignore value", "nan"))
    if layer.unit.isascii() and not set(layer.unit) & set("{}\r\n"):
        fields.append(("data units", f"{{{layer.unit}}}"))
    fields += [
        ("orss format version", str(ENVI_FORMAT_VERSION)),
        ("orss layer name", layer.name),
        ("orss layer kind", layer.kind.value),
        ("orss layer unit", layer.unit),
    ]
    if layer.description:
        fields.append(("orss layer description", layer.description))
    if layer.nodata is not None:
        fields.append(
            ("orss nodata", "nan" if isinstance(layer.nodata, float) else str(layer.nodata))
        )
    fields += [
        ("orss provenance file", provenance_file),
        ("orss provenance sha256", provenance_sha256),
        ("orss data sha256", data_sha256),
    ]
    return "ENVI\n" + "".join(f"{key} = {value}\n" for key, value in fields)


def _aligned_rows(layer: LayerSource, row_bytes: int, budget: int) -> int:
    """Rows per block (:func:`orss.io._blocks.aligned_rows`, shared with the quick-look): as
    many as fit in ``budget``, rounded down to whole chunk rows when the source has chunks."""
    chunks = getattr(layer, "chunks", None)
    rows = aligned_rows(int(chunks[0]) if chunks else None, row_bytes, budget)
    assert rows is not None  # noqa: S101 - allow_unaligned=True always returns a count
    return rows


def _write_data(
    handle: BinaryIO, layer: LayerSource, dtype: np.dtype[Any], interleave: Interleave
) -> tuple[str, int]:
    """Write the samples in file order; return the SHA-256 (hex) and the number of bytes written.

    Every piece is written strictly sequentially, so the digest is computed from the bytes
    already in hand: no second pass over the file and no second copy in memory. Blocks are at
    most :data:`WRITE_BLOCK_BYTES` (in the layer's dtype), unless that is below one sample.
    Every block the source returns is checked against the requested shape and the layer's
    declared dtype (:func:`~orss.io.product.read_block_checked`).
    Source reads (``layer.read_block``): ``bil`` and ``bip`` read each source row exactly once
    (a row larger than the budget is read in column pieces, still once per piece; ``bil`` then
    once per band as well); ``bsq`` needs band after band, so it reads each band's blocks
    separately: every source row is read ``bands`` times, each read holding one band only.
    """
    rows, cols, bands = layer.shape
    itemsize = dtype.itemsize
    budget = WRITE_BLOCK_BYTES
    digest = hashlib.sha256()
    written = 0

    def emit(chunk: NDArray[Any]) -> None:
        nonlocal written
        raw = np.ascontiguousarray(chunk, dtype=dtype)
        digest.update(raw.data)
        handle.write(raw.data)
        written += raw.nbytes

    def span(start: int, step: int, stop: int) -> slice:
        return slice(start, min(start + step, stop))

    every_band = slice(0, bands)
    if interleave == "bsq":
        band_rows = _aligned_rows(layer, cols * itemsize, budget)
        for band in range(bands):
            for r0 in range(0, rows, band_rows):
                block = read_block_checked(
                    layer, span(r0, band_rows, rows), slice(0, cols), span(band, 1, bands)
                )
                emit(block[:, :, 0])
    elif cols * bands * itemsize <= budget:
        block_rows = _aligned_rows(layer, cols * bands * itemsize, budget)
        for r0 in range(0, rows, block_rows):
            block = read_block_checked(
                layer, span(r0, block_rows, rows), slice(0, cols), every_band
            )
            emit(block if interleave == "bip" else block.transpose(0, 2, 1))
    elif interleave == "bip":  # a single row exceeds the budget: write it in column pieces
        per_piece = max(1, budget // (bands * itemsize))
        for r in range(rows):
            for c0 in range(0, cols, per_piece):
                piece = read_block_checked(
                    layer, span(r, 1, rows), span(c0, per_piece, cols), every_band
                )
                emit(piece[0])
    else:
        per_piece = max(1, budget // itemsize)
        for r in range(rows):
            for band in range(bands):
                for c0 in range(0, cols, per_piece):
                    piece = read_block_checked(
                        layer, span(r, 1, rows), span(c0, per_piece, cols), span(band, 1, bands)
                    )
                    emit(piece[0, :, 0])
    return digest.hexdigest(), written


def write_envi(
    product: ProductSource,
    layer: str,
    directory: str | os.PathLike[str],
    name: str,
    *,
    interleave: Interleave = "bsq",
    byte_order: ByteOrder = "little",
    overwrite: bool = False,
    drop_georeference: bool = False,
) -> Path:
    """Write one 3-D layer of ``product`` as an ENVI bundle directory ``directory / name``.

    The layer's dtype is written unchanged (it must be uint8, int16, uint16, int32, float32
    or float64). The layer may be in memory or lazy (a :class:`~orss.io.ZarrProduct`'s): it is
    read in blocks of at most :data:`WRITE_BLOCK_BYTES`, so memory stays bounded by a small
    multiple of that for any cube size, and the data file's SHA-256 is computed while it is
    written (no second pass). With ``bil`` and ``bip`` each source row is read once. ``bsq``
    stores band after band, so it extracts one band at a time: a lazy source is read once
    **per band** (each read decodes the chunks that hold that band, so the decoding work is
    ``bands`` times that of ``bil``/``bip``), and an in-memory source is sliced ``bands``
    times.

    A map transform without rotation is written as ``map info`` and ``coordinate system
    string``.

    What ENVI cannot carry is never dropped silently: only the one named layer is written
    (the product's other layers are not), a georeference without such a transform is
    refused unless ``drop_georeference=True``, and layers ENVI cannot hold (2-D, bool or a
    dtype other than the six above, a non-ASCII description) are refused. See the table in
    ``docs/guides/products.md``.

    Args:
        product: must have provenance.
        layer: name of a 3-D layer.
        directory: an existing directory; resolved once.
        name: the bundle directory name (single plain name, for example ``"radiance.envi"``).
        interleave: ``"bsq"`` (default), ``"bil"`` or ``"bip"``.
        byte_order: ``"little"`` (default) or ``"big"``.
        overwrite: replace an existing bundle (never a file or a symlink).
        drop_georeference: write no map position, whatever the product has.

    Returns:
        The bundle's absolute path; the header is ``<path>/<layer>.hdr``.

    As :func:`~orss.io.write_zarr`, a layer the reader would refuse (metadata, or sizes beyond
    the default :class:`~orss.io.ReadLimits`) is refused first, naming the limit; every block a
    source returns is checked against the requested shape and the layer's declared dtype (never
    converted); and the bytes written are checked against ``lines x samples x bands x item size``
    before the commit.

    Raises:
        MissingProvenanceError, InvalidProductError (including a georeference that would be
        dropped, a layer ENVI cannot hold, a source that lies about its shape or dtype, and a
        bad ``directory``), UnsafePathError, TargetExistsError, UnreplaceableTargetError,
        ProductWriteError. Any :class:`~orss.errors.ProductReadError` that reading a lazy layer
        raises is passed on. On failure nothing partial remains and an existing bundle is
        unchanged.
    """
    directory = check_path_arg(directory, "directory")
    provenance = require_provenance(product)
    if layer not in product:
        raise InvalidProductError(f"no layer {layer!r}; layers are {list(product.names)}")
    selected = product[layer]
    if len(selected.shape) != 3:
        raise InvalidProductError(
            f"ENVI needs a 3-D layer (rows, cols, bands); {layer!r} has shape {selected.shape}"
        )
    code = _CODE_BY_NAME.get(selected.dtype.name)
    if code is None:
        raise InvalidProductError(
            f"layer {layer!r} has dtype {selected.dtype.name}, which ENVI cannot store here; "
            f"supported: {sorted(_CODE_BY_NAME)}"
        )
    check_layer_source(selected)  # the metadata rules the reader applies
    check_writable_layer(layer, tuple(selected.shape), selected.dtype.itemsize)
    placed: list[tuple[str, str]] = []
    if product.georeference is not None and not drop_georeference:
        placed = _map_fields(product.georeference)
        if not placed:
            raise InvalidProductError(
                "the product has a georeference that an ENVI header cannot carry (only a map "
                "transform without rotation can be written); pass drop_georeference=True to write "
                "the layer without it, or write a Zarr or GeoTIFF file to keep it"
            )
    if interleave not in _INTERLEAVES:
        raise InvalidProductError(f"interleave must be one of {_INTERLEAVES}, got {interleave!r}")
    if byte_order not in ("little", "big"):
        raise InvalidProductError(f"byte_order must be 'little' or 'big', got {byte_order!r}")
    file_dtype = selected.dtype.newbyteorder("<" if byte_order == "little" else ">")
    provenance_bytes = provenance.to_json_bytes()
    provenance_file = selected.name + PROVENANCE_SUFFIX
    for problem in metadata_problems({provenance_file: len(provenance_bytes)}):
        raise InvalidProductError(problem.message)

    provenance_sha256 = hashlib.sha256(provenance_bytes).hexdigest()

    def header_bytes_for(data_sha256: str) -> bytes:
        text = _header_text(
            selected,
            code=code,
            interleave=interleave,
            byte_order=byte_order,
            provenance_file=provenance_file,
            provenance_sha256=provenance_sha256,
            data_sha256=data_sha256,
        ) + "".join(f"{key} = {value}\n" for key, value in placed)
        return text.encode("ascii")

    if selected.description != selected.description.strip():
        raise InvalidProductError(
            f"layer {layer!r}: description has leading or trailing spaces, which an ENVI header "
            "cannot keep; remove them"
        )
    try:
        header_bytes_for("0" * 64)  # the header's only free text is validated before the commit
    except UnicodeEncodeError as exc:
        raise InvalidProductError(
            f"layer {layer!r}: the description must be ASCII to be written to an ENVI header "
            f"({exc.reason} at position {exc.start})"
        ) from exc
    target = resolve_target(directory, name)  # before the commit: nothing can fail after it
    expected_bytes = math.prod(selected.shape) * selected.dtype.itemsize
    with atomic_directory(
        target.parent, name, overwrite=overwrite, replaceable=_replaceable_bundle
    ) as tmp:
        with (tmp / (selected.name + DATA_SUFFIX)).open("xb") as handle:
            data_sha256, written = _write_data(handle, selected, file_dtype, interleave)
            on_disk = handle.tell()
        if written != expected_bytes or on_disk != expected_bytes:
            raise InvalidProductError(
                f"layer {layer!r}: {written} bytes were written ({on_disk} in the file) but its "
                f"header declares {expected_bytes} (lines x samples x bands x item size); the "
                "source did not deliver the layer it declares"
            )
        (tmp / provenance_file).write_bytes(provenance_bytes)
        (tmp / (selected.name + HEADER_SUFFIX)).write_bytes(header_bytes_for(data_sha256))
    return target


def _replaceable_bundle(path: Path) -> str | None:
    """Why ``path`` is not a bundle this writer produced, or ``None`` if it is one.

    The rule: exactly three entries, all regular files (no symlinks), named
    ``<layer>.img``, ``<layer>.hdr`` and ``<layer>.provenance.json`` for one valid layer name,
    where the header parses and carries ``orss layer name = <layer>``, an
    ``orss format version`` and ``orss provenance file = <layer>.provenance.json``.
    """
    names: list[str] = []
    try:
        with os.scandir(path) as scan:
            for entry in scan:
                names.append(entry.name)
                if len(names) > 3:
                    return "it holds more than the three files an ENVI bundle has"
                if not entry.is_file(follow_symlinks=False):
                    return f"{entry.name!r} is not a regular file"
        stems = {n.split(".", 1)[0] for n in names}
        if len(stems) != 1 or not LAYER_NAME_PATTERN.fullmatch(stem := stems.pop()):
            return "its entries are not <layer>.img, <layer>.hdr and <layer>.provenance.json"
        expected = {stem + DATA_SUFFIX, stem + HEADER_SUFFIX, stem + PROVENANCE_SUFFIX}
        if set(names) != expected:
            return "its entries are not <layer>.img, <layer>.hdr and <layer>.provenance.json"
        header = parse_envi_header(
            read_untrusted(
                path / (stem + HEADER_SUFFIX), "ENVI header", DEFAULT_READ_LIMITS.max_header_bytes
            )
        )
    except (OrssError, OSError):
        return "it holds no readable ENVI header written by ORSS"
    fields = header.fields
    if (
        fields.get("orss layer name") != stem
        or "orss format version" not in fields
        or fields.get("orss provenance file") != stem + PROVENANCE_SUFFIX
    ):
        return "its header was not written by ORSS for this layer"
    try:  # what the reader refuses is never replaced (a memory map: no data is read or hashed)
        read_envi(path, mmap=True)
    except OrssError as exc:
        return f"it does not read as an ORSS ENVI bundle ({type(exc).__name__}: {exc})"
    return None


# ---------------------------------------------------------------------- header parsing


@dataclass(frozen=True, slots=True)
class EnviHeader:
    """A parsed and validated ENVI header (dimensions not yet checked against limits)."""

    samples: int
    lines: int
    bands: int
    header_offset: int
    dtype: np.dtype[Any]
    """Including the file's byte order."""
    interleave: Interleave
    fields: Mapping[str, str | tuple[str, ...]]
    """Every field, keys lowercased with single spaces; brace lists split on commas."""


def _split_fields(text: str) -> dict[str, str | tuple[str, ...]]:
    lines = text.splitlines()
    if not lines or not lines[0].strip().startswith("ENVI"):
        raise CorruptProductError("not an ENVI header: the first line must start with 'ENVI'")
    fields: dict[str, str | tuple[str, ...]] = {}
    index = 1
    while index < len(lines):
        line = lines[index]
        index += 1
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            raise CorruptProductError(f"ENVI header line {index}: expected 'key = value'")
        key = " ".join(key.split()).lower()
        if not key:
            raise CorruptProductError(f"ENVI header line {index}: empty key")
        value = value.strip()
        if value.startswith("{"):
            # Collect lines up to the one holding '}', looking at each line once (linear time).
            parts = [value[1:]]
            while "}" not in parts[-1]:
                if index >= len(lines):
                    raise CorruptProductError(f"ENVI header field {key!r}: unterminated '{{'")
                parts.append(lines[index])
                index += 1
            body = "\n".join(parts)
            inner, _close, rest = body.partition("}")
            if rest.strip() or "{" in inner:
                raise CorruptProductError(f"ENVI header field {key!r}: malformed braces")
            parsed: str | tuple[str, ...]
            if key == "description":
                parsed = inner.strip()
            else:
                parsed = tuple(item.strip() for item in inner.split(","))
                if parsed == ("",):
                    parsed = ()
        else:
            parsed = value
        if key in fields:
            raise CorruptProductError(f"ENVI header field {key!r} appears twice")
        fields[key] = parsed
    return fields


def _scalar(fields: Mapping[str, str | tuple[str, ...]], key: str) -> str | None:
    value = fields.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise CorruptProductError(f"ENVI header field {key!r} must be a single value")
    return value


def _int_field(
    fields: Mapping[str, str | tuple[str, ...]], key: str, *, default: int | None = None
) -> int:
    value = _scalar(fields, key)
    if value is None:
        if default is None:
            raise CorruptProductError(f"ENVI header is missing the required field {key!r}")
        return default
    if _LONG_INT_PATTERN.fullmatch(value) and not _INT_PATTERN.fullmatch(value):
        raise LimitExceededError(
            f"ENVI header field {key!r} is a number with {len(value)} digits, far beyond any limit"
        )
    if not _INT_PATTERN.fullmatch(value):
        raise CorruptProductError(
            f"ENVI header field {key!r} must be a non-negative integer, got {value[:40]!r}"
        )
    return int(value)


def parse_envi_header(data: bytes) -> EnviHeader:
    """Parse ENVI header bytes strictly.

    Rules: UTF-8 text (ASCII in practice; a leading byte-order mark is dropped) without NUL;
    first line starts with ``ENVI``; every
    other non-blank, non-comment (``;``) line is ``key = value``, where a value starting with
    ``{`` continues to the matching ``}`` (no nesting); keys are case-insensitive and may not
    repeat. Required: ``samples``, ``lines``, ``bands`` (each >= 1), ``data type`` (a
    supported code), ``interleave``, ``byte order`` (0 or 1). ``header offset`` defaults to 0.

    Raises:
        CorruptProductError: malformed text or fields.
        UnsupportedProductError: an unsupported data type or interleave.
    """
    try:
        text = data.decode("utf-8-sig")  # a leading byte-order mark is allowed and dropped
    except UnicodeDecodeError as exc:
        raise CorruptProductError(f"ENVI header is not UTF-8 text: {exc}") from exc
    if "\x00" in text:
        raise CorruptProductError("ENVI header contains NUL characters (binary data?)")
    fields = _split_fields(text)
    samples = _int_field(fields, "samples")
    lines = _int_field(fields, "lines")
    bands = _int_field(fields, "bands")
    if min(samples, lines, bands) < 1:
        raise CorruptProductError(
            f"ENVI header declares {lines} lines, {samples} samples, {bands} bands; "
            "each must be >= 1"
        )
    offset = _int_field(fields, "header offset", default=0)
    if offset > _MAX_HEADER_OFFSET:
        raise CorruptProductError(f"ENVI header offset {offset} is implausibly large")
    code = _int_field(fields, "data type")
    if code not in ENVI_DATA_TYPES:
        raise UnsupportedProductError(
            f"ENVI data type {code} is not supported; supported codes: {sorted(ENVI_DATA_TYPES)}"
        )
    interleave = (_scalar(fields, "interleave") or "").strip().lower()
    if interleave not in _INTERLEAVES:
        raise UnsupportedProductError(
            f"ENVI interleave must be bsq, bil or bip, got {fields.get('interleave')!r}"
        )
    order = _scalar(fields, "byte order")
    if order not in ("0", "1"):
        raise CorruptProductError(f"ENVI byte order must be 0 or 1, got {order!r}")
    dtype = ENVI_DATA_TYPES[code].newbyteorder("<" if order == "0" else ">")
    il: Interleave = "bsq" if interleave == "bsq" else "bil" if interleave == "bil" else "bip"
    return EnviHeader(samples, lines, bands, offset, dtype, il, fields)


# ---------------------------------------------------------------------- reading


def _float_list(
    fields: Mapping[str, str | tuple[str, ...]], key: str, bands: int, scale: float
) -> tuple[float, ...] | None:
    value = fields.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        value = (value,)
    if len(value) != bands:
        raise CorruptProductError(f"ENVI field {key!r} has {len(value)} values for {bands} bands")
    try:
        numbers = tuple(float(v) * scale for v in value)
    except ValueError as exc:
        raise CorruptProductError(f"ENVI field {key!r} holds a value that is not a number") from exc
    if not all(math.isfinite(v) and v > 0.0 for v in numbers):
        raise CorruptProductError(f"ENVI field {key!r} values must be finite and positive")
    return numbers


def _band_table(header: EnviHeader) -> BandTable | None:
    fields = header.fields
    if "wavelength" not in fields:
        return None
    units = (_scalar(fields, "wavelength units") or "nanometers").strip().lower()
    if units == "unknown":
        return None  # no unit stated: never guess nanometres; the layer has no band table
    scale = _WAVELENGTH_SCALE.get(units)
    if scale is None:
        raise UnsupportedProductError(
            f"ENVI wavelength units {units!r} are not supported; use Nanometers or Micrometers"
        )
    centres = _float_list(fields, "wavelength", header.bands, scale)
    fwhm = _float_list(fields, "fwhm", header.bands, scale)
    names_value = fields.get("band names")
    names: tuple[str, ...] | None = None
    if names_value is not None:
        names = (names_value,) if isinstance(names_value, str) else names_value
    assert centres is not None  # noqa: S101 - "wavelength" is present
    try:
        native = _float_list(fields, _NATIVE_GSD_FIELD, header.bands, 1.0)
        return BandTable(centres, fwhm, names, native)
    except InvalidProductError as exc:
        raise CorruptProductError(f"ENVI band metadata: {exc}") from exc


def _find_header(path: Path) -> Path:
    if not path.is_dir():
        return path
    directory = untrusted_directory(path, "ENVI bundle")
    entries: list[str] = []
    hidden = 0
    with os.scandir(directory) as scan:
        for entry in scan:
            if entry.name.startswith("."):
                # Hidden entries (.DS_Store, ._name from copies made on macOS) are not part of
                # the bundle and are never opened; they are ignored, within a bound.
                hidden += 1
                if hidden > _MAX_HIDDEN_ENTRIES:
                    raise UnsupportedProductError(
                        f"{_os.shown(path)} holds more than {_MAX_HIDDEN_ENTRIES} hidden entries; "
                        "pass the .hdr file itself to read one"
                    )
                continue
            entries.append(entry.name)
            if len(entries) > _MAX_BUNDLE_ENTRIES:
                raise UnsupportedProductError(
                    f"{_os.shown(path)} is not a single ENVI bundle: it holds more than "
                    f"{_MAX_BUNDLE_ENTRIES} entries; pass the .hdr file itself to read one"
                )
    headers = sorted(n for n in entries if n.endswith(HEADER_SUFFIX))
    if not headers and "zarr.json" in entries:
        raise UnsupportedProductError(
            f"{_os.shown(path)} is a Zarr store, not an ENVI bundle; read it with read_zarr"
        )
    if len(headers) != 1:
        raise ProductNotFoundError(
            f"ENVI bundle {_os.shown(path)} must hold exactly one .hdr file, found {len(headers)}"
        )
    stem = headers[0].removesuffix(HEADER_SUFFIX)
    allowed = {
        headers[0],
        stem + PROVENANCE_SUFFIX,
        *(stem + s for s in _THIRD_PARTY_DATA_SUFFIXES),
    }
    extra = sorted(set(entries) - allowed)
    if extra:
        raise CorruptProductError(
            f"{_os.shown(path)} is not a single ENVI bundle: besides {headers[0]!r} and its data "
            f"and provenance files it holds {extra[:5]}; remove them, or pass the .hdr file "
            "itself to read one"
        )
    return directory / headers[0]


def _data_path(header_path: Path, is_orss: bool) -> Path:
    stem = (
        header_path.name[: -len(HEADER_SUFFIX)]
        if header_path.name.endswith(HEADER_SUFFIX)
        else header_path.name
    )
    directory = header_path.parent
    suffixes = (DATA_SUFFIX,) if is_orss else _THIRD_PARTY_DATA_SUFFIXES
    for suffix in suffixes:
        candidate = directory / (stem + suffix)
        if candidate != header_path and os.path.lexists(candidate):
            return candidate
    raise MissingDataError(
        f"no ENVI data file for {_os.shown(header_path)} (tried suffixes {list(suffixes)}): the "
        "bundle is incomplete"
    )


def _read_provenance(
    header_path: Path,
    fields: Mapping[str, str | tuple[str, ...]],
    limits: ReadLimits,
    *,
    ignore_unbound: bool,
) -> Provenance | None:
    name = _scalar(fields, "orss provenance file")
    expected = _scalar(fields, "orss provenance sha256")
    if name is None:
        sidecar = header_path.name.removesuffix(HEADER_SUFFIX) + PROVENANCE_SUFFIX
        if os.path.lexists(header_path.parent / sidecar) and not ignore_unbound:
            raise CorruptProductError(
                f"{sidecar!r} sits next to {header_path.name!r}, but the header does not name "
                "it with an 'orss provenance file' and 'orss provenance sha256' line, so the "
                "file is not bound to this header and cannot be trusted. Pass "
                "ignore_unbound_provenance=True to read the data without provenance"
            )
        return None
    check_file_name(name)  # UnsafePathError on traversal, separators or hidden names
    if expected is None:
        if ignore_unbound:
            return None
        raise CorruptProductError(
            f"the header names provenance file {name!r} but has no 'orss provenance sha256' "
            "line, so the sidecar is not bound to the header and cannot be trusted. Pass "
            "ignore_unbound_provenance=True to read the data without provenance"
        )
    if not os.path.lexists(header_path.parent / name):
        raise CorruptProductError(
            f"the header names provenance file {name!r}, which is missing from "
            f"{_os.shown(header_path.parent)}: the bundle is incomplete"
        )
    data = read_untrusted(header_path.parent / name, "provenance file", limits.max_metadata_bytes)
    if hashlib.sha256(data).hexdigest() != expected.strip().lower():
        raise CorruptProductError(
            f"provenance file {name!r} does not match the SHA-256 recorded in the header"
        )
    try:
        return Provenance.from_json(data)
    except InvalidProductError as exc:
        raise CorruptProductError(f"provenance file {name!r}: {exc}") from exc


def _check_format_version(fields: Mapping[str, str | tuple[str, ...]]) -> None:
    """An ORSS header's ``orss format version`` must be an integer this reader understands."""
    text = _scalar(fields, "orss format version")
    if text is None:
        return
    if not _INT_PATTERN.fullmatch(text.strip()) or int(text) < 1:
        raise CorruptProductError(
            "ENVI header 'orss format version' must be a positive integer, "
            f"got {text.strip()[:40]!r}"
        )
    if int(text) > ENVI_FORMAT_VERSION:
        raise UnsupportedProductError(
            f"ENVI bundle format version {int(text)} is newer than the supported "
            f"{ENVI_FORMAT_VERSION}"
        )


_SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}")


def _is_orss_header(fields: Mapping[str, str | tuple[str, ...]]) -> bool:
    """Whether the header carries any ``orss ...`` line (it was written by ORSS)."""
    return any(key.startswith("orss ") for key in fields)


def _expected_data_digest(fields: Mapping[str, str | tuple[str, ...]]) -> str | None:
    """The data file's SHA-256 recorded by ORSS (lower case); ``None`` for a third-party header
    (no ``orss`` line at all).

    An ORSS-written header (one with any ``orss ...`` line) must carry ``orss data sha256``:
    without it a data file could be exchanged under the original provenance by deleting one
    line, so such a header is refused. Every ORSS bundle written by this module has the line,
    whatever ``orss format version`` it states.
    """
    text = _scalar(fields, "orss data sha256")
    if text is None:
        if _is_orss_header(fields):
            raise CorruptProductError(
                "the header has 'orss' lines but no 'orss data sha256' line, so its data file "
                "is not bound to it (the line was removed, or the bundle was not written by "
                "write_envi). Re-write the bundle, or delete every 'orss ...' line to read the "
                "file as a third-party ENVI file without ORSS metadata"
            )
        return None
    if not _SHA256_HEX.fullmatch(text.strip()):
        raise CorruptProductError(
            "ENVI header 'orss data sha256' must be 64 hexadecimal digits, "
            f"got {text.strip()[:80]!r}"
        )
    return text.strip().lower()


def _integer_nodata(text: str, what: str) -> int:
    """An integer written as an integer, or as a float with no fractional part (``0.0``)."""
    text = text.strip()
    if not _INT_TEXT.fullmatch(text):
        raise CorruptProductError(f"ENVI {what} {text[:40]!r} is not an integer")
    value = Decimal(text)
    if value != value.to_integral_value():
        raise CorruptProductError(
            f"ENVI {what} {text[:40]!r} has a fractional part; an integer layer's nodata must "
            "be a whole number"
        )
    if value.adjusted() > 40:
        raise CorruptProductError(f"ENVI {what} {text[:40]!r} is out of range for any data type")
    return int(value)


def _float_ignore_value(text: str) -> float:
    text = text.strip()
    if text.lower() == "nan":
        return math.nan
    if not _FLOAT_TEXT.fullmatch(text):
        raise CorruptProductError(
            f"ENVI 'data ignore value' {text[:40]!r} of a float layer must be nan or a number"
        )
    return float(text)


@dataclass(frozen=True, slots=True)
class _Metadata:
    name: str
    kind: LayerKind
    unit: str
    nodata: int | float | None
    description: str
    ignore_sentinel: float | None
    """A finite ``data ignore value`` of a float file: matching samples become NaN."""


def _layer_metadata(header: EnviHeader, header_path: Path) -> _Metadata:
    fields = header.fields
    name = _scalar(fields, "orss layer name")
    kind = _scalar(fields, "orss layer kind")
    unit = _scalar(fields, "orss layer unit")
    description = _scalar(fields, "orss layer description") or ""
    orss_nodata = _scalar(fields, "orss nodata")
    ignore_text = _scalar(fields, "data ignore value")
    if name is None:
        stem = header_path.name.removesuffix(HEADER_SUFFIX).lower()
        name = stem if LAYER_NAME_PATTERN.fullmatch(stem) else "layer"
    try:
        check_layer_name(name)
        layer_kind = LayerKind(kind) if kind is not None else LayerKind.OTHER
    except (InvalidProductError, ValueError) as exc:
        raise CorruptProductError(f"ENVI header layer metadata: {exc}") from exc
    nodata: int | float | None = None
    sentinel: float | None = None
    if header.dtype.kind == "f":
        if orss_nodata is not None:
            if orss_nodata.strip().lower() != "nan":
                raise CorruptProductError(
                    f"ENVI 'orss nodata' of a float layer must be nan, got {orss_nodata[:40]!r}"
                )
            nodata = math.nan
        elif ignore_text is not None:
            ignore = _float_ignore_value(ignore_text)
            nodata = math.nan  # ORSS marks missing floats as NaN, never as a sentinel
            if not math.isnan(ignore):
                sentinel = ignore
    else:
        text = orss_nodata if orss_nodata is not None else ignore_text
        if text is not None:
            nodata = _integer_nodata(
                text, "nodata value" if orss_nodata is not None else "'data ignore value'"
            )
    return _Metadata(
        name,
        layer_kind,
        unit if unit is not None else "unknown",
        nodata,
        description,
        sentinel,
    )


def read_envi(
    path: str | os.PathLike[str],
    *,
    limits: ReadLimits = DEFAULT_READ_LIMITS,
    mmap: bool = False,
    ignore_unbound_provenance: bool = False,
) -> Product:
    """Read an ENVI file as a one-layer :class:`Product`, treating every file as untrusted.

    Args:
        path: a ``.hdr`` file, or a directory holding exactly one ENVI bundle (one ``.hdr``
            with its data file and optional provenance file, nothing else; a directory with
            anything more is refused: pass the ``.hdr`` itself).
        limits: bounds checked before anything is read or mapped; the layer's size is held to
            ``limits.max_layer_bytes`` also when it is read into memory.
        mmap: ``False`` (default): the data are read into memory (one allocation, native byte
            order); the file can change or vanish afterwards without affecting the result.
            ``True``: the layer is a read-only memory map in the file's byte order, viewed as
            ``(rows, cols, bands)``, and nothing is read until used. **Hazard:** if the file
            is truncated or its storage disappears while the map is alive, any later access
            ends the whole process with ``SIGBUS``, which Python cannot catch. Use it only
            for local files that no other process can modify; never in a server that reads
            files other people control. **A memory map does not verify the data file's
            SHA-256** (that needs a full read, which defeats the map): the provenance is
            still checked, but the data could be a different file than the one the header
            describes. Read with ``mmap=False`` when that matters.
        ignore_unbound_provenance: by default a provenance file that the header does not bind
            with an ``orss provenance sha256`` line is refused (it could be anyone's). ``True``
            reads the data and returns the product without provenance instead.

    For ORSS bundles, the layer's name, kind, unit, nodata and description and the product's
    provenance are restored (the provenance file must match its recorded SHA-256, written in
    lower or upper case hex). A header with any ``orss ...`` line must have the ``orss data
    sha256`` line (``CorruptProductError`` otherwise: deleting it must not unbind the data);
    when the data is read into memory the data file must match it (hashed while it is read, no
    second pass): a replaced ``.img`` under an intact header is refused. A header with no
    ``orss`` line (a third-party file) is read as before. The header itself is not
    authenticated: the digests protect against mistakes, not forgery. Hidden entries
    (``.DS_Store``) in a bundle directory are ignored. For third-party files the layer is
    kind ``other`` with unit ``unknown`` (or what ``orss`` keys say), named after the header
    file if that is a valid layer name, and the product has no provenance. A header may start
    with a UTF-8 byte-order mark. Wavelengths in micrometres are converted to nm.
    ``wavelength units = Unknown`` (any case) means no unit is stated, and a unit is never
    guessed: the layer then has no band table (the ``wavelength``, ``fwhm`` and
    ``band names`` fields are dropped).
    ``data ignore value`` is honoured: an integer layer's value may be written ``0`` or
    ``0.0`` but not ``0.5``; a float layer's ``nan`` becomes nodata NaN, and a finite
    value has its samples replaced by NaN (which needs ``mmap=False``).

    Raises:
        InvalidProductError: ``path`` is not a path (an int, ``None``, bytes, a NUL character)
            or ``limits`` is not a :class:`~orss.io.ReadLimits`.
        ProductNotFoundError: missing header.
        MissingDataError: missing data file (a :class:`~orss.errors.CorruptProductError`).
        StoreChangedError: the bundle's directory was replaced while it was read.
        UnsafePathError: a symlink, a special file, or a provenance pointer that is not a
            plain file name in the header's directory.
        LimitExceededError: header or declared dimensions beyond ``limits``.
        CorruptProductError: malformed header, data size that does not match the header,
            inconsistent metadata, provenance mismatch or unbound provenance, or (with
            ``mmap=False``) a data file whose SHA-256 differs from the header's.
        UnsupportedProductError: unsupported data type, interleave or wavelength unit; a
            directory that is not a single bundle; a finite float ignore value with
            ``mmap=True``.
        ProductAccessError: the operating system refused or failed a read (permissions, I/O);
            the ``OSError`` is the ``__cause__``.
    """
    path = check_path_arg(path, "path")
    try:
        return _read_envi(
            path,
            limits=limits,
            mmap=mmap,
            ignore_unbound_provenance=ignore_unbound_provenance,
        )
    except OSError as exc:
        raise ProductAccessError(f"cannot read ENVI product {_os.shown(path)}: {exc}") from exc


def _identity(directory: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of ``directory``, or ``None`` if it cannot be inspected."""
    try:
        info = directory.stat()
    except OSError:
        return None
    return (info.st_dev, info.st_ino)


def _read_envi(
    path: str | os.PathLike[str],
    *,
    limits: ReadLimits,
    mmap: bool,
    ignore_unbound_provenance: bool,
) -> Product:
    if not isinstance(limits, ReadLimits):
        raise InvalidProductError("limits must be a ReadLimits")
    start = Path(path)
    directory = start if start.is_dir() else start.parent
    before = _identity(directory)
    header_path = _find_header(start).absolute()
    header = parse_envi_header(read_untrusted(header_path, "ENVI header", limits.max_header_bytes))
    _check_format_version(header.fields)
    shape_file = {
        "bsq": (header.bands, header.lines, header.samples),
        "bil": (header.lines, header.bands, header.samples),
        "bip": (header.lines, header.samples, header.bands),
    }[header.interleave]
    nbytes = check_layer_size(
        (header.lines, header.samples, header.bands), header.dtype.itemsize, limits, "ENVI image"
    )
    bands = _band_table(header)
    meta = _layer_metadata(header, header_path)
    if meta.ignore_sentinel is not None and mmap:
        raise UnsupportedProductError(
            f"ENVI 'data ignore value' {meta.ignore_sentinel!r} of a float layer must be turned "
            "into NaN, which needs the data in memory: read with mmap=False"
        )
    provenance = _read_provenance(
        header_path, header.fields, limits, ignore_unbound=ignore_unbound_provenance
    )
    expected_digest = _expected_data_digest(header.fields)
    is_orss = _is_orss_header(header.fields)
    data_path = _data_path(header_path, is_orss)
    handle, size = open_untrusted(data_path, "ENVI data file")
    with handle:
        expected = header.header_offset + nbytes
        if size != expected:
            mismatch = TruncatedDataError if size < expected else CorruptProductError
            raise mismatch(
                f"ENVI data file {_os.shown(data_path)} is {size} bytes, but the header declares "
                f"{expected} (offset {header.header_offset} + {header.lines} lines x "
                f"{header.samples} samples x {header.bands} bands x {header.dtype.itemsize} bytes)"
            )
        try:
            if mmap:
                raw: NDArray[Any] = np.memmap(
                    handle,
                    dtype=header.dtype,
                    mode="r",
                    offset=header.header_offset,
                    shape=shape_file,
                )
            else:
                raw = np.empty(shape_file, dtype=header.dtype)
                digest = hashlib.sha256() if expected_digest is not None else None
                if digest is not None and header.header_offset:
                    # the recorded digest covers the whole file, so hash the skipped bytes too
                    left = header.header_offset
                    while left:
                        piece = handle.read(min(left, 1 << 20))
                        if not piece:  # pragma: no cover - the size was checked above
                            raise TruncatedDataError("ENVI data file ended early")
                        digest.update(piece)
                        left -= len(piece)
                else:
                    handle.seek(header.header_offset)
                view = memoryview(raw.reshape(-1).view(np.uint8))
                done = 0
                while done < nbytes:
                    count = handle.readinto(view[done:])
                    if not count:
                        raise TruncatedDataError("ENVI data file ended early (it was truncated)")
                    if digest is not None:
                        digest.update(view[done : done + count])
                    done += count
                if digest is not None and digest.hexdigest() != expected_digest:
                    raise CorruptProductError(
                        f"ENVI data file {_os.shown(data_path)} does not match the SHA-256 "
                        "recorded "
                        "in its header ('orss data sha256'): the data file was replaced or "
                        "altered after the header was written. Do not trust this data or its "
                        "provenance"
                    )
                if not raw.dtype.isnative:
                    raw = raw.byteswap(inplace=True).view(raw.dtype.newbyteorder("="))
                if meta.ignore_sentinel is not None:
                    with np.errstate(over="ignore"):
                        marker = np.asarray(meta.ignore_sentinel).astype(raw.dtype)
                    raw[raw == marker] = np.nan
        except OSError as exc:
            raise ProductAccessError(f"cannot read {_os.shown(data_path)}: {exc}") from exc
    if _identity(directory) != before:
        raise StoreChangedError(
            f"the directory {_os.shown(directory)} was replaced while the product was being read; "
            "read it again"
        )
    axes = {"bsq": (1, 2, 0), "bil": (0, 2, 1), "bip": (0, 1, 2)}[header.interleave]
    cube = raw.view(np.ndarray).transpose(axes)
    try:
        layer = Layer(
            meta.name, cube, meta.kind, meta.unit, bands, meta.nodata, meta.description, copy=False
        )
    except InvalidProductError as exc:
        raise CorruptProductError(f"ENVI layer metadata is inconsistent: {exc}") from exc
    return Product((layer,), provenance)
