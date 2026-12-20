"""ENVI raw binary with a text header, for one 3-D layer at a time.

:func:`write_envi` writes a bundle directory ``directory / name`` (atomically) holding::

    <layer>.img              raw samples, no header bytes
    <layer>.hdr              ENVI text header
    <layer>.provenance.json  canonical provenance JSON (the header points to it by name and
                             SHA-256)

The header has ``samples`` (columns), ``lines`` (rows), ``bands``, ``header offset = 0``,
``file type = ENVI Standard``, ``data type``, ``interleave`` (bsq, bil or bip), ``byte order``
(0 little-endian, 1 big-endian), ``wavelength units = Nanometers``, ``wavelength``, ``fwhm``
and ``band names`` (when the layer has them), a ``description`` naming the provenance file,
and ``orss ...`` keys carrying the layer's name, kind, unit, nodata and the provenance
pointer. Data types: 1 uint8, 2 int16, 3 int32, 4 float32, 5 float64, 12 uint16.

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
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
from numpy.typing import NDArray

from orss.errors import (
    CorruptProductError,
    InvalidProductError,
    LimitExceededError,
    ProductNotFoundError,
    UnsafePathError,
    UnsupportedProductError,
)
from orss.io._fs import (
    atomic_directory,
    check_file_name,
    open_untrusted,
    read_untrusted,
    untrusted_directory,
)
from orss.io.limits import DEFAULT_READ_LIMITS, ReadLimits, check_layer_size
from orss.io.product import (
    LAYER_NAME_PATTERN,
    BandTable,
    Layer,
    LayerKind,
    Product,
    check_layer_name,
)
from orss.io.provenance import Provenance
from orss.io.zarr_io import require_provenance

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
ENVI_FORMAT_VERSION = 1
WRITE_BLOCK_BYTES = 32 * 2**20
"""Rows are written (and BSQ transposed) in blocks of at most about this many bytes."""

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
_SIGNED_INT_PATTERN = re.compile(r"[-+]?[0-9]{1,20}")
_THIRD_PARTY_DATA_SUFFIXES = ("", ".img", ".dat", ".raw", ".bin")


# ---------------------------------------------------------------------- writing


def _format_list(values: list[str]) -> str:
    lines = [
        ", ".join(values[i : i + _VALUES_PER_LINE]) for i in range(0, len(values), _VALUES_PER_LINE)
    ]
    return "{\n  " + ",\n  ".join(lines) + "}"


def _header_text(
    layer: Layer,
    *,
    code: int,
    interleave: Interleave,
    byte_order: ByteOrder,
    provenance_file: str,
    provenance_sha256: str,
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
    if isinstance(layer.nodata, int):
        fields.append(("data ignore value", str(layer.nodata)))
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
    ]
    return "ENVI\n" + "".join(f"{key} = {value}\n" for key, value in fields)


def _write_data(
    handle: BinaryIO, data: NDArray[Any], dtype: np.dtype[Any], interleave: Interleave
) -> None:
    rows, cols, bands = data.shape
    row_bytes = cols * bands * dtype.itemsize
    block_rows = max(1, WRITE_BLOCK_BYTES // row_bytes)
    band_bytes = rows * cols * dtype.itemsize
    for r0 in range(0, rows, block_rows):
        r1 = min(r0 + block_rows, rows)
        block = data[r0:r1]
        if interleave == "bip":
            handle.write(np.ascontiguousarray(block, dtype=dtype).tobytes())
        elif interleave == "bil":
            handle.write(np.ascontiguousarray(block.transpose(0, 2, 1), dtype=dtype).tobytes())
        else:
            for band in range(bands):
                handle.seek(band * band_bytes + r0 * cols * dtype.itemsize)
                handle.write(np.ascontiguousarray(block[:, :, band], dtype=dtype).tobytes())


def write_envi(
    product: Product,
    layer: str,
    directory: str | os.PathLike[str],
    name: str,
    *,
    interleave: Interleave = "bsq",
    byte_order: ByteOrder = "little",
    overwrite: bool = False,
) -> Path:
    """Write one 3-D layer of ``product`` as an ENVI bundle directory ``directory / name``.

    The layer's dtype is written unchanged (it must be uint8, int16, uint16, int32, float32
    or float64). Rows are written in blocks of about :data:`WRITE_BLOCK_BYTES`, so memory
    stays bounded for any cube size.

    Args:
        product: must have provenance.
        layer: name of a 3-D layer.
        directory: an existing directory; resolved once.
        name: the bundle directory name (single plain name, for example ``"radiance.envi"``).
        interleave: ``"bsq"`` (default), ``"bil"`` or ``"bip"``.
        byte_order: ``"little"`` (default) or ``"big"``.
        overwrite: replace an existing bundle (never a file or a symlink).

    Returns:
        The bundle's absolute path; the header is ``<path>/<layer>.hdr``.

    Raises:
        MissingProvenanceError, InvalidProductError, UnsafePathError, TargetExistsError,
        ProductWriteError. On failure nothing partial remains and an existing bundle is
        unchanged.
    """
    provenance = require_provenance(product)
    if layer not in product:
        raise InvalidProductError(f"no layer {layer!r}; layers are {list(product.names)}")
    selected = product[layer]
    if selected.data.ndim != 3:
        raise InvalidProductError(
            f"ENVI needs a 3-D layer (rows, cols, bands); {layer!r} has shape {selected.shape}"
        )
    code = _CODE_BY_NAME.get(selected.dtype.name)
    if code is None:
        raise InvalidProductError(
            f"layer {layer!r} has dtype {selected.dtype.name}, which ENVI cannot store here; "
            f"supported: {sorted(_CODE_BY_NAME)}"
        )
    if interleave not in _INTERLEAVES:
        raise InvalidProductError(f"interleave must be one of {_INTERLEAVES}, got {interleave!r}")
    if byte_order not in ("little", "big"):
        raise InvalidProductError(f"byte_order must be 'little' or 'big', got {byte_order!r}")
    file_dtype = selected.dtype.newbyteorder("<" if byte_order == "little" else ">")
    provenance_bytes = provenance.to_json_bytes()
    provenance_file = selected.name + PROVENANCE_SUFFIX
    header = _header_text(
        selected,
        code=code,
        interleave=interleave,
        byte_order=byte_order,
        provenance_file=provenance_file,
        provenance_sha256=hashlib.sha256(provenance_bytes).hexdigest(),
    )
    if selected.description != selected.description.strip():
        raise InvalidProductError(
            f"layer {layer!r}: description has leading or trailing spaces, which an ENVI header "
            "cannot keep; remove them"
        )
    try:
        header_bytes = header.encode("ascii")
    except UnicodeEncodeError as exc:
        raise InvalidProductError(
            f"layer {layer!r}: the description must be ASCII to be written to an ENVI header "
            f"({exc.reason} at position {exc.start})"
        ) from exc
    with atomic_directory(directory, name, overwrite=overwrite) as tmp:
        with (tmp / (selected.name + DATA_SUFFIX)).open("xb") as handle:
            _write_data(handle, selected.data, file_dtype, interleave)
        (tmp / provenance_file).write_bytes(provenance_bytes)
        (tmp / (selected.name + HEADER_SUFFIX)).write_bytes(header_bytes)
    return Path(directory).resolve() / name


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
            body = value[1:]
            while "}" not in body:
                if index >= len(lines):
                    raise CorruptProductError(f"ENVI header field {key!r}: unterminated '{{'")
                body += "\n" + lines[index]
                index += 1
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

    Rules: UTF-8 text (ASCII in practice) without NUL; first line starts with ``ENVI``; every
    other non-blank, non-comment (``;``) line is ``key = value``, where a value starting with
    ``{`` continues to the matching ``}`` (no nesting); keys are case-insensitive and may not
    repeat. Required: ``samples``, ``lines``, ``bands`` (each >= 1), ``data type`` (a
    supported code), ``interleave``, ``byte order`` (0 or 1). ``header offset`` defaults to 0.

    Raises:
        CorruptProductError: malformed text or fields.
        UnsupportedProductError: an unsupported data type or interleave.
    """
    try:
        text = data.decode("utf-8")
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
        return BandTable(centres, fwhm, names)
    except InvalidProductError as exc:
        raise CorruptProductError(f"ENVI band metadata: {exc}") from exc


def _find_header(path: Path) -> Path:
    directory = untrusted_directory(path, "ENVI bundle") if path.is_dir() else None
    if directory is None:
        return path
    headers = sorted(p for p in directory.iterdir() if p.name.endswith(HEADER_SUFFIX))
    if len(headers) != 1:
        raise ProductNotFoundError(
            f"ENVI bundle {str(path)!r} must hold exactly one .hdr file, found {len(headers)}"
        )
    return headers[0]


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
    raise ProductNotFoundError(
        f"no ENVI data file for {str(header_path)!r} (tried suffixes {list(suffixes)})"
    )


def _read_provenance(
    header_path: Path, fields: Mapping[str, str | tuple[str, ...]], limits: ReadLimits
) -> Provenance | None:
    name = _scalar(fields, "orss provenance file")
    if name is None:
        return None
    check_file_name(name)  # UnsafePathError on traversal, separators or hidden names
    data = read_untrusted(header_path.parent / name, "provenance file", limits.max_metadata_bytes)
    expected = _scalar(fields, "orss provenance sha256")
    if expected is not None and hashlib.sha256(data).hexdigest() != expected.lower():
        raise CorruptProductError(
            f"provenance file {name!r} does not match the SHA-256 recorded in the header"
        )
    try:
        return Provenance.from_json(data)
    except UnsupportedProductError:
        raise
    except InvalidProductError as exc:
        raise CorruptProductError(f"provenance file {name!r}: {exc}") from exc


def _layer_metadata(
    header: EnviHeader, header_path: Path
) -> tuple[str, LayerKind, str, int | float | None, str]:
    fields = header.fields
    name = _scalar(fields, "orss layer name")
    kind = _scalar(fields, "orss layer kind")
    unit = _scalar(fields, "orss layer unit")
    description = _scalar(fields, "orss layer description") or ""
    nodata_text = _scalar(fields, "orss nodata")
    if nodata_text is None and header.dtype.kind in "iu":
        nodata_text = _scalar(fields, "data ignore value")
    if name is None:
        stem = header_path.name.removesuffix(HEADER_SUFFIX).lower()
        name = stem if LAYER_NAME_PATTERN.fullmatch(stem) else "layer"
    try:
        check_layer_name(name)
        layer_kind = LayerKind(kind) if kind is not None else LayerKind.OTHER
    except (InvalidProductError, ValueError) as exc:
        raise CorruptProductError(f"ENVI header layer metadata: {exc}") from exc
    nodata: int | float | None = None
    if nodata_text is not None:
        if header.dtype.kind == "f":
            if nodata_text.strip().lower() != "nan":
                raise CorruptProductError(
                    f"ENVI 'orss nodata' of a float layer must be nan, got {nodata_text[:40]!r}"
                )
            nodata = math.nan
        elif _SIGNED_INT_PATTERN.fullmatch(nodata_text.strip()):
            nodata = int(nodata_text)
        else:
            raise CorruptProductError(f"ENVI nodata value {nodata_text[:40]!r} is not an integer")
    return name, layer_kind, unit if unit is not None else "unknown", nodata, description


def read_envi(
    path: str | os.PathLike[str],
    *,
    limits: ReadLimits = DEFAULT_READ_LIMITS,
    mmap: bool = True,
) -> Product:
    """Read an ENVI file as a one-layer :class:`Product`, treating every file as untrusted.

    Args:
        path: a ``.hdr`` file, or a bundle directory written by :func:`write_envi` (which
            must contain exactly one ``.hdr``).
        limits: bounds checked before anything is mapped or allocated.
        mmap: ``True`` (default): the layer is a read-only memory map in the file's byte
            order, viewed as ``(rows, cols, bands)``; nothing is read until used. ``False``:
            the data are read into memory (one allocation) in native byte order.

    For ORSS bundles, the layer's name, kind, unit, nodata and description and the product's
    provenance are restored (the provenance file must match its recorded SHA-256). For
    third-party files the layer is kind ``other`` with unit ``unknown`` (or what ``orss``
    keys say), named after the header file if that is a valid layer name, and the product has
    no provenance. Wavelengths in micrometres are converted to nm.

    Raises:
        ProductNotFoundError: missing header or data file.
        UnsafePathError: a symlink, a special file, or a provenance pointer that is not a
            plain file name in the header's directory.
        LimitExceededError: header or declared dimensions beyond ``limits``.
        CorruptProductError: malformed header, data size that does not match the header,
            inconsistent metadata, provenance mismatch.
        UnsupportedProductError: unsupported data type, interleave or wavelength unit.
    """
    if not isinstance(limits, ReadLimits):
        raise InvalidProductError("limits must be a ReadLimits")
    header_path = _find_header(Path(path)).absolute()
    header = parse_envi_header(read_untrusted(header_path, "ENVI header", limits.max_header_bytes))
    shape_file = {
        "bsq": (header.bands, header.lines, header.samples),
        "bil": (header.lines, header.bands, header.samples),
        "bip": (header.lines, header.samples, header.bands),
    }[header.interleave]
    nbytes = check_layer_size(
        (header.lines, header.samples, header.bands), header.dtype.itemsize, limits, "ENVI image"
    )
    bands = _band_table(header)
    name, kind, unit, nodata, description = _layer_metadata(header, header_path)
    provenance = _read_provenance(header_path, header.fields, limits)
    is_orss = "orss provenance file" in header.fields
    data_path = _data_path(header_path, is_orss)
    try:
        handle, size = open_untrusted(data_path, "ENVI data file")
    except IsADirectoryError as exc:  # open_untrusted leaks this for a directory (see report)
        raise UnsafePathError(f"ENVI data path {str(data_path)!r} is a directory") from exc
    with handle:
        expected = header.header_offset + nbytes
        if size != expected:
            raise CorruptProductError(
                f"ENVI data file {str(data_path)!r} is {size} bytes, but the header declares "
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
                handle.seek(header.header_offset)
                view = memoryview(raw.reshape(-1).view(np.uint8))
                done = 0
                while done < nbytes:
                    count = handle.readinto(view[done:])
                    if not count:
                        raise CorruptProductError("ENVI data file ended early (it was truncated)")
                    done += count
                if not raw.dtype.isnative:
                    raw = raw.byteswap(inplace=True).view(raw.dtype.newbyteorder("="))
        except OSError as exc:
            raise CorruptProductError(f"cannot read {str(data_path)!r}: {exc}") from exc
    axes = {"bsq": (1, 2, 0), "bil": (0, 2, 1), "bip": (0, 1, 2)}[header.interleave]
    cube = raw.view(np.ndarray).transpose(axes)
    try:
        layer = Layer(name, cube, kind, unit, bands, nodata, description, copy=False)
    except InvalidProductError as exc:
        raise CorruptProductError(f"ENVI layer metadata is inconsistent: {exc}") from exc
    return Product((layer,), provenance)
