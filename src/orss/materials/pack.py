"""The material pack: spectra on one grid, grouped into classes, with full provenance.

Storage is one Parquet file (``docs/physics/materials.md`` section 6): one row per spectrum
with its metadata and provenance columns and its values on the pack grid
(``list<float32>``); a small JSON footer under the key ``orss_material_pack`` with the grid,
selection, licence policy, processing options, class rules, software version, the licence
counts and the content hash; and two *section* row groups after the spectra that hold the
large per-pack tables (the sources with their complete OpenSpecLib footers, and the exclusion
report) as compressed JSON. Every piece of metadata is stored once.

A spectrum may be only partly measured (WP-1.3e): its values are NaN where missing, its record
lists the measured ranges, the missing ranges with reasons, the filled ranges and the clipping.

**What the content hash is.** ``content_sha256`` is an unkeyed SHA-256 over everything the API
returns. It protects against accidental corruption and identifies a pack's content for
provenance. It is *not* tamper protection: anyone who edits a pack can recompute it. What
:meth:`MaterialPack.load` checks beyond the hash is internal consistency (see its docstring);
a service that needs a rule enforced passes its own ``policy``.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import itertools
import json
import os
import re
import secrets
import stat
import struct
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Final, overload

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from orss.core import BandSet, SpectralGrid
from orss.errors import (
    InvalidGridError,
    MaterialPackFormatError,
    OrssError,
    PackExistsError,
    PackLicenceError,
    PackLimitError,
    PackVersionError,
    PackWriteError,
    UnknownMaterialClassError,
    UnknownSpectrumError,
)
from orss.materials._composition import class_dataset_shares
from orss.materials._spdx import LicenceSyntaxError
from orss.materials.licence import (
    ANY_STATED,
    COMMERCIAL_REDISTRIBUTABLE,
    LicenceDecision,
    LicencePolicy,
)
from orss.materials.report import Exclusion, ExclusionReport, ReasonCode
from orss.materials.tiers import SCALES, reflectance_tier

if TYPE_CHECKING:
    from orss.materials.runview import FillPolicy, RunView

__all__ = [
    "DEFAULT_PACK_LIMITS",
    "PACK_FOOTER_KEY",
    "PACK_FORMAT_VERSION",
    "TIGHT_PACK_LIMITS",
    "MaterialPack",
    "PackLimits",
    "PackSpectrum",
    "SpectrumRecord",
]

PACK_FOOTER_KEY: Final = b"orss_material_pack"

#: ``MAJOR.MINOR.PATCH`` of the file format this ORSS writes. A reader accepts its own MAJOR
#: with a MINOR not greater than its own (any PATCH); see ``docs/physics/materials.md``
#: section 6 for the rule and for what each version added.
PACK_FORMAT_VERSION: Final = "2.1.0"
_READ_MAJOR: Final = 2
_READ_MINOR: Final = 1
_VERSION_PATTERN: Final = re.compile(
    r"(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})"
)

_ROW_GROUP: Final = 250
#: Names of the section row groups, in file order, after the spectrum row groups.
_SECTIONS: Final = ("sources", "exclusions")
#: Rows hashed, checked or decoded at a time when a column is processed in pieces.
_SLICE: Final = 1024
_HASH_DOMAIN: Final = b"orss-material-pack-content/2"


# ---------------------------------------------------------------------------- limits


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TypeError(f"PackLimits.{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class PackLimits:
    """Upper bounds :meth:`MaterialPack.load` enforces on a pack file, from the file's footer and
    column metadata and before the data is decoded.

    A file over a bound is refused with :class:`~orss.errors.PackLimitError` naming the field.
    :data:`DEFAULT_PACK_LIMITS` suits packs you built yourself (each bound is a margin over
    the largest real pack that could be built: the whole OpenSpecLib v0.3.0 release under
    ``ANY_STATED`` at 1 nm, 26,755 spectra);
    :data:`TIGHT_PACK_LIMITS` is for files from a source you do not control.

    Attributes:
        max_grid_points: wavelengths on the pack grid.
        max_rows: spectra in the pack.
        max_value_bytes: decoded spectral values, ``rows x grid points x 4`` bytes.
        max_footer_bytes: the Parquet footer, in bytes (its key-value JSON included).
        max_section_bytes: each section (sources, exclusion report), uncompressed JSON bytes.
        max_record_bytes: all decoded metadata and provenance columns together, in bytes
            (strings counted as UTF-8 bytes, numbers as 8 bytes).
        max_string_bytes: the longest single string value, in UTF-8 bytes.
        max_list_length: the longest list in a range or basis column (measured, filled,
            missing, clipped ranges; licence basis).
    """

    max_grid_points: int = 10_000
    max_rows: int = 100_000
    max_value_bytes: int = 1 << 30
    max_footer_bytes: int = 4 << 20
    max_section_bytes: int = 64 << 20
    max_record_bytes: int = 256 << 20
    max_string_bytes: int = 16 << 10
    max_list_length: int = 5_000

    def __post_init__(self) -> None:
        for field in fields(self):
            _positive_int(field.name, getattr(self, field.name))


#: Bounds for packs you built yourself. Each is the largest real pack's figure times a margin
#: (``docs/physics/materials.md`` section 6.5 gives the measurements).
DEFAULT_PACK_LIMITS: Final = PackLimits()

#: Bounds for a file from a source you do not control: a pack of up to 5,000 spectra on at most
#: 2,500 points, a 1 MiB footer, at most 64 MiB of values, short strings and lists. Loading a
#: refused file costs a few megabytes.
TIGHT_PACK_LIMITS: Final = PackLimits(
    max_grid_points=2_500,
    max_rows=5_000,
    max_value_bytes=64 << 20,
    max_footer_bytes=1 << 20,
    max_section_bytes=8 << 20,
    max_record_bytes=16 << 20,
    max_string_bytes=2 << 10,
    max_list_length=256,
)


# ---------------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class SpectrumRecord:
    """Metadata and provenance of one spectrum in a pack.

    Attributes:
        spectrum_id: OpenSpecLib ``id`` (``{collection}:{local_id}``).
        class_name: material class.
        collection_id, original_id, name, material_name, material_category, quantity,
            geometry, license, dataset_id: copied from the source row.
        reflectance_kind: ``"albedo"`` (DHR, BHR) or ``"reflectance_factor"`` (biconical,
            field geometries), or the geometry for anything else.
        license_basis: the licence keys under which the policy admitted it.
        citation: the dataset's citation if it has one, else the collection's.
        source_file: base name of the collection file.
        source_wavelength_unit: ``nm``, ``um`` or ``cm-1`` as stored.
        source_min_nm, source_max_nm: the source axis extent in nm.
        source_samples: number of samples in the source spectrum.
        resampling: ``"bin_mean"``, ``"point_value"`` or ``"mixed"``: how the finite pack values
            were made (every one a bin mean, every one a point value, or both).
        step_ratio: the share of the finite pack values that are bin means, in [0, 1].
        source_max_step_nm: largest source step overlapping the pack range, nm, axis holes
            excluded (they are in ``missing_ranges``).
        measured_ranges_nm: ``(low, high)`` nm of each run of finite pack values, from the
            lower bin edge of its first value to the upper bin edge of its last.
        measured_fraction: nanometres in ``measured_ranges_nm`` / the pack range.
        missing_ranges: ``(low, high, reason)`` of every range of the source marked missing
            (reasons ``not_finite``, ``axis_hole``, ``out_of_range``, ``zero_run``,
            ``noisy``), clipped to the pack range; includes ranges later filled.
        filled_ranges_nm: ``(low, high)`` of each gap filled by linear interpolation (the
            bracketing valid wavelengths).
        clipped_samples: number of pack values clipped into [0, 1].
        clip_max_excursion: largest distance outside [0, 1] of a clipped value (0 if none).
        clip_ranges: ``(first_nm, last_nm, sign)`` of each run of clipped pack values:
            sign +1 above 1, -1 below 0.
        noise_sigma_median, noise_sigma_max: noise estimate over the pack range (median and
            largest 50 nm window), reflectance units; None where the source is too coarse.
        has_missing: True if the pack values contain NaN.
        reflectance_tier: ``"A"`` to ``"D"`` (or ``"unknown"``) from the geometry: the expected
            error of using the spectrum as a Lambertian reflectance (:data:`orss.materials.TIERS`).
            Left empty it is derived from ``geometry``.
        scale: ``"sample"``, ``"canopy"`` or ``"unknown"``
            (:func:`orss.materials.measurement_scale`).
        measurement_instrument_type: the source row's ``measurement_instrument_type``, or None.
        simulated: True if the source row is flagged ``simulated``, False if its processing is
            stated without that flag, None if not stated.
        bandpass_fwhm_nm: median source bandpass (FWHM) over the pack range, nm, or None.
        bin_mean_count, point_value_count: number of finite pack values made by the bin-mean
            rule and by the point-value rule of resampling (section 4.5 of the physics note);
            they add up to the number of finite values.
        point_value_ranges_nm: ``(low, high)`` nm of each run of point values, from the lower
            bin edge of its first value to the upper bin edge of its last; None for a spectrum
            read from a pack of format 2.0, which did not record them.
    """

    spectrum_id: str
    class_name: str
    collection_id: str
    original_id: str
    name: str
    material_name: str
    material_category: str
    quantity: str
    geometry: str
    reflectance_kind: str
    license: str
    license_basis: tuple[str, ...]
    dataset_id: str | None
    citation: str
    source_file: str
    source_wavelength_unit: str
    source_min_nm: float
    source_max_nm: float
    source_samples: int
    resampling: str
    step_ratio: float
    source_max_step_nm: float
    measured_ranges_nm: tuple[tuple[float, float], ...]
    measured_fraction: float
    missing_ranges: tuple[tuple[float, float, str], ...]
    filled_ranges_nm: tuple[tuple[float, float], ...]
    clipped_samples: int
    clip_max_excursion: float
    clip_ranges: tuple[tuple[float, float, int], ...]
    noise_sigma_median: float | None
    noise_sigma_max: float | None
    has_missing: bool
    reflectance_tier: str = ""
    scale: str = "unknown"
    measurement_instrument_type: str | None = None
    simulated: bool | None = None
    bandpass_fwhm_nm: float | None = None
    bin_mean_count: int = 0
    point_value_count: int = 0
    point_value_ranges_nm: tuple[tuple[float, float], ...] | None = ()

    def __post_init__(self) -> None:
        if not self.reflectance_tier:  # derived from the geometry unless given
            object.__setattr__(self, "reflectance_tier", reflectance_tier(self.geometry))


@dataclass(frozen=True, slots=True)
class PackSpectrum:
    """A spectrum taken from a pack: its record and its values on the pack grid.

    ``values`` is a read-only float32 array of the grid's length, in [0, 1], NaN where the
    spectrum is not measured. **Check** :attr:`has_missing` (or :attr:`measured_ranges_nm`)
    before using the values as a complete spectrum: a pack holds partly measured spectra.
    """

    record: SpectrumRecord
    values: NDArray[np.float32]

    @property
    def has_missing(self) -> bool:
        """True if ``values`` contain NaN (the spectrum is only partly measured)."""
        return self.record.has_missing

    @property
    def measured_ranges_nm(self) -> tuple[tuple[float, float], ...]:
        """``(low, high)`` nm of each measured range on the pack grid."""
        return self.record.measured_ranges_nm


_STRING_COLUMNS: Final = (
    "spectrum_id",
    "class_name",
    "collection_id",
    "original_id",
    "name",
    "material_name",
    "material_category",
    "quantity",
    "geometry",
    "reflectance_kind",
    "license",
    "citation",
    "source_file",
    "source_wavelength_unit",
    "resampling",
    "reflectance_tier",
    "scale",
)
_FLOAT_COLUMNS: Final = (
    "source_min_nm",
    "source_max_nm",
    "step_ratio",
    "source_max_step_nm",
    "measured_fraction",
    "clip_max_excursion",
)
_OPTIONAL_FLOAT_COLUMNS: Final = ("noise_sigma_median", "noise_sigma_max", "bandpass_fwhm_nm")
_INT_COLUMNS: Final = ("source_samples", "clipped_samples", "bin_mean_count", "point_value_count")
#: Record field -> its parts as parallel list columns (name, Arrow type).
_RANGE_COLUMNS: Final[dict[str, tuple[tuple[str, pa.DataType], ...]]] = {
    "measured_ranges_nm": (("measured_low_nm", pa.float64()), ("measured_high_nm", pa.float64())),
    "filled_ranges_nm": (("filled_low_nm", pa.float64()), ("filled_high_nm", pa.float64())),
    "missing_ranges": (
        ("missing_low_nm", pa.float64()),
        ("missing_high_nm", pa.float64()),
        ("missing_reason", pa.string()),
    ),
    "clip_ranges": (
        ("clip_first_nm", pa.float64()),
        ("clip_last_nm", pa.float64()),
        ("clip_sign", pa.int64()),
    ),
    "point_value_ranges_nm": (
        ("point_value_low_nm", pa.float64()),
        ("point_value_high_nm", pa.float64()),
    ),
}


def _record_columns() -> tuple[tuple[str, pa.DataType, bool], ...]:
    """The record columns in file order: ``(name, Arrow type, nullable)``."""
    columns: list[tuple[str, pa.DataType, bool]] = [
        (name, pa.string(), False) for name in _STRING_COLUMNS
    ]
    columns.append(("dataset_id", pa.string(), True))
    columns.append(("measurement_instrument_type", pa.string(), True))
    columns.append(("license_basis", pa.list_(pa.string()), False))
    columns += [(name, pa.float64(), False) for name in _FLOAT_COLUMNS]
    columns += [(name, pa.int64(), False) for name in _INT_COLUMNS]
    columns += [(name, pa.float64(), True) for name in _OPTIONAL_FLOAT_COLUMNS]
    for parts in _RANGE_COLUMNS.values():
        columns += [(name, pa.list_(kind), False) for name, kind in parts]
    columns.append(("has_missing", pa.bool_(), False))
    columns.append(("simulated", pa.bool_(), True))
    columns.append(("point_ranges_recorded", pa.bool_(), False))
    return tuple(columns)


_RECORD_COLUMNS: Final = _record_columns()
_RECORD_NAMES: Final = tuple(name for name, _, _ in _RECORD_COLUMNS)
_FILE_SCHEMA: Final = pa.schema(
    [pa.field(name, kind) for name, kind, _ in _RECORD_COLUMNS]
    + [
        pa.field("values", pa.list_(pa.float32())),
        pa.field("section_name", pa.string()),
        pa.field("section_data", pa.binary()),
    ]
)
_FILE_NAMES: Final = tuple(_FILE_SCHEMA.names)
#: The string columns read as dictionaries, so a repeated long string is never expanded
#: before its length is known: top-level strings and the string leaves of lists.
_DICTIONARY_PATHS: Final = tuple(
    [name for name, kind, _ in _RECORD_COLUMNS if pa.types.is_string(kind)]
    + ["license_basis.list.element", "missing_reason.list.element"]
)
#: Parquet leaf path of every column in file order.
_LEAF_PATHS: Final = tuple(
    f"{field.name}.list.element" if pa.types.is_list(field.type) else field.name
    for field in _FILE_SCHEMA
)


#: The record columns that format 2.1.0 added to the 2.0.0 layout.
_NEW_IN_2_1: Final = frozenset(
    {
        "reflectance_tier",
        "scale",
        "measurement_instrument_type",
        "bin_mean_count",
        "point_value_count",
        "bandpass_fwhm_nm",
        "point_value_low_nm",
        "point_value_high_nm",
        "simulated",
        "point_ranges_recorded",
    }
)


@dataclass(frozen=True, slots=True)
class _Layout:
    """The columns of the file format of one minor version (a file is read with the layout of
    the version it declares)."""

    minor: int
    record_columns: tuple[tuple[str, pa.DataType, bool], ...]
    record_names: tuple[str, ...]
    file_schema: pa.Schema
    file_names: tuple[str, ...]
    dictionary_paths: tuple[str, ...]
    leaf_paths: tuple[str, ...]


def _layout(minor: int) -> _Layout:
    columns = tuple(c for c in _RECORD_COLUMNS if minor >= 1 or c[0] not in _NEW_IN_2_1)
    schema = pa.schema(
        [pa.field(name, kind) for name, kind, _ in columns]
        + [
            pa.field("values", pa.list_(pa.float32())),
            pa.field("section_name", pa.string()),
            pa.field("section_data", pa.binary()),
        ]
    )
    return _Layout(
        minor=minor,
        record_columns=columns,
        record_names=tuple(name for name, _, _ in columns),
        file_schema=schema,
        file_names=tuple(schema.names),
        dictionary_paths=tuple(
            [name for name, kind, _ in columns if pa.types.is_string(kind)]
            + ["license_basis.list.element", "missing_reason.list.element"]
        ),
        leaf_paths=tuple(
            f"{f.name}.list.element" if pa.types.is_list(f.type) else f.name for f in schema
        ),
    )


_LAYOUTS: Final = {0: _layout(0), 1: _layout(1)}


# ---------------------------------------------------------------------------- hashing


def _canonical_json(data: object) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _part(digest: Any, label: str, length: int, chunks: Iterable[Any]) -> None:
    """Hash one framed part: ``u32le len(label) | label | u64le length | payload``."""
    name = label.encode("utf-8")
    digest.update(struct.pack("<I", len(name)) + name + struct.pack("<Q", length))
    written = 0
    for chunk in chunks:
        digest.update(chunk)
        written += memoryview(chunk).nbytes
    if written != length:  # pragma: no cover - an internal invariant
        raise AssertionError(f"hash part {label!r}: wrote {written} bytes, declared {length}")


def _arrays(column: pa.ChunkedArray | pa.Array) -> list[pa.Array]:
    return list(column.chunks) if isinstance(column, pa.ChunkedArray) else [column]


def _plain_strings(arrays: Sequence[pa.Array]) -> Iterator[pa.Array]:
    """The string arrays in pieces of at most ``_SLICE`` values, dictionaries decoded and
    nulls replaced by empty strings."""
    for array in arrays:
        for start in range(0, len(array), _SLICE):
            piece = array.slice(start, _SLICE)
            if pa.types.is_dictionary(piece.type):
                piece = piece.dictionary_decode()
            if piece.null_count:
                piece = pc.fill_null(piece, "")
            yield piece


def _string_offsets(piece: pa.Array) -> NDArray[np.int32]:
    if len(piece) == 0:
        return np.zeros(1, dtype=np.int32)
    return np.frombuffer(
        piece.buffers()[1], dtype=np.int32, count=len(piece) + 1, offset=piece.offset * 4
    )


def _hash_strings(digest: Any, label: str, arrays: Sequence[pa.Array]) -> None:
    lengths = [np.diff(_string_offsets(piece)).astype("<i8") for piece in _plain_strings(arrays)]
    flat = np.concatenate(lengths) if lengths else np.zeros(0, dtype="<i8")
    _part(digest, f"{label}.lengths", flat.nbytes, [flat.tobytes()])

    def data() -> Iterator[memoryview]:
        for piece in _plain_strings(arrays):
            offsets = _string_offsets(piece)
            buffer = piece.buffers()[2]
            if buffer is not None and offsets[-1] > offsets[0]:
                yield memoryview(buffer)[int(offsets[0]) : int(offsets[-1])]

    _part(digest, f"{label}.bytes", int(flat.sum()), data())


def _hash_numbers(digest: Any, label: str, arrays: Sequence[pa.Array], dtype: str) -> None:
    pieces = []
    for array in arrays:
        if pa.types.is_boolean(array.type):
            pieces.append(np.asarray(array.to_numpy(zero_copy_only=False), dtype=np.uint8))
        else:
            pieces.append(np.asarray(array.to_numpy(zero_copy_only=False), dtype=dtype))
    flat = np.concatenate(pieces) if pieces else np.zeros(0, dtype=dtype)
    _part(digest, label, flat.nbytes, [np.ascontiguousarray(flat).tobytes()])


def _hash_column(
    digest: Any, label: str, column: pa.ChunkedArray | pa.Array, *, nullable: bool = False
) -> None:
    """Hash one column's logical content, independent of Parquet encoding and chunking.

    A column that may be null (``nullable``) has a ``.valid`` part (one byte per row, 1 for a
    value) and its nulls count as 0 or the empty string in the other parts."""
    arrays = _arrays(column)
    kind = column.type
    if pa.types.is_list(kind):
        lengths = [
            np.asarray(pc.list_value_length(array).to_numpy(zero_copy_only=False), dtype="<i8")
            for array in arrays
        ]
        flat = np.concatenate(lengths) if lengths else np.zeros(0, dtype="<i8")
        _part(digest, f"{label}.row_lengths", flat.nbytes, [flat.tobytes()])
        _hash_column(
            digest,
            f"{label}.item",
            pa.chunked_array([a.flatten() for a in arrays], kind.value_type),
        )
        return
    if nullable:
        valid = [
            np.asarray(array.is_valid().to_numpy(zero_copy_only=False), dtype=np.uint8)
            for array in arrays
        ]
        _part(digest, f"{label}.valid", sum(v.size for v in valid), [v.tobytes() for v in valid])
    if pa.types.is_string(kind) or pa.types.is_dictionary(kind):
        _hash_strings(digest, label, arrays)
    elif pa.types.is_float64(kind):
        _hash_numbers(
            digest, label, [pc.fill_null(a, 0.0) if a.null_count else a for a in arrays], "<f8"
        )
    elif pa.types.is_int64(kind):
        _hash_numbers(digest, label, arrays, "<i8")
    elif pa.types.is_boolean(kind):
        _hash_numbers(
            digest, label, [pc.fill_null(a, False) if a.null_count else a for a in arrays], "<u1"
        )
    else:  # pragma: no cover - the schema has no other type
        raise AssertionError(f"cannot hash a column of type {kind}")


def _content_sha256(
    grid: SpectralGrid,
    values: NDArray[np.float32],
    columns: pa.Table,
    footer: bytes,
    sections: Mapping[str, bytes],
    names: Sequence[str] = _RECORD_NAMES,
) -> str:
    """SHA-256 of the pack's content (``docs/physics/materials.md`` section 6.4).

    The digest covers, as framed parts: a domain string; the canonical JSON of the footer
    without ``content_sha256``; the canonical JSON of each section; the grid (float64 little
    endian); every record column in file order, as logical content (strings as int64 lengths
    then UTF-8 bytes, numbers little endian, lists as row lengths then the flattened items,
    a validity part where a column has nulls); and the values (float32 little endian, C order).
    ``names`` are the record columns hashed, in file order: all of them for the current format,
    those of format 2.0 to check a file of that version.
    """
    digest = hashlib.sha256()
    _part(digest, "domain", len(_HASH_DOMAIN), [_HASH_DOMAIN])
    _part(digest, "footer", len(footer), [footer])
    for name in _SECTIONS:
        _part(digest, name, len(sections[name]), [sections[name]])
    wavelength = np.ascontiguousarray(grid.wavelength_nm, dtype="<f8")
    _part(digest, "grid", wavelength.nbytes, [wavelength.tobytes()])
    nullable_of = {name: nullable for name, _, nullable in _RECORD_COLUMNS}
    for name in names:
        _hash_column(digest, name, columns.column(name), nullable=nullable_of[name])
    block = np.ascontiguousarray(values, dtype="<f4").reshape(-1)
    # The buffer itself, not .tobytes(): no copy of a possibly very large array.
    _part(digest, "values", block.nbytes, [block.view(np.uint8)])
    return digest.hexdigest()


# ---------------------------------------------------------------------------- invariants


def _check_values(block: NDArray[np.float32], has_missing: NDArray[np.bool_], ids: Any) -> None:
    """Values in [0, 1] or NaN, and NaN exactly where the record says ``has_missing``.

    ``ids`` is indexable by row and gives the spectrum id, to name the first offending spectrum.
    """
    if block.size:
        # fmin/fmax ignore NaN and need no temporary copy of the array (a pack can be
        # hundreds of megabytes); an all-NaN array gives NaN and passes, as it should.
        low, high = np.fmin.reduce(block, axis=None), np.fmax.reduce(block, axis=None)
        if not (np.isnan(low) or (low >= 0.0 and high <= 1.0)):
            with np.errstate(invalid="ignore"):
                bad = int(np.argmax(((block < 0.0) | (block > 1.0)).any(axis=1)))
            raise MaterialPackFormatError(
                f"spectrum {ids[bad]!r}: pack values must lie in [0, 1] (or be NaN)"
            )
    has_nan = np.isnan(block).any(axis=1)
    if not np.array_equal(has_nan, has_missing):
        bad = int(np.argmax(has_nan != has_missing))
        raise MaterialPackFormatError(
            f"spectrum {ids[bad]!r}: has_missing is {bool(has_missing[bad])} but its values "
            f"{'hold' if has_nan[bad] else 'hold no'} NaN: the missing-value fields and the "
            "NaN in the values must agree"
        )


def _check_columns(table: pa.Table) -> None:
    """Column-level invariants of the record columns (any encoding): no nulls where the
    record has none, finite numbers, and the parts of each range column of one length."""
    for name, kind, nullable in _RECORD_COLUMNS:
        column = table.column(name)
        if not nullable and column.null_count:
            raise MaterialPackFormatError(f"column {name!r} has nulls")
        leaf = kind.value_type if pa.types.is_list(kind) else kind
        if pa.types.is_floating(leaf):
            for chunk in column.chunks:
                flat = chunk.flatten() if pa.types.is_list(kind) else chunk
                if flat.null_count and pa.types.is_list(kind):
                    raise MaterialPackFormatError(f"column {name!r} has null items")
                numbers = np.asarray(pc.fill_null(flat, 0.0).to_numpy(zero_copy_only=False))
                if not np.isfinite(numbers).all():
                    raise MaterialPackFormatError(f"column {name!r} has a non-finite number")
        elif pa.types.is_list(kind) and any(chunk.flatten().null_count for chunk in column.chunks):
            raise MaterialPackFormatError(f"column {name!r} has null items")
    for field_name, parts in _RANGE_COLUMNS.items():
        first = np.asarray(pc.list_value_length(table.column(parts[0][0]).combine_chunks()))
        for part_name, _ in parts[1:]:
            other = np.asarray(pc.list_value_length(table.column(part_name).combine_chunks()))
            if not np.array_equal(first, other):
                raise MaterialPackFormatError(
                    f"columns of {field_name!r} ({parts[0][0]!r} and {part_name!r}) hold lists "
                    "of different lengths"
                )


def _check_new_fields(table: pa.Table, values: NDArray[np.float32]) -> None:
    """The fields of format 2.1.0 agree with each other and with the values: the tier is the
    one the geometry gives, the scale is a known one, the two resampling counts add up to the
    number of finite values and agree with the bin-mean share, and the point-value ranges are
    recorded in order, or not at all (a pack read from format 2.0)."""
    ids = table.column("spectrum_id").to_pylist()
    geometry = table.column("geometry").to_pylist()
    for row, (tier, scale) in enumerate(
        zip(
            table.column("reflectance_tier").to_pylist(),
            table.column("scale").to_pylist(),
            strict=True,
        )
    ):
        if tier != reflectance_tier(geometry[row]):
            raise MaterialPackFormatError(
                f"spectrum {ids[row]!r}: reflectance_tier {tier!r} is not "
                f"{reflectance_tier(geometry[row])!r}, the tier of geometry {geometry[row]!r}"
            )
        if scale not in SCALES:
            raise MaterialPackFormatError(
                f"spectrum {ids[row]!r}: scale {scale!r} is not one of {list(SCALES)}"
            )
    finite = np.isfinite(values).sum(axis=1) if values.size else np.zeros(len(ids), dtype=np.int64)
    bins = np.asarray(table.column("bin_mean_count").to_numpy(), dtype=np.int64)
    points = np.asarray(table.column("point_value_count").to_numpy(), dtype=np.int64)
    ratio = np.asarray(table.column("step_ratio").to_numpy(), dtype=np.float64)
    bad = (bins < 0) | (points < 0) | (bins + points != finite)
    if bad.any():
        row = int(np.argmax(bad))
        raise MaterialPackFormatError(
            f"spectrum {ids[row]!r}: bin_mean_count {int(bins[row])} + point_value_count "
            f"{int(points[row])} must equal its {int(finite[row])} finite values"
        )
    share = np.where(finite > 0, bins / np.maximum(finite, 1), 0.0)
    off = np.abs(share - ratio) > 1e-9
    if off.any():
        row = int(np.argmax(off))
        raise MaterialPackFormatError(
            f"spectrum {ids[row]!r}: step_ratio {ratio[row]!r} is not the bin-mean share "
            f"{share[row]!r} of its counts"
        )
    recorded = np.asarray(table.column("point_ranges_recorded").to_numpy(zero_copy_only=False))
    low = table.column("point_value_low_nm").combine_chunks()
    high = table.column("point_value_high_nm").combine_chunks()
    counts = np.asarray(pc.list_value_length(low).to_numpy(zero_copy_only=False))
    if (~recorded.astype(bool) & (counts > 0)).any():
        raise MaterialPackFormatError("point value ranges are present where they are not recorded")
    for index in np.flatnonzero(recorded.astype(bool) & (counts > 0)):
        row = int(index)
        lows, highs = low[row].values.to_numpy(), high[row].values.to_numpy()
        if not (np.all(lows < highs) and np.all(highs[:-1] <= lows[1:])):
            raise MaterialPackFormatError(
                f"spectrum {ids[row]!r}: point value ranges must be increasing, disjoint "
                "and non-empty"
            )
        if points[row] == 0:
            raise MaterialPackFormatError(
                f"spectrum {ids[row]!r}: has point value ranges but no point values"
            )


# ---------------------------------------------------------------------------- lazy records


def _records_table(records: Sequence[SpectrumRecord]) -> pa.Table:
    """The record columns as one dense Arrow table."""
    columns: dict[str, pa.Array] = {}
    for name in _STRING_COLUMNS:
        columns[name] = pa.array([getattr(r, name) for r in records], pa.string())
    columns["dataset_id"] = pa.array([r.dataset_id for r in records], pa.string())
    columns["measurement_instrument_type"] = pa.array(
        [r.measurement_instrument_type for r in records], pa.string()
    )
    columns["license_basis"] = pa.array(
        [list(r.license_basis) for r in records], pa.list_(pa.string())
    )
    for name in _FLOAT_COLUMNS:
        columns[name] = pa.array([getattr(r, name) for r in records], pa.float64())
    for name in _INT_COLUMNS:
        columns[name] = pa.array([getattr(r, name) for r in records], pa.int64())
    for name in _OPTIONAL_FLOAT_COLUMNS:
        columns[name] = pa.array([getattr(r, name) for r in records], pa.float64())
    for name, parts in _RANGE_COLUMNS.items():
        for position, (column, kind) in enumerate(parts):
            columns[column] = pa.array(
                [[item[position] for item in (getattr(r, name) or ())] for r in records],
                pa.list_(kind),
            )
    columns["has_missing"] = pa.array([r.has_missing for r in records], pa.bool_())
    columns["simulated"] = pa.array([r.simulated for r in records], pa.bool_())
    columns["point_ranges_recorded"] = pa.array(
        [r.point_value_ranges_nm is not None for r in records], pa.bool_()
    )
    return pa.table([columns[name] for name in _RECORD_NAMES], names=list(_RECORD_NAMES))


def _decode_records(table: pa.Table, start: int, stop: int) -> list[SpectrumRecord]:
    data = {
        name: table.column(name).slice(start, stop - start).to_pylist() for name in _RECORD_NAMES
    }
    records = []
    for row in range(stop - start):
        item: dict[str, Any] = {
            name: data[name][row]
            for name in (
                *_STRING_COLUMNS,
                *_FLOAT_COLUMNS,
                *_INT_COLUMNS,
                *_OPTIONAL_FLOAT_COLUMNS,
                "dataset_id",
                "measurement_instrument_type",
                "has_missing",
                "simulated",
            )
        }
        item["license_basis"] = tuple(data["license_basis"][row])
        for name, parts in _RANGE_COLUMNS.items():
            item[name] = tuple(zip(*(data[column][row] for column, _ in parts), strict=True))
        if not data["point_ranges_recorded"][row]:
            item["point_value_ranges_nm"] = None
        records.append(SpectrumRecord(**item))
    return records


class _Records(Sequence[SpectrumRecord]):
    """The pack's records as a read-only sequence, built from the Arrow columns in pieces of
    ``_SLICE`` rows when first used (a loaded pack of 25,000 spectra creates no Python record
    objects until you look at one). Equal to any sequence of equal records."""

    __slots__ = ("_items", "_table")

    def __init__(self, table: pa.Table, items: Sequence[SpectrumRecord] | None = None) -> None:
        self._table = table
        self._items: list[SpectrumRecord | None] = (
            list(items) if items is not None else [None] * table.num_rows
        )

    def __len__(self) -> int:
        return len(self._items)

    @overload
    def __getitem__(self, index: int) -> SpectrumRecord: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[SpectrumRecord, ...]: ...
    def __getitem__(self, index: int | slice) -> SpectrumRecord | tuple[SpectrumRecord, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        row = range(len(self))[index]
        item = self._items[row]
        if item is None:
            start = row // _SLICE * _SLICE
            stop = min(start + _SLICE, len(self))
            for offset, record in enumerate(_decode_records(self._table, start, stop)):
                if self._items[start + offset] is None:
                    self._items[start + offset] = record
            item = self._items[row]
        if item is None:  # pragma: no cover - the piece decoded above holds this row
            raise IndexError(row)
        return item

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or isinstance(other, str | bytes):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other, strict=True))

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"<{len(self)} spectrum records>"


# ---------------------------------------------------------------------------- the pack

#: Footer keys, in the order a reader expects (``content_sha256`` is added last).
_FOOTER_KEYS: Final = (
    "pack_format_version",
    "software",
    "created",
    "grid_wavelength_nm",
    "selection",
    "required_coverage_nm",
    "licence_policy",
    "processing",
    "class_rules",
    "licences_included",
)
#: Metadata keys derived from the sources, never stored.
_DERIVED_KEYS: Final = ("licence_definitions", "citations")


def _derived_views(sources: object) -> dict[str, Any] | None:
    """``licence_definitions`` and ``citations`` as derived from the sources' footers, or None
    if the sources are not in the recorded shape."""
    try:
        definitions: dict[str, Any] = {}
        citations: dict[str, Any] = {}
        for source in sources:  # type: ignore[attr-defined]
            footer = source["footer"]
            collection = footer["collection"]
            definitions[source["collection_id"]] = collection.get("license_refs", {})
            citations[source["collection_id"]] = {
                "collection": collection["citation"],
                "datasets": {
                    key: dataset.get("citation")
                    for key, dataset in sorted(footer.get("datasets", {}).items())
                },
            }
    except (KeyError, TypeError, AttributeError):
        return None
    return {"licence_definitions": definitions, "citations": citations}


class MaterialPack:
    """An immutable set of spectra on one grid, grouped into material classes.

    Build one with :func:`orss.materials.build_pack` or read one with :meth:`load`.

    Invariants (checked on construction and on load): spectra are sorted by id and ids are
    unique; ``values`` has shape ``(n_spectra, grid.size)``, float32, every value in [0, 1]
    or NaN; a spectrum has NaN if and only if its record says ``has_missing``. A spectrum with
    NaN is partly measured: see :attr:`SpectrumRecord.measured_ranges_nm`.

    Attributes:
        grid: the pack grid.
        values: read-only float32 array ``(n_spectra, grid.size)``.
        records: one :class:`SpectrumRecord` per row of ``values`` (a read-only sequence; the
            objects are created when first used).
    """

    __slots__ = (
        "_classes",
        "_columns",
        "_core_json",
        "_digest",
        "_index",
        "_missing",
        "_sections",
        "grid",
        "records",
        "values",
    )

    grid: SpectralGrid
    values: NDArray[np.float32]
    records: Sequence[SpectrumRecord]
    _columns: pa.Table
    _core_json: str
    _sections: dict[str, bytes]
    _digest: str
    _missing: NDArray[np.bool_]
    _classes: dict[str, tuple[int, ...]]
    _index: dict[str, int]

    def __init__(
        self,
        grid: SpectralGrid,
        values: NDArray[np.float32],
        records: Sequence[SpectrumRecord],
        metadata: Mapping[str, Any],
    ) -> None:
        records = tuple(records)
        array = np.array(values, dtype=np.float32, copy=True)
        if array.ndim != 2 or array.shape != (len(records), grid.size):
            raise MaterialPackFormatError(
                f"values must have shape ({len(records)}, {grid.size}), got {array.shape}"
            )
        ids = [r.spectrum_id for r in records]
        if any(a >= b for a, b in itertools.pairwise(ids)):
            raise MaterialPackFormatError("spectra must be sorted by id with no duplicates")
        flags = np.array([r.has_missing for r in records], dtype=bool)
        _check_values(array, flags, ids)
        columns = _records_table(records)
        _check_columns(columns)
        _check_new_fields(columns, array)
        array.flags.writeable = False
        core, sections = self._split_metadata(grid, metadata)
        self._assemble(grid, array, columns, core, sections, flags, _Records(columns, records))

    @staticmethod
    def _split_metadata(
        grid: SpectralGrid, metadata: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """The footer part and the canonical JSON of each section; every piece stored once."""
        meta = dict(metadata)
        stored_grid = meta.pop("grid_wavelength_nm", None)
        if stored_grid is not None and not np.array_equal(
            np.asarray(stored_grid, dtype=np.float64), grid.wavelength_nm
        ):
            raise MaterialPackFormatError("metadata grid_wavelength_nm differs from the grid")
        sections = {name: _canonical_json(meta.pop(name, None)) for name in _SECTIONS}
        derived = _derived_views(json.loads(sections["sources"]))
        meta.pop("class_dataset_shares", None)  # derived from the records, never stored
        for key in _DERIVED_KEYS:
            given = meta.pop(key, None)
            if given is not None and derived is not None and given != derived[key]:
                raise MaterialPackFormatError(
                    f"metadata {key!r} disagrees with the sources' footers it is derived from"
                )
        meta.pop("content_sha256", None)
        meta["grid_wavelength_nm"] = grid.wavelength_nm.tolist()
        return meta, sections

    def _assemble(
        self,
        grid: SpectralGrid,
        array: NDArray[np.float32],
        columns: pa.Table,
        core: dict[str, Any],
        sections: dict[str, bytes],
        missing: NDArray[np.bool_],
        records: Sequence[SpectrumRecord],
        digest: str | None = None,
    ) -> None:
        footer = _canonical_json(core)
        computed = _content_sha256(grid, array, columns, footer, sections)
        if digest is not None and digest != computed:
            raise MaterialPackFormatError(
                "content checksum mismatch: the file was modified or corrupted"
            )
        core = {**core, "content_sha256": computed}
        ids = columns.column("spectrum_id").to_pylist()
        names = columns.column("class_name").to_pylist()
        classes: dict[str, list[int]] = {}
        for row, name in enumerate(names):
            classes.setdefault(name, []).append(row)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "values", array)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "_columns", columns)
        object.__setattr__(self, "_core_json", _canonical_json(core).decode("utf-8"))
        object.__setattr__(self, "_sections", sections)
        object.__setattr__(self, "_digest", computed)
        object.__setattr__(self, "_missing", missing)
        object.__setattr__(self, "_index", {sid: row for row, sid in enumerate(ids)})
        object.__setattr__(
            self, "_classes", {name: tuple(rows) for name, rows in sorted(classes.items())}
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("MaterialPack is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("MaterialPack is immutable")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MaterialPack):
            return NotImplemented
        return (
            self._digest == other._digest
            and self._core_json == other._core_json
            and self._sections == other._sections
        )

    def __hash__(self) -> int:
        return hash(self._digest)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[PackSpectrum]:
        for row, record in enumerate(self.records):
            yield PackSpectrum(record, self.values[row])

    def __repr__(self) -> str:
        return (
            f"MaterialPack(n_spectra={len(self)}, n_classes={len(self._classes)}, "
            f"grid={self.grid!r})"
        )

    @property
    def metadata(self) -> dict[str, Any]:
        """The pack-level record (a fresh copy): grid, selection, policy, processing, class
        rules, sources with their footers, licence definitions and citations (derived from the
        sources), ``class_dataset_shares`` (per class, the number and share of its spectra
        from each dataset, derived from the records), exclusion report, software version,
        ``created`` and ``content_sha256``.
        Parses the sections each time it is called."""
        data: dict[str, Any] = json.loads(self._core_json)
        for name in _SECTIONS:
            value = json.loads(self._sections[name])
            if value is not None:
                data[name] = value
        derived = _derived_views(data.get("sources"))
        if derived is not None and "sources" in data:
            data.update(derived)
        data["class_dataset_shares"] = class_dataset_shares(self.records)
        return data

    @property
    def content_sha256(self) -> str:
        """SHA-256 over the grid, values, records and metadata: equal content, equal hash.

        An unkeyed hash: it detects accidental corruption and identifies content for
        provenance; it does **not** prove that nobody edited and re-hashed the pack."""
        return self._digest

    @property
    def exclusions(self) -> ExclusionReport:
        """Every spectrum left out, with its reason code (parsed from the stored report each
        time; empty if the pack carries none)."""
        report = json.loads(self._sections["exclusions"])
        if report is None:
            return ExclusionReport.from_entries([])
        return ExclusionReport.from_dict(report)

    @property
    def ids(self) -> tuple[str, ...]:
        """Spectrum ids, sorted."""
        return tuple(self._index)

    @property
    def classes(self) -> tuple[str, ...]:
        """Material class names, sorted."""
        return tuple(self._classes)

    @property
    def is_render_ready(self) -> bool:
        """True if no spectrum has a NaN value (every value is then in [0, 1])."""
        return not bool(self._missing.any())

    def members(self, class_name: str) -> tuple[str, ...]:
        """Ids of the spectra in a class, sorted.

        Raises:
            UnknownMaterialClassError: no such class.
        """
        return tuple(self.records[row].spectrum_id for row in self._rows(class_name))

    def _rows(self, class_name: str) -> tuple[int, ...]:
        try:
            return self._classes[class_name]
        except (KeyError, TypeError):
            raise UnknownMaterialClassError(
                f"no material class {class_name!r}; classes: {list(self._classes)}"
            ) from None

    def get(self, spectrum_id: str) -> PackSpectrum:
        """The spectrum with this id.

        Raises:
            UnknownSpectrumError: no such id in the pack.
        """
        try:
            row = self._index[spectrum_id]
        except (KeyError, TypeError):
            raise UnknownSpectrumError(f"no spectrum {spectrum_id!r} in this pack") from None
        return PackSpectrum(self.records[row], self.values[row])

    def sample(self, class_name: str, rng: np.random.Generator) -> PackSpectrum:
        """Draw one spectrum of a class uniformly at random.

        The draw is ``members[rng.integers(len(members))]`` over the class's ids in sorted
        order, so the same generator state gives the same spectrum. The spectrum may be only
        partly measured: check :attr:`PackSpectrum.has_missing` (its values are NaN where it
        is not measured); :meth:`render_ready` leaves such spectra out.

        Args:
            class_name: a name from :attr:`classes`.
            rng: the caller's generator; no global random state is used.

        Raises:
            TypeError: ``rng`` is not a ``numpy.random.Generator``.
            UnknownMaterialClassError: no such class.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng must be a numpy.random.Generator, e.g. numpy.random.default_rng(seed); "
                f"got {type(rng).__name__}"
            )
        rows = self._rows(class_name)
        row = rows[int(rng.integers(len(rows)))]
        return PackSpectrum(self.records[row], self.values[row])

    def for_run(
        self,
        grid: SpectralGrid,
        needed: BandSet | Sequence[tuple[float, float]],
        *,
        leave_out_nm: Sequence[tuple[float, float]] = (),
        fill: FillPolicy | str | None = None,
    ) -> RunView:
        """The spectra of this pack usable for one run, on the run's grid.

        A spectrum is used only if it is measured over **every needed wavelength**: at every
        pack grid point and every run grid point whose bin overlaps a needed range, its value
        is finite. Others are skipped and counted per class
        (:attr:`RunView.skipped_by_class`); the make-up of each class by dataset before and
        after is :attr:`RunView.composition`.

        Values are on ``grid``. If ``grid`` equals the pack grid they are the pack's values,
        unchanged. Otherwise each is resampled from the pack grid by the package's per-point
        rule (:func:`orss.materials.processing.resample_to_grid`: the mean over the run bin
        where the pack resolves it, else the linear interpolation at the run wavelength, never
        extrapolated).

        **Guarantee:** inside the needed ranges (``needed`` minus ``leave_out_nm``) every value
        of every spectrum is finite and in [0, 1]. Outside them a value may be NaN, and
        :attr:`RunView.has_missing_outside_needed` says so. A renderer that needs a finite
        reflectance at every transfer wavelength (ADR-0001) must pass ``fill=``: the choice is
        explicit and every filled range is recorded (``docs/physics/materials.md`` 6.9).

        Args:
            grid: the run's spectral grid (nm).
            needed: the wavelengths the run needs: ``(low_nm, high_nm)`` pairs, or a
                :class:`orss.core.BandSet`, whose needed ranges are each band's
                ``support_nm`` (the response's full support, not its FWHM).
            leave_out_nm: ranges to leave out of ``needed``, for example the opaque
                water-vapour bands (:func:`orss.materials.opaque_water_vapour_ranges_nm`).
                A spectrum missing only there is kept.
            fill: None (default), or ``"nearest"`` / :attr:`FillPolicy.NEAREST`: hold the
                nearest measured value at every NaN outside the needed ranges.

        Returns:
            A :class:`RunView` (immutable).

        Raises:
            InvalidRunRequestError: invalid arguments; nothing needed; a needed range
                outside the pack grid or the run grid.
        """
        from orss.materials.runview import make_run_view

        return make_run_view(self, grid, needed, leave_out_nm=leave_out_nm, fill=fill)

    def render_ready(self) -> MaterialPack:
        """The pack without spectra that contain NaN: every value finite and in [0, 1].

        Spectra left out are added to the exclusion report with reason ``unfilled_gap``.
        Returns ``self`` if there is nothing to remove.
        """
        if self.is_render_ready:
            return self
        keep = [row for row, r in enumerate(self.records) if not r.has_missing]
        dropped = [
            Exclusion(
                r.spectrum_id,
                r.collection_id,
                ReasonCode.UNFILLED_GAP,
                r.license,
                f"partly measured ({r.measured_fraction:.3f} of the pack range; missing "
                + ", ".join(f"{a:.6g}-{b:.6g} nm {why}" for a, b, why in r.missing_ranges[:6])
                + "); left out of the render-ready view, which allows no NaN",
            )
            for r in self.records
            if r.has_missing
        ]
        meta = self.metadata
        report = ExclusionReport.from_entries([*self.exclusions.entries, *dropped])
        meta["exclusions"] = report.to_dict()
        kept = [self.records[row] for row in keep]
        if "licences_included" in meta:  # the recorded counts must agree with the kept records
            meta["licences_included"] = dict(sorted(Counter(r.license for r in kept).items()))
        return MaterialPack(self.grid, self.values[keep], kept, meta)

    # ------------------------------------------------------------------ storage

    def _file_tables(self) -> tuple[pa.Table, list[pa.Table]]:
        """The spectrum rows and the one-row section tables, in the file schema."""
        dense = self._columns
        record_schema = pa.schema([pa.field(n, t) for n, t, _ in _RECORD_COLUMNS])
        if not dense.schema.equals(record_schema):  # a loaded pack keeps strings as dictionaries
            dense = dense.cast(record_schema)
        n = len(self)
        offsets = pa.array(np.arange(n + 1, dtype=np.int64) * self.grid.size, pa.int32())
        flat = pa.array(self.values.reshape(-1), type=pa.float32())
        arrays: dict[str, pa.Array | pa.ChunkedArray] = {
            name: dense.column(name) for name in _RECORD_NAMES
        }
        arrays["values"] = pa.ListArray.from_arrays(offsets, flat)
        arrays["section_name"] = pa.nulls(n, pa.string())
        arrays["section_data"] = pa.nulls(n, pa.binary())
        spectra = pa.table([arrays[name] for name in _FILE_NAMES], schema=_FILE_SCHEMA)
        sections = []
        for name in _SECTIONS:
            one: dict[str, pa.Array] = {
                field.name: pa.nulls(1, field.type) for field in _FILE_SCHEMA
            }
            one["section_name"] = pa.array([name], pa.string())
            one["section_data"] = pa.array([self._sections[name]], pa.binary())
            sections.append(pa.table([one[n] for n in _FILE_NAMES], schema=_FILE_SCHEMA))
        return spectra, sections

    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
        """Write the pack to one Parquet file, atomically.

        The file is written to a hidden temporary sibling (``.name.<random>.tmp``), flushed and
        synchronised, then given its final name without ever replacing a file that appeared
        meanwhile: with ``overwrite=False`` by a hard link (which fails if the name exists, so
        of several processes saving to one name exactly one wins), with ``overwrite=True`` by
        an atomic rename. On any failure the temporary file is removed and an existing target
        is untouched.

        Args:
            path: target file, conventionally ``*.parquet``.
            overwrite: replace an existing regular file.

        Returns:
            The path written.

        Raises:
            PackExistsError: the file exists and ``overwrite`` is False.
            PackWriteError: any file-system failure (missing directory, the target is a
                directory or a symbolic link, permissions, a full disk); the original
                ``OSError`` is ``__cause__``.
        """
        target = Path(path)
        spectra, sections = self._file_tables()
        footer = self._core_json
        row_group_size = _ROW_GROUP

        def write(handle: BinaryIO) -> None:
            writer = pq.ParquetWriter(
                handle,
                _FILE_SCHEMA,
                compression="zstd",
                use_dictionary=["class_name", "collection_id", "geometry", "license"],
                column_encoding={"values.list.element": "BYTE_STREAM_SPLIT"},
                write_statistics=False,  # unchecked by load, so not written
                store_schema=False,  # the Arrow schema would repeat the footer: stored once
                write_page_checksum=True,
            )
            writer.add_key_value_metadata({PACK_FOOTER_KEY: footer})
            with writer:
                if spectra.num_rows:
                    writer.write_table(spectra, row_group_size=row_group_size)
                for section in sections:
                    writer.write_table(section)

        _atomic_write(target, write, overwrite=overwrite)
        return target

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        policy: LicencePolicy | None = None,
        limits: PackLimits = DEFAULT_PACK_LIMITS,
    ) -> MaterialPack:
        """Read a pack written by :meth:`save`, refusing a file that is oversized, malformed or
        not self-consistent.

        What is checked, in order, with :class:`MaterialPackFormatError` (or a subclass)
        naming the file:

        1. *Limits* (``limits``): footer size, rows, grid points, value bytes, section, string
           and list sizes, from the footer and column metadata, before any data is decoded
           (:class:`PackLimitError` names the limit).
        2. *Structure*: a Parquet file with exactly the documented columns and types, the one
           footer key, no unknown footer or metadata keys; format version (same major as
           this reader, minor not greater: :class:`PackVersionError`); a valid grid; Parquet
           page checksums; values in [0, 1] or NaN with NaN exactly where ``has_missing``;
           sorted unique ids; finite numbers; the exclusion report parses with consistent
           totals.
        3. *Content hash*: the SHA-256 recorded in the footer equals the one computed over
           everything the API returns. This detects accidental corruption. It is not tamper
           protection: whoever edits a pack can recompute it.
        4. *Consistency that does not trust the hash*: every record's licence is re-decided by
           the pack's recorded policy (with its pinned ``LicenseRef-`` definitions) against
           the stored licence definitions: a spectrum the policy does not admit, or whose
           ``license_basis`` differs from the policy's answer, is refused
           (:class:`PackLicenceError`); a recorded policy named like a built-in policy must
           not admit anything the built-in does not; the recorded licence counts, citations
           and source files agree with the records; no id is both in the pack and in the
           exclusion report; and per collection, spectra plus exclusions equal the rows of the
           source recorded in ``sources``.
        5. *Your policy*, if ``policy`` is given: every record must also be admitted by it.

        What it does **not** check: that the file is the one a trusted party wrote (anyone can
        build a self-consistent pack), that ``sources`` match the collection files they name
        (no such file is read), or the truth of a recorded custom policy.

        Args:
            path: the file.
            policy: a policy the caller insists on; ``None`` trusts the recorded one.
            limits: bounds on the file; :data:`TIGHT_PACK_LIMITS` for untrusted input.

        Raises:
            MaterialPackFormatError: not a pack, malformed, hash mismatch or inconsistent.
            PackVersionError: another major version or a greater minor version.
            PackLimitError: over a limit.
            PackLicenceError: a licence the recorded policy (or ``policy``) does not admit.
        """
        if policy is not None and not isinstance(policy, LicencePolicy):
            raise TypeError(f"policy must be a LicencePolicy or None, got {type(policy).__name__}")
        if not isinstance(limits, PackLimits):
            raise TypeError(f"limits must be a PackLimits, got {type(limits).__name__}")
        try:
            return _load(cls, path, policy, limits)
        except MaterialPackFormatError as exc:
            exc.args = (f"{path}: {exc.args[0]}", *exc.args[1:])
            raise
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
            OverflowError,
            RecursionError,
            InvalidGridError,
            pa.ArrowException,
        ) as exc:
            raise MaterialPackFormatError(f"{path}: malformed pack: {exc!r}") from exc
        except OSError as exc:
            raise MaterialPackFormatError(f"{path}: not a readable Parquet file: {exc}") from exc


# ---------------------------------------------------------------------------- saving


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(directory, flags)
    except OSError:  # pragma: no cover - platform dependent
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)


def _check_target(target: Path, *, overwrite: bool) -> None:
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode):
        raise PackWriteError(f"refusing to write through the symbolic link {str(target)!r}")
    if not stat.S_ISREG(info.st_mode):
        raise PackWriteError(
            f"{str(target)!r} exists and is not a regular file (a directory?); "
            "give the name of the pack file"
        )
    if not overwrite:
        raise PackExistsError(f"{target} exists; pass overwrite=True to replace it")


def _commit(temporary: Path, target: Path, *, overwrite: bool) -> None:
    if overwrite:
        _check_target(target, overwrite=True)
        temporary.replace(target)
        return
    try:
        os.link(temporary, target)
    except FileExistsError:
        _check_target(target, overwrite=False)  # a directory or symlink: its own error
        raise PackExistsError(f"{target} exists; pass overwrite=True to replace it") from None
    except OSError as exc:
        if exc.errno not in (
            errno.EPERM,
            errno.ENOTSUP,
            errno.EOPNOTSUPP,
            errno.EXDEV,
            errno.ENOSYS,
        ):
            raise
        # A file system without hard links: not atomic against another creator of the name.
        _check_target(target, overwrite=False)
        temporary.rename(target)
        return
    with contextlib.suppress(OSError):  # committed already; a stray temporary is only clutter
        temporary.unlink()


def _atomic_write(target: Path, write: Callable[[BinaryIO], None], *, overwrite: bool) -> None:
    """Write through a hidden temporary sibling; see :meth:`MaterialPack.save`."""
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        _check_target(target, overwrite=overwrite)
        fd = os.open(temporary, flags | getattr(os, "O_BINARY", 0), 0o666)
    except OSError as exc:
        if isinstance(exc, OrssError):
            raise
        raise PackWriteError(f"cannot write {str(target)!r}: {exc}") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        _commit(temporary, target, overwrite=overwrite)
    except BaseException as exc:
        with contextlib.suppress(OSError):
            temporary.unlink()
        if isinstance(exc, OrssError) or not isinstance(exc, OSError | pa.ArrowException):
            raise
        raise PackWriteError(f"cannot write {str(target)!r}: {exc}") from exc
    _fsync_directory(target.parent)


# ---------------------------------------------------------------------------- loading


def _limit(name: str, value: int, bound: int, what: str) -> None:
    if value > bound:
        raise PackLimitError(
            f"{what} is {value}; the limit {name} is {bound} (pass a larger PackLimits to "
            "load if you trust this file)",
            limit=name,
            value=value,
            bound=bound,
        )


def _read_footer_length(path: str | os.PathLike[str], limits: PackLimits) -> None:
    with Path(path).open("rb") as handle:
        size = handle.seek(0, os.SEEK_END)
        if size < 12:
            raise MaterialPackFormatError(
                f"not a readable Parquet file: only {size} bytes (a pack is larger than that)"
            )
        handle.seek(size - 8)
        tail = handle.read(8)
    if tail[4:] != b"PAR1":
        raise MaterialPackFormatError(
            "not a readable Parquet file: it does not end with the Parquet magic bytes PAR1 "
            "(truncated or not Parquet)"
        )
    footer_length = struct.unpack("<I", tail[:4])[0]
    if footer_length > size - 12:
        raise MaterialPackFormatError(
            "not a readable Parquet file: the footer length exceeds the file (truncated)"
        )
    _limit("max_footer_bytes", footer_length, limits.max_footer_bytes, "the Parquet footer")


def _parse_footer(raw: bytes) -> dict[str, Any]:
    def refuse(token: str) -> Any:
        raise ValueError(f"{token} is not valid JSON")

    footer = json.loads(raw.decode("utf-8"), parse_constant=refuse)
    if not isinstance(footer, dict):
        raise MaterialPackFormatError(
            f"the footer must be a JSON object, got {type(footer).__name__}"
        )
    return footer


def _check_version(footer: Mapping[str, Any]) -> int:
    """Check the declared version; return its minor version (the layout to read it with)."""
    declared: Any = footer.get("pack_format_version")
    reader = PACK_FORMAT_VERSION
    match = _VERSION_PATTERN.fullmatch(declared) if isinstance(declared, str) else None
    if match is None:
        raise PackVersionError(
            f"pack_format_version {declared!r} is not MAJOR.MINOR.PATCH; this ORSS reads "
            f"{_READ_MAJOR}.0.0 to {_READ_MAJOR}.{_READ_MINOR}.x (it writes {reader})",
            file_version=str(declared),
            reader_version=reader,
        )
    major, minor = int(match.group(1)), int(match.group(2))
    if major != _READ_MAJOR:
        raise PackVersionError(
            f"pack_format_version {declared} has major version {major}; this ORSS "
            f"(format {reader}) reads only major version {_READ_MAJOR}: rebuild the pack with "
            "this ORSS, or read it with the ORSS that wrote it",
            file_version=str(declared),
            reader_version=reader,
        )
    if minor > _READ_MINOR:
        raise PackVersionError(
            f"pack_format_version {declared} has minor version {minor}, newer than "
            f"{_READ_MINOR}, the newest this ORSS (format {reader}) reads: it may carry fields "
            "this reader would ignore or misread; upgrade ORSS",
            file_version=str(declared),
            reader_version=reader,
        )
    return minor


def _check_footer_keys(footer: Mapping[str, Any]) -> None:
    expected = {*_FOOTER_KEYS, "content_sha256"}
    unknown = sorted(set(footer) - expected)
    if unknown:
        raise MaterialPackFormatError(
            f"unknown footer keys {unknown}; a pack of format {PACK_FORMAT_VERSION} has "
            f"exactly {sorted(expected)}"
        )
    missing = sorted(expected - set(footer))
    if missing:
        raise MaterialPackFormatError(f"footer keys missing: {missing}")


def _grid_of(footer: Mapping[str, Any], limits: PackLimits) -> SpectralGrid:
    wavelengths = footer["grid_wavelength_nm"]
    if not isinstance(wavelengths, list):
        raise MaterialPackFormatError("grid_wavelength_nm must be a list of numbers")
    _limit("max_grid_points", len(wavelengths), limits.max_grid_points, "the grid")
    if not all(isinstance(w, int | float) and not isinstance(w, bool) for w in wavelengths):
        raise MaterialPackFormatError("grid_wavelength_nm must contain only numbers")
    try:
        return SpectralGrid(np.asarray(wavelengths, dtype=np.float64))
    except InvalidGridError as exc:
        raise MaterialPackFormatError(f"the pack grid is not valid: {exc}") from exc


def _row_bound(limits: PackLimits, grid_points: int) -> int:
    """The most bytes one spectrum can occupy, uncompressed, if every string and list is at its
    limit: values, the 19 string columns, the two string lists, eleven numeric lists, 16 numbers."""
    text = limits.max_string_bytes + 16
    lists = limits.max_list_length
    return 8 * grid_points + 19 * text + 2 * lists * text + 11 * lists * 16 + 16 * 16 + 4096


def _chunk_checks(
    md: Any, limits: PackLimits, grid_points: int, layout: _Layout
) -> tuple[list[int], int]:
    """Check the footer's row-group metadata against ``limits`` before any page is read; return
    the rows of each spectrum row group and the number of spectrum rows.

    Only the row-group level of the metadata is used (rows, ``total_byte_size`` which is the sum
    of the uncompressed column-chunk sizes, number of column chunks), never the per-column-chunk
    objects: in pyarrow 26 building one for a corrupted footer can abort the process.
    """
    groups = md.num_row_groups
    spectrum_groups = groups - len(_SECTIONS)
    if spectrum_groups < 0:  # pragma: no cover - needs a footer no writer makes; fuzzed
        raise MaterialPackFormatError(
            f"the file has {groups} row groups; a pack has its spectra and {len(_SECTIONS)} "
            "section row groups"
        )
    if md.num_columns != len(
        layout.leaf_paths
    ):  # pragma: no cover - needs a footer no writer makes; fuzzed
        raise MaterialPackFormatError(
            f"the file has {md.num_columns} columns; a pack has {len(layout.leaf_paths)}"
        )
    leaves = [md.schema.column(i).path for i in range(md.num_columns)]
    if leaves != list(layout.leaf_paths):
        raise MaterialPackFormatError(
            f"the Parquet columns are {leaves}; expected {list(layout.leaf_paths)} "
            "(unknown or reordered column)"
        )
    rows_of: list[int] = []
    total = 0
    per_row = _row_bound(limits, grid_points)
    for index in range(groups):
        group = md.row_group(index)
        rows, size = group.num_rows, group.total_byte_size
        is_section = index >= spectrum_groups
        if group.num_columns != len(
            layout.leaf_paths
        ):  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise MaterialPackFormatError(
                f"row group {index} has {group.num_columns} column chunks; a pack has "
                f"{len(layout.leaf_paths)}"
            )
        if is_section:
            if rows != 1:  # pragma: no cover - needs a footer no writer makes; fuzzed
                raise MaterialPackFormatError(f"section row group {index} must have one row")
            _limit(
                "max_section_bytes",
                size,
                limits.max_section_bytes + 4096,
                f"section row group {index} ({_SECTIONS[index - spectrum_groups]!r})",
            )
            continue
        if rows < 1:  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise MaterialPackFormatError(f"row group {index} is empty")
        total += rows
        rows_of.append(rows)
        _limit("max_rows", total, limits.max_rows, "the pack's number of spectra")
        _limit(
            "max_value_bytes",
            total * grid_points * 4,
            limits.max_value_bytes,
            f"the decoded values ({total} spectra x {grid_points} points x 4 bytes)",
        )
        bound = rows * per_row + 65536
        if size > bound:  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise PackLimitError(
                f"row group {index} ({rows} spectra) declares {size} uncompressed bytes; with "
                f"max_string_bytes {limits.max_string_bytes}, max_list_length "
                f"{limits.max_list_length} and {grid_points} grid points it could hold at most "
                f"{bound}: a string or list is over its limit (max_record_bytes bounds the "
                "decoded metadata of the whole pack)",
                limit="max_record_bytes",
                value=size,
                bound=bound,
            )
    return rows_of, total


def _check_schema(pf: pq.ParquetFile, layout: _Layout) -> None:
    schema = pf.schema_arrow
    if schema.names != list(layout.file_names):
        unknown = sorted(set(schema.names) - set(layout.file_names))
        missing = sorted(set(layout.file_names) - set(schema.names))
        raise MaterialPackFormatError(
            f"the columns are not those of a pack: unknown {unknown}, missing {missing}; "
            f"expected, in order: {list(layout.file_names)}"
        )
    for field in schema:
        expected = layout.file_schema.field(field.name).type
        if field.type != expected:
            raise MaterialPackFormatError(
                f"column {field.name!r} has type {field.type}; expected {expected}"
            )


def _string_chunks(column: pa.ChunkedArray) -> Iterator[pa.Array]:
    """The dictionary arrays holding a string column's values (a list column's items)."""
    for chunk in column.chunks:
        yield chunk.flatten() if pa.types.is_list(chunk.type) else chunk


def _check_group_sizes(
    table: pa.Table, limits: PackLimits, used: list[int], layout: _Layout
) -> None:
    """Exact size checks on a decoded row group; strings are still dictionaries."""
    for name, kind, _ in layout.record_columns:
        column = table.column(name)
        if pa.types.is_list(kind):
            for chunk in column.chunks:
                if len(chunk):
                    longest = int(pc.max(pc.list_value_length(chunk)).as_py())
                    _limit(
                        "max_list_length", longest, limits.max_list_length, f"a list in {name!r}"
                    )
        leaf = kind.value_type if pa.types.is_list(kind) else kind
        if pa.types.is_string(leaf):
            for items in _string_chunks(column):
                if not pa.types.is_dictionary(items.type):  # pragma: no cover - read_dictionary
                    items = items.dictionary_encode()
                dictionary = items.dictionary
                if len(dictionary):
                    lengths = np.asarray(
                        pc.binary_length(dictionary).to_numpy(zero_copy_only=False), dtype=np.int64
                    )
                    _limit(
                        "max_string_bytes",
                        int(lengths.max()),
                        limits.max_string_bytes,
                        f"a string in {name!r}",
                    )
                    indices = np.asarray(
                        pc.fill_null(items.indices, 0).to_numpy(zero_copy_only=False)
                    )
                    valid = np.asarray(items.is_valid().to_numpy(zero_copy_only=False))
                    used[0] += int(lengths[indices[valid]].sum())
        else:
            used[0] += 8 * (
                column.length()
                + sum(len(c.flatten()) for c in column.chunks if pa.types.is_list(c.type))
            )
        _limit("max_record_bytes", used[0], limits.max_record_bytes, "the decoded metadata columns")


def _read_sections(
    pf: pq.ParquetFile, first_group: int, limits: PackLimits, layout: _Layout
) -> dict[str, bytes]:
    sections: dict[str, bytes] = {}
    for offset, expected in enumerate(_SECTIONS):
        table = pf.read_row_group(first_group + offset, use_threads=False)
        for name in layout.file_names:
            if name not in ("section_name", "section_data") and table.column(name).null_count != 1:
                raise MaterialPackFormatError(
                    f"section row group {first_group + offset} has a value in {name!r}"
                )
        label = table.column("section_name").to_pylist()[0]
        blob = table.column("section_data").to_pylist()[0]
        if label != expected or not isinstance(blob, bytes):
            raise MaterialPackFormatError(
                f"section row group {first_group + offset} is {label!r}; expected {expected!r}"
            )
        _limit("max_section_bytes", len(blob), limits.max_section_bytes, f"section {expected!r}")
        sections[expected] = blob
    return sections


def _parse_section(name: str, blob: bytes) -> Any:
    try:
        value = json.loads(blob.decode("utf-8"))
        if _canonical_json(value) != blob:  # pragma: no cover - the hash covers these bytes
            raise MaterialPackFormatError(f"section {name!r} is not canonical JSON")
    except (UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, MaterialPackFormatError):
            raise
        raise MaterialPackFormatError(f"section {name!r} is not valid JSON: {exc}") from exc
    return value


def _read_data(
    pf: pq.ParquetFile, rows_of: list[int], grid_points: int, limits: PackLimits, layout: _Layout
) -> tuple[NDArray[np.float32], pa.Table]:
    total = sum(rows_of)
    values = np.empty((total, grid_points), dtype=np.float32)
    tables = []
    used = [0]
    row = 0
    for index, rows in enumerate(rows_of):
        group = pf.read_row_group(index, use_threads=False)
        if group.num_rows != rows:  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise MaterialPackFormatError(
                f"row group {index} has {group.num_rows} rows; expected {rows}"
            )
        for name in ("section_name", "section_data"):
            if (
                group.column(name).null_count != rows
            ):  # pragma: no cover - needs a footer no writer makes; fuzzed
                raise MaterialPackFormatError(f"row group {index} has a value in {name!r}")
        column = group.column("values").combine_chunks()
        if column.null_count or column.values.null_count:
            raise MaterialPackFormatError("values must be non-null list<float32> without nulls")
        offsets = np.asarray(column.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
        if not (np.diff(offsets) == grid_points).all():
            raise MaterialPackFormatError("values length differs from the grid")
        flat = column.flatten().to_numpy(zero_copy_only=False)
        block = flat.reshape(rows, grid_points)
        values[row : row + rows] = block
        record_table = group.select(list(layout.record_names))
        _check_group_sizes(record_table, limits, used, layout)
        flags = np.asarray(
            record_table.column("has_missing").combine_chunks().to_numpy(zero_copy_only=False),
            dtype=bool,
        )
        _check_values(
            values[row : row + rows], flags, record_table.column("spectrum_id").to_pylist()
        )
        tables.append(record_table)
        row += rows
    if tables:
        table = pa.concat_tables(tables)
    else:
        table = pa.table(
            [pa.array([], t) for _, t, _ in layout.record_columns],
            names=list(layout.record_names),
        )
    return values, table


_BUILT_IN_POLICIES: Final = {p.name: p for p in (COMMERCIAL_REDISTRIBUTABLE, ANY_STATED)}


def _policy_excess(stored: LicencePolicy, built_in: LicencePolicy) -> list[str]:
    """What ``stored`` admits that the built-in policy of the same name does not."""
    excess = []
    if stored.admit_any_stated and not built_in.admit_any_stated:
        excess.append("admit_any_stated is true")
    if not built_in.admit_any_stated:
        excess += [f"allowed {key!r}" for key in sorted(stored.allowed - built_in.allowed)]
        for key, pin in sorted(stored.allowed_refs.items()):
            reviewed = built_in.allowed_refs.get(key)
            if reviewed is None or reviewed.to_dict() != pin.to_dict():
                excess.append(f"allowed_refs {key!r} (not the reviewed definition)")
    return excess


def _decide(
    policy: LicencePolicy, licence: str, definitions: Mapping[str, Any], spectrum_id: str
) -> LicenceDecision:
    try:
        return policy.decide(licence, definitions)
    except LicenceSyntaxError as exc:
        raise PackLicenceError(
            f"spectrum {spectrum_id!r}: its license {licence!r} is not a valid SPDX "
            f"expression: {exc}",
            spectrum_id=spectrum_id,
        ) from exc


def _verify_consistency(
    footer: Mapping[str, Any],
    sources: Any,
    exclusions: Any,
    table: pa.Table,
    caller_policy: LicencePolicy | None,
) -> None:
    """Checks that do not depend on trusting the content hash (see :meth:`MaterialPack.load`)."""
    if not isinstance(sources, list) or not sources:
        raise MaterialPackFormatError("sources must be a non-empty list")
    by_collection: dict[str, Mapping[str, Any]] = {}
    for position, source in enumerate(sources):
        shape = {"file_name", "sha256", "collection_id", "format_version", "num_rows", "footer"}
        if not isinstance(source, dict) or set(source) != shape:
            raise MaterialPackFormatError(
                f"sources[{position}] must be an object with exactly the keys {sorted(shape)}"
            )
        collection_id = source["collection_id"]
        if not isinstance(collection_id, str) or collection_id in by_collection:
            raise MaterialPackFormatError(
                f"sources[{position}] has a missing or repeated collection_id"
            )
        by_collection[collection_id] = source
    derived = _derived_views(sources)
    if derived is None:
        raise MaterialPackFormatError("sources[].footer does not have the OpenSpecLib footer shape")
    definitions = derived["licence_definitions"]
    citations = derived["citations"]

    try:
        stored = LicencePolicy.from_dict(footer["licence_policy"])
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise MaterialPackFormatError(f"licence_policy is not a valid policy: {exc!r}") from exc
    built_in = _BUILT_IN_POLICIES.get(stored.name)
    if built_in is not None:
        excess = _policy_excess(stored, built_in)
        if excess:
            raise MaterialPackFormatError(
                f"the recorded licence policy is named {stored.name!r} but admits more than "
                f"the built-in policy of that name: {'; '.join(excess)}"
            )

    ids = table.column("spectrum_id").to_pylist()
    collections = table.column("collection_id").to_pylist()
    licences = table.column("license").to_pylist()
    bases = [tuple(b) for b in table.column("license_basis").to_pylist()]
    datasets = table.column("dataset_id").to_pylist()
    cited = table.column("citation").to_pylist()
    files = table.column("source_file").to_pylist()

    seen: set[tuple[Any, ...]] = set()
    seen_caller: set[tuple[str, str]] = set()
    seen_citation: set[tuple[Any, ...]] = set()
    for row, spectrum_id in enumerate(ids):
        collection_id, licence, basis = collections[row], licences[row], bases[row]
        if collection_id not in by_collection:
            raise MaterialPackFormatError(
                f"spectrum {spectrum_id!r} is from collection {collection_id!r}, which is not "
                f"in sources {sorted(by_collection)}"
            )
        key = (collection_id, licence, basis)
        if key not in seen:
            decision = _decide(stored, licence, definitions[collection_id], spectrum_id)
            if not decision.admitted:
                raise PackLicenceError(
                    f"spectrum {spectrum_id!r} (license {licence!r}) is not admitted by the "
                    f"pack's recorded policy {stored.name!r}: {decision.detail}",
                    spectrum_id=spectrum_id,
                )
            if decision.basis != basis:
                raise PackLicenceError(
                    f"spectrum {spectrum_id!r}: the recorded license_basis {list(basis)} differs "
                    f"from {list(decision.basis)}, which the recorded policy {stored.name!r} "
                    f"gives for license {licence!r}",
                    spectrum_id=spectrum_id,
                )
            seen.add(key)
        if caller_policy is not None and (collection_id, licence) not in seen_caller:
            decision = _decide(caller_policy, licence, definitions[collection_id], spectrum_id)
            if not decision.admitted:
                raise PackLicenceError(
                    f"spectrum {spectrum_id!r} (license {licence!r}) is not admitted by the "
                    f"policy {caller_policy.name!r} passed to load: {decision.detail}",
                    spectrum_id=spectrum_id,
                )
            seen_caller.add((collection_id, licence))
        citation_key = (collection_id, datasets[row], cited[row])
        if citation_key not in seen_citation:
            expected = _expected_citation(citations[collection_id], datasets[row])
            if cited[row] != expected:
                raise MaterialPackFormatError(
                    f"spectrum {spectrum_id!r}: its citation differs from the one the sources "
                    f"record for collection {collection_id!r}, dataset {datasets[row]!r}"
                )
            seen_citation.add(citation_key)
        if files[row] != by_collection[collection_id]["file_name"]:
            raise MaterialPackFormatError(
                f"spectrum {spectrum_id!r}: source_file {files[row]!r} is not the file "
                f"{by_collection[collection_id]['file_name']!r} recorded for {collection_id!r}"
            )

    counts = Counter(licences)
    if dict(sorted(counts.items())) != footer["licences_included"]:
        raise MaterialPackFormatError(
            "licences_included disagrees with the records' licences: "
            f"records give {dict(sorted(counts.items()))}, the footer says "
            f"{footer['licences_included']!r}"
        )
    _verify_accounting(exclusions, by_collection, ids, collections)


def _expected_citation(recorded: Mapping[str, Any], dataset_id: str | None) -> str:
    if dataset_id is not None:
        citation = recorded["datasets"].get(dataset_id)
        if isinstance(citation, str) and citation.strip():
            return citation
    collection: str = recorded["collection"]
    return collection


def _verify_accounting(
    exclusions: Any,
    by_collection: Mapping[str, Mapping[str, Any]],
    ids: list[str],
    collections: list[str],
) -> None:
    excluded = {entry[0] for entry in exclusions["entries"]}
    clash = sorted(excluded & set(ids))
    if clash:
        raise MaterialPackFormatError(
            f"spectrum {clash[0]!r} is both in the pack and in the exclusion report"
        )
    per_collection = Counter(collections)
    per_excluded = Counter(entry[1] for entry in exclusions["entries"])
    for collection_id, source in by_collection.items():
        rows = source["num_rows"]
        have = per_collection.get(collection_id, 0) + per_excluded.get(collection_id, 0)
        if have != rows:
            raise MaterialPackFormatError(
                f"collection {collection_id!r}: {per_collection.get(collection_id, 0)} spectra "
                f"plus {per_excluded.get(collection_id, 0)} exclusions is {have}, but its source "
                f"has {rows} rows: spectra or exclusion-report entries were added or removed"
            )
    stray = sorted(set(per_excluded) - set(by_collection))
    if stray:
        raise MaterialPackFormatError(
            f"the exclusion report names collection {stray[0]!r}, which is not in sources"
        )


def _upgrade(
    table: pa.Table,
    values: NDArray[np.float32],
    footer: dict[str, Any],
    blobs: Mapping[str, bytes],
    grid: SpectralGrid,
    layout: _Layout,
) -> tuple[pa.Table, dict[str, Any]]:
    """Read a pack of an older minor version as the current one.

    The recorded hash is first checked against the old encoding (the columns of that version).
    The new columns are then filled from what the old file holds: the tier from the geometry;
    the two resampling counts from the bin-mean share and the number of finite values; the
    scale ``"unknown"`` (the instrument type was not recorded), no instrument type, no
    ``simulated`` flag, no bandpass, and no point-value ranges (``point_ranges_recorded`` is
    False). The footer's version becomes the current one, so the upgraded pack has the
    current content hash, not the file's. Raises if the old hash does not match.
    """
    stored = footer["content_sha256"]
    core = {k: v for k, v in footer.items() if k != "content_sha256"}
    computed = _content_sha256(
        grid, values, table, _canonical_json(core), blobs, names=layout.record_names
    )
    if stored != computed:
        raise MaterialPackFormatError(
            "content checksum mismatch: the file was modified or corrupted"
        )
    n = table.num_rows
    finite = np.isfinite(values).sum(axis=1).astype(np.int64) if n else np.zeros(0, dtype=np.int64)
    ratio = np.asarray(table.column("step_ratio").to_numpy(), dtype=np.float64)
    bins = np.rint(ratio * finite).astype(np.int64)
    geometry = table.column("geometry").to_pylist()
    empty = pa.array([[] for _ in range(n)], pa.list_(pa.float64()))
    new: dict[str, pa.Array | pa.ChunkedArray] = {
        "reflectance_tier": pa.array([reflectance_tier(g) for g in geometry], pa.string()),
        "scale": pa.array(["unknown"] * n, pa.string()),
        "measurement_instrument_type": pa.nulls(n, pa.string()),
        "bin_mean_count": pa.array(bins, pa.int64()),
        "point_value_count": pa.array(finite - bins, pa.int64()),
        "bandpass_fwhm_nm": pa.nulls(n, pa.float64()),
        "point_value_low_nm": empty,
        "point_value_high_nm": empty,
        "simulated": pa.nulls(n, pa.bool_()),
        "point_ranges_recorded": pa.array([False] * n, pa.bool_()),
    }
    columns = [
        table.column(name) if name in table.column_names else new[name] for name in _RECORD_NAMES
    ]
    upgraded = {**footer, "pack_format_version": PACK_FORMAT_VERSION}
    upgraded["content_sha256"] = "0" * 64  # replaced: the pack hashes its own new content
    return pa.table(columns, names=list(_RECORD_NAMES)), upgraded


def _load(
    cls: type[MaterialPack],
    path: str | os.PathLike[str],
    policy: LicencePolicy | None,
    limits: PackLimits,
) -> MaterialPack:
    _read_footer_length(path, limits)
    thrift_limit = min(limits.max_footer_bytes, 1_000_000)
    try:
        pf = pq.ParquetFile(
            path,
            thrift_string_size_limit=limits.max_footer_bytes,
            thrift_container_size_limit=thrift_limit,
            page_checksum_verification=True,
        )
    except pa.ArrowException as exc:
        raise MaterialPackFormatError(f"not a readable Parquet file: {exc}") from exc
    md = pf.metadata
    keys = md.metadata or {}
    raw = keys.get(PACK_FOOTER_KEY)
    if raw is None:
        raise MaterialPackFormatError("no 'orss_material_pack' footer")
    other = sorted(k.decode("utf-8", "replace") for k in keys if k != PACK_FOOTER_KEY)
    if other:
        raise MaterialPackFormatError(f"unknown footer key-value entries {other}")
    footer = _parse_footer(raw)
    layout = _LAYOUTS[_check_version(footer)]
    _check_footer_keys(footer)
    grid = _grid_of(footer, limits)
    _check_schema(pf, layout)
    rows_of, _ = _chunk_checks(md, limits, grid.size, layout)
    pf = pq.ParquetFile(
        path,
        metadata=md,
        read_dictionary=list(layout.dictionary_paths),
        page_checksum_verification=True,
    )
    values, table = _read_data(pf, rows_of, grid.size, limits, layout)
    blobs = _read_sections(pf, len(rows_of), limits, layout)
    if layout.minor < _READ_MINOR:
        table, footer = _upgrade(table, values, footer, blobs, grid, layout)
    _check_columns(table)
    ids = table.column("spectrum_id").to_pylist()
    if any(a >= b for a, b in itertools.pairwise(ids)):
        raise MaterialPackFormatError("spectra must be sorted by id with no duplicates")
    stored = footer["content_sha256"]
    if not isinstance(stored, str):
        raise MaterialPackFormatError("content_sha256 must be a string")
    core = {k: v for k, v in footer.items() if k != "content_sha256"}
    if layout.minor < _READ_MINOR:
        stored = None  # verified by _upgrade against the file's own encoding
    values.flags.writeable = False
    missing = np.asarray(
        table.column("has_missing").combine_chunks().to_numpy(zero_copy_only=False), dtype=bool
    )
    pack = object.__new__(cls)
    pack._assemble(
        grid,
        values,
        table,
        core,
        blobs,
        missing,
        _Records(table),
        digest=stored,
    )
    _check_new_fields(table, values)  # after the checksum: a change is reported as one
    sources = _parse_section("sources", blobs["sources"])
    exclusions = _parse_section("exclusions", blobs["exclusions"])
    if exclusions is None:
        raise MaterialPackFormatError("the pack has no exclusion report")
    ExclusionReport.from_dict(exclusions)
    _verify_consistency(footer, sources, exclusions, table, policy)
    return pack
