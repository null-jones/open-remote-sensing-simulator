"""The material pack: spectra on one grid, grouped into classes, with full provenance.

Storage is one Parquet file (``docs/physics/materials.md`` section 6): one row per spectrum
with its metadata and provenance columns and its values on the pack grid
(``list<float32>``), and a JSON footer under the key ``orss_material_pack`` holding the
grid, selection, licence policy, processing options, class rules, the sources (file name,
SHA-256, complete OpenSpecLib footer with licence definitions and citations), the exclusion
report, the software version and a SHA-256 of the whole content, checked on load.

A spectrum may be only partly measured (WP-1.3e): its values are NaN where missing, its record
lists the measured ranges, the missing ranges with reasons, the filled ranges and the clipping.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.errors import (
    InvalidGridError,
    MaterialPackFormatError,
    PackExistsError,
    UnknownMaterialClassError,
    UnknownSpectrumError,
)
from orss.materials.report import Exclusion, ExclusionReport, ReasonCode

__all__ = [
    "PACK_FOOTER_KEY",
    "PACK_FORMAT_VERSION",
    "MaterialPack",
    "PackSpectrum",
    "SpectrumRecord",
]

PACK_FOOTER_KEY: Final = b"orss_material_pack"
PACK_FORMAT_VERSION: Final = "1.1.0"
_ROW_GROUP: Final = 250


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
        resampling: ``"interpolate"`` or ``"rebin"``.
        step_ratio: pack grid's smallest step / ``source_max_step_nm``.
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
)
_FLOAT_COLUMNS: Final = (
    "source_min_nm",
    "source_max_nm",
    "step_ratio",
    "source_max_step_nm",
    "measured_fraction",
    "clip_max_excursion",
)
_OPTIONAL_FLOAT_COLUMNS: Final = ("noise_sigma_median", "noise_sigma_max")
_INT_COLUMNS: Final = ("source_samples", "clipped_samples")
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
}


def _canonical_json(data: object) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _record_json(record: SpectrumRecord) -> dict[str, Any]:
    return asdict(record)


def _content_sha256(
    grid: SpectralGrid,
    values: NDArray[np.float32],
    records: Sequence[SpectrumRecord],
    metadata: Mapping[str, Any],
) -> str:
    digest = hashlib.sha256()
    digest.update(_canonical_json({k: v for k, v in metadata.items() if k != "content_sha256"}))
    digest.update(_canonical_json([_record_json(r) for r in records]))
    digest.update(np.ascontiguousarray(grid.wavelength_nm, dtype="<f8").tobytes())
    # The buffer itself, not .tobytes(): no copy of a possibly very large array.
    digest.update(np.ascontiguousarray(values, dtype="<f4").reshape(-1).view(np.uint8))
    return digest.hexdigest()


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
        records: one :class:`SpectrumRecord` per row of ``values``.
    """

    __slots__ = ("_classes", "_index", "_metadata_json", "grid", "records", "values")

    grid: SpectralGrid
    values: NDArray[np.float32]
    records: tuple[SpectrumRecord, ...]
    _metadata_json: str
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
        missing = np.isnan(array).any(axis=1)
        if array.size:
            # fmin/fmax ignore NaN and need no temporary copy of the array (a pack can be
            # hundreds of megabytes); an all-NaN array gives NaN and passes, as it should.
            low, high = np.fmin.reduce(array, axis=None), np.fmax.reduce(array, axis=None)
            if not (np.isnan(low) or (low >= 0.0 and high <= 1.0)):
                raise MaterialPackFormatError("pack values must lie in [0, 1] (or be NaN)")
        flags = np.array([r.has_missing for r in records], dtype=bool)
        if not np.array_equal(missing, flags):
            raise MaterialPackFormatError("has_missing does not match the NaN in the values")
        array.flags.writeable = False
        meta = dict(metadata)
        meta["content_sha256"] = _content_sha256(grid, array, records, meta)
        classes: dict[str, list[int]] = {}
        for row, record in enumerate(records):
            classes.setdefault(record.class_name, []).append(row)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "values", array)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "_metadata_json", _canonical_json(meta).decode("utf-8"))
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
        return self.content_sha256 == other.content_sha256 and self._metadata_json == (
            other._metadata_json
        )

    def __hash__(self) -> int:
        return hash(self.content_sha256)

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
        rules, sources with checksums and footers, licence definitions, citations, exclusion
        report, software version, ``created`` and ``content_sha256``."""
        data: dict[str, Any] = json.loads(self._metadata_json)
        return data

    @property
    def content_sha256(self) -> str:
        """SHA-256 over the grid, values, records and metadata: equal content, equal hash."""
        digest: str = json.loads(self._metadata_json)["content_sha256"]
        return digest

    @property
    def exclusions(self) -> ExclusionReport:
        """Every spectrum left out, with its reason code."""
        return ExclusionReport.from_dict(self.metadata["exclusions"])

    @property
    def ids(self) -> tuple[str, ...]:
        """Spectrum ids, sorted."""
        return tuple(r.spectrum_id for r in self.records)

    @property
    def classes(self) -> tuple[str, ...]:
        """Material class names, sorted."""
        return tuple(self._classes)

    @property
    def is_render_ready(self) -> bool:
        """True if no spectrum has a NaN value (every value is then in [0, 1])."""
        return not any(r.has_missing for r in self.records)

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
        return MaterialPack(self.grid, self.values[keep], [self.records[row] for row in keep], meta)

    # ------------------------------------------------------------------ storage

    def _table(self) -> pa.Table:
        columns: dict[str, pa.Array] = {}
        records = self.records
        for name in _STRING_COLUMNS:
            columns[name] = pa.array([getattr(r, name) for r in records], pa.string())
        columns["dataset_id"] = pa.array([r.dataset_id for r in records], pa.string())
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
                    [[item[position] for item in getattr(r, name)] for r in records],
                    pa.list_(kind),
                )
        columns["has_missing"] = pa.array([r.has_missing for r in records], pa.bool_())
        flat = pa.array(self.values.reshape(-1), type=pa.float32())
        columns["values"] = pa.FixedSizeListArray.from_arrays(flat, self.grid.size)
        table = pa.table(columns)
        return table.replace_schema_metadata({PACK_FOOTER_KEY: self._metadata_json.encode()})

    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
        """Write the pack to one Parquet file, atomically (temporary sibling, then rename).

        Args:
            path: target file, conventionally ``*.parquet``.
            overwrite: replace an existing file.

        Returns:
            The path written.

        Raises:
            PackExistsError: the file exists and ``overwrite`` is False.
        """
        target = Path(path)
        if target.exists() and not overwrite:
            raise PackExistsError(f"{target} exists; pass overwrite=True to replace it")
        handle, temporary = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        os.close(handle)
        try:
            pq.write_table(
                self._table(),
                temporary,
                row_group_size=_ROW_GROUP,
                compression="zstd",
                use_dictionary=["class_name", "collection_id", "geometry", "license"],
                column_encoding={"values.list.element": "BYTE_STREAM_SPLIT"},
                write_statistics=["spectrum_id"],
            )
            Path(temporary).replace(target)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> MaterialPack:
        """Read a pack written by :meth:`save`, checking its structure and content hash.

        Raises:
            MaterialPackFormatError: not a pack, a newer pack format, missing or mistyped
                columns, values outside [0, 1], or a content checksum mismatch.
        """
        try:
            table = pq.read_table(path)
        except (pa.ArrowException, OSError) as exc:
            raise MaterialPackFormatError(f"{path}: not a readable Parquet file: {exc}") from exc
        raw = (table.schema.metadata or {}).get(PACK_FOOTER_KEY)
        if raw is None:
            raise MaterialPackFormatError(f"{path}: no 'orss_material_pack' footer")
        try:
            meta = json.loads(raw.decode("utf-8"))
            return cls._from_parts(table, meta)
        except MaterialPackFormatError as exc:
            raise MaterialPackFormatError(f"{path}: {exc}") from exc
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            InvalidGridError,
            pa.ArrowException,
        ) as exc:
            raise MaterialPackFormatError(f"{path}: malformed pack: {exc!r}") from exc

    @classmethod
    def _from_parts(cls, table: pa.Table, meta: dict[str, Any]) -> MaterialPack:
        if not isinstance(meta, dict):
            raise MaterialPackFormatError(
                f"the footer must be a JSON object, got {type(meta).__name__}"
            )
        if meta.get("pack_format_version") != PACK_FORMAT_VERSION:
            raise MaterialPackFormatError(
                f"unsupported pack_format_version {meta.get('pack_format_version')!r}; "
                f"this ORSS reads {PACK_FORMAT_VERSION}"
            )
        grid = SpectralGrid(np.asarray(meta["grid_wavelength_nm"], dtype=np.float64))
        n = table.num_rows
        values_column = table.column("values").combine_chunks()
        if pa.types.is_fixed_size_list(values_column.type):
            if values_column.type.list_size != grid.size:
                raise MaterialPackFormatError("values length differs from the grid")
        elif pa.types.is_list(values_column.type) or pa.types.is_large_list(values_column.type):
            lengths = np.asarray(pa.compute.list_value_length(values_column))
            if not (lengths == grid.size).all():
                raise MaterialPackFormatError("values length differs from the grid")
        else:
            raise MaterialPackFormatError(f"values has type {values_column.type}")
        if values_column.null_count or not pa.types.is_float32(values_column.type.value_type):
            raise MaterialPackFormatError("values must be non-null list<float32>")
        flat = values_column.flatten()
        if flat.null_count:
            raise MaterialPackFormatError("values contain nulls")
        values = flat.to_numpy(zero_copy_only=False).reshape(n, grid.size)
        data = {name: table.column(name).to_pylist() for name in table.column_names}
        expected = {f.name for f in fields(SpectrumRecord)}
        records = []
        for row in range(n):
            item: dict[str, Any] = {
                name: data[name][row] for name in (*_STRING_COLUMNS, *_FLOAT_COLUMNS, *_INT_COLUMNS)
            }
            item["dataset_id"] = data["dataset_id"][row]
            item["license_basis"] = tuple(data["license_basis"][row])
            item["has_missing"] = data["has_missing"][row]
            for name in _OPTIONAL_FLOAT_COLUMNS:
                item[name] = data[name][row]
            for name, parts in _RANGE_COLUMNS.items():
                item[name] = tuple(zip(*(data[column][row] for column, _ in parts), strict=True))
            if set(item) != expected:
                raise MaterialPackFormatError("pack columns do not match the record fields")
            records.append(SpectrumRecord(**item))
        stored = meta.get("content_sha256")
        pack = cls(grid, values, records, meta)
        if pack.content_sha256 != stored:
            raise MaterialPackFormatError(
                "content checksum mismatch: the file was modified or corrupted"
            )
        pack.exclusions  # noqa: B018  (parses and cross-checks the exclusion report)
        return pack
