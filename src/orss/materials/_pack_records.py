"""Records of a pack: the per-spectrum metadata and the lazily built record sequence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, overload

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from orss.materials._pack_schema import (
    FLOAT_COLUMNS,
    INT_COLUMNS,
    OPTIONAL_FLOAT_COLUMNS,
    RANGE_COLUMNS,
    RECORD_NAMES,
    SLICE,
    STRING_COLUMNS,
)
from orss.materials.tiers import reflectance_tier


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

    @property
    def missing_ranges_nm(self) -> tuple[tuple[float, float, str], ...]:
        """``(low_nm, high_nm, reason)`` of each range of the source marked missing (the
        wavelength unit is in the name; :attr:`missing_ranges` is the same value under the name
        the dataclass field still has until ``build.py`` constructs records with
        ``missing_ranges_nm=``)."""
        return self.missing_ranges

    @property
    def clip_ranges_nm(self) -> tuple[tuple[float, float, int], ...]:
        """``(first_nm, last_nm, sign)`` of each run of clipped pack values (see
        :attr:`missing_ranges_nm` for why :attr:`clip_ranges` still exists)."""
        return self.clip_ranges


_UNIT_NAMES: Final = {"missing_ranges_nm": "missing_ranges", "clip_ranges_nm": "clip_ranges"}
_generated_init = SpectrumRecord.__init__


def _init_with_unit_names(self: SpectrumRecord, *args: Any, **kwargs: Any) -> None:
    """Accept the keyword names ``missing_ranges_nm`` and ``clip_ranges_nm`` (units in names,
    CLAUDE.md) for the fields that are still stored as ``missing_ranges`` and ``clip_ranges``:
    ``build.py`` is not in this work package's scope, and mypy checks its calls against the
    dataclass fields, so the fields keep their names until it constructs records with the new
    ones. The record columns of the pack file already carry ``_nm``."""
    for new, old in _UNIT_NAMES.items():
        if new in kwargs:
            if old in kwargs:
                raise TypeError(f"give {new!r}, not both it and {old!r}")
            kwargs[old] = kwargs.pop(new)
    _generated_init(self, *args, **kwargs)


_init_with_unit_names.__doc__ = _generated_init.__doc__
SpectrumRecord.__init__ = _init_with_unit_names  # type: ignore[method-assign]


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


def records_table(records: Sequence[SpectrumRecord]) -> pa.Table:
    """The record columns as one dense Arrow table."""
    columns: dict[str, pa.Array] = {}
    for name in STRING_COLUMNS:
        columns[name] = pa.array([getattr(r, name) for r in records], pa.string())
    columns["dataset_id"] = pa.array([r.dataset_id for r in records], pa.string())
    columns["measurement_instrument_type"] = pa.array(
        [r.measurement_instrument_type for r in records], pa.string()
    )
    columns["license_basis"] = pa.array(
        [list(r.license_basis) for r in records], pa.list_(pa.string())
    )
    for name in FLOAT_COLUMNS:
        columns[name] = pa.array([getattr(r, name) for r in records], pa.float64())
    for name in INT_COLUMNS:
        columns[name] = pa.array([getattr(r, name) for r in records], pa.int64())
    for name in OPTIONAL_FLOAT_COLUMNS:
        columns[name] = pa.array([getattr(r, name) for r in records], pa.float64())
    for name, parts in RANGE_COLUMNS.items():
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
    return pa.table([columns[name] for name in RECORD_NAMES], names=list(RECORD_NAMES))


def decode_records(table: pa.Table, start: int, stop: int) -> list[SpectrumRecord]:
    data = {
        name: table.column(name).slice(start, stop - start).to_pylist() for name in RECORD_NAMES
    }
    records = []
    for row in range(stop - start):
        item: dict[str, Any] = {
            name: data[name][row]
            for name in (
                *STRING_COLUMNS,
                *FLOAT_COLUMNS,
                *INT_COLUMNS,
                *OPTIONAL_FLOAT_COLUMNS,
                "dataset_id",
                "measurement_instrument_type",
                "has_missing",
                "simulated",
            )
        }
        item["license_basis"] = tuple(data["license_basis"][row])
        for name, parts in RANGE_COLUMNS.items():
            item[name] = tuple(zip(*(data[column][row] for column, _ in parts), strict=True))
        if not data["point_ranges_recorded"][row]:
            item["point_value_ranges_nm"] = None
        records.append(SpectrumRecord(**item))
    return records


class Records(Sequence[SpectrumRecord]):
    """The pack's records as a read-only sequence, built from the Arrow columns in pieces of
    ``SLICE`` rows when first used (a loaded pack of 25,000 spectra creates no Python record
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
            start = row // SLICE * SLICE
            stop = min(start + SLICE, len(self))
            for offset, record in enumerate(decode_records(self._table, start, stop)):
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
