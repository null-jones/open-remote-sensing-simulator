"""The per-run view of a material pack: spectra on the run's own grid, measured over every
wavelength the run needs.

A pack keeps partly measured spectra (NaN where unmeasured) on its own grid. A *run* has its
own spectral grid and a sensor that needs only some wavelengths. :meth:`MaterialPack.for_run`
returns a :class:`RunView`: the spectra measured over **every needed wavelength**, on the
run grid, with the guarantee the renderer relies on. The rules and the decisions behind them
are in ``docs/physics/materials.md`` section 5.3.

**Guarantee.** Within the needed ranges (the requested ranges minus the ones left out), every
value of every spectrum in the view is finite and in [0, 1]. Outside them a value may be NaN,
and the view says so (:attr:`RunView.has_missing_outside_needed`); the caller may opt in to
:attr:`FillPolicy.NEAREST`, which holds the nearest measured value there and records every
range it filled.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from orss.core import BandSet, SpectralGrid
from orss.errors import InvalidRunRequestError, UnknownMaterialClassError, UnknownSpectrumError
from orss.materials._composition import class_dataset_counts
from orss.materials.processing import _grid_ranges, resample_to_grid

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack, PackSpectrum, SpectrumRecord
    from orss.materials.sampling import ClassSampler, SamplingOptions

__all__ = [
    "OPAQUE_WATER_VAPOUR_NM",
    "SKIP_UNMEASURED",
    "FillPolicy",
    "RunView",
    "SkippedSpectrum",
    "opaque_water_vapour_ranges_nm",
]

#: The ranges of strong atmospheric water-vapour absorption left out of a run's needs by
#: default helpers: 1340 to 1460 nm and 1790 to 1960 nm (about 1.38 and 1.88 µm). In them the
#: atmosphere is nearly opaque, so almost no surface-reflected light reaches a sensor and the
#: reflectance of the surface cannot be told from noise; field spectrometers also leave these
#: regions unmeasured or noisy. The limits are the conventional "bad band" windows of
#: hyperspectral products, widened slightly to cover the shoulders of the two absorption bands
#: (B.-C. Gao et al., "Atmospheric correction algorithms for hyperspectral remote sensing data
#: of land and ocean", Remote Sensing of Environment 113 (2009) S17-S24, on the 1.38 and
#: 1.88 µm bands). They are a convention, not a measured property: pass your own ranges for a
#: drier or wetter atmosphere.
OPAQUE_WATER_VAPOUR_NM: Final = ((1340.0, 1460.0), (1790.0, 1960.0))

#: The reason a spectrum is skipped: not measured over every needed wavelength.
SKIP_UNMEASURED: Final = "unmeasured_in_needed_range"

#: Overlap shorter than this (nm) between a grid bin and a needed range does not count.
_OVERLAP_TOL_NM: Final = 1e-6
#: A pack value outside [0, 1] by more than this after resampling is an internal error.
_ROUNDING: Final = 1e-9


def opaque_water_vapour_ranges_nm() -> tuple[tuple[float, float], ...]:
    """The standard ranges to leave out: ``((1340.0, 1460.0), (1790.0, 1960.0))`` nm, the
    water-vapour absorption bands near 1.38 and 1.88 µm (see :data:`OPAQUE_WATER_VAPOUR_NM`)."""
    return OPAQUE_WATER_VAPOUR_NM


class FillPolicy(StrEnum):
    """How to give a value to a wavelength outside the needed ranges that is not measured.

    ``NEAREST`` holds the nearest measured value of the same spectrum (the lower wavelength
    on a tie): constant extrapolation at the ends of the measured range, constant bridging of
    a hole. It is a placeholder so that every value is finite for a renderer that needs a
    finite reflectance at every transfer wavelength (ADR-0001); it is not a measurement and
    is recorded in :attr:`RunView.filled_ranges_nm`.
    """

    NEAREST = "nearest"


@dataclass(frozen=True, slots=True)
class SkippedSpectrum:
    """A spectrum left out of a view.

    Attributes:
        spectrum_id: its id.
        class_name: its class.
        reason: :data:`SKIP_UNMEASURED`.
        ranges_nm: the needed ranges ``(low, high)`` it is not measured over (all of the
            range, or part of it).
    """

    spectrum_id: str
    class_name: str
    reason: str
    ranges_nm: tuple[tuple[float, float], ...]


# ---------------------------------------------------------------------------- ranges


def _pair(item: object, name: str) -> tuple[float, float]:
    if isinstance(item, str | bytes) or not isinstance(item, Iterable):
        raise InvalidRunRequestError(
            f"{name} entries must be (low_nm, high_nm) pairs, got {item!r}"
        )
    pair = tuple(item)
    ok = (
        len(pair) == 2
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in pair)
        and all(math.isfinite(v) for v in pair)
    )
    if not ok:
        raise InvalidRunRequestError(
            f"{name} entries must be (low_nm, high_nm) pairs of finite numbers, got {item!r}"
        )
    low, high = float(pair[0]), float(pair[1])
    if not 0.0 < low < high:
        raise InvalidRunRequestError(
            f"{name} entries must satisfy 0 < low_nm < high_nm, got {item!r}"
        )
    return low, high


def _ranges(value: object, name: str) -> list[tuple[float, float]]:
    if isinstance(value, str | bytes) or not isinstance(value, Iterable):
        raise InvalidRunRequestError(
            f"{name} must be a sequence of (low_nm, high_nm) pairs such as ((450.0, 900.0),), "
            f"got {value!r}"
        )
    return [_pair(item, name) for item in value]


def _merge(ranges: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort and union ranges that overlap or touch."""
    merged: list[tuple[float, float]] = []
    for low, high in sorted(ranges):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def _subtract(
    ranges: Sequence[tuple[float, float]], holes: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """``ranges`` (merged, sorted) with ``holes`` (merged, sorted) removed; empty pieces
    dropped."""
    result: list[tuple[float, float]] = []
    for low, high in ranges:
        start = low
        for hole_low, hole_high in holes:
            if hole_high <= start or hole_low >= high:
                continue
            if hole_low > start:
                result.append((start, hole_low))
            start = max(start, hole_high)
        if start < high:
            result.append((start, high))
    return result


def _needed_ranges(needed: object) -> list[tuple[float, float]]:
    if isinstance(needed, BandSet):
        return [(float(r.support_nm[0]), float(r.support_nm[1])) for r in needed.responses]
    return _ranges(needed, "needed")


def _node_mask(grid: SpectralGrid, ranges: Sequence[tuple[float, float]]) -> NDArray[np.bool_]:
    """The grid nodes whose bin overlaps any of ``ranges`` by more than a rounding tolerance."""
    edges = grid.bin_edges_nm
    lo_edge, hi_edge = edges[:-1], edges[1:]
    mask = np.zeros(grid.size, dtype=bool)
    for low, high in ranges:
        overlap = np.minimum(hi_edge, high) - np.maximum(lo_edge, low)
        mask |= overlap > _OVERLAP_TOL_NM
    return mask


def _fill_nearest(
    values: NDArray[np.float64], wavelength_nm: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Replace NaN in each row by the value at the nearest finite wavelength of the same row
    (the lower one on a tie), in place. Returns the mask of the values filled."""
    filled = np.zeros(values.shape, dtype=bool)
    for row in np.flatnonzero(np.isnan(values).any(axis=1)):
        data = values[row]
        good = np.flatnonzero(np.isfinite(data))
        if good.size == 0:  # pragma: no cover - a usable row has finite needed values
            continue
        bad = np.flatnonzero(np.isnan(data))
        position = np.searchsorted(good, bad)
        left = good[np.clip(position - 1, 0, good.size - 1)]
        right = good[np.clip(position, 0, good.size - 1)]
        use_left = (wavelength_nm[bad] - wavelength_nm[left]) <= (
            wavelength_nm[right] - wavelength_nm[bad]
        )
        data[bad] = data[np.where(use_left, left, right)]
        filled[row, bad] = True
    return filled


# ---------------------------------------------------------------------------- the view


class RunView:
    """The spectra of a pack usable for one run, on the run's grid. Immutable.

    Made by :meth:`MaterialPack.for_run`; read its arguments there. It holds only spectra that
    are measured over every needed wavelength, so a draw never returns a spectrum unusable for
    the run.

    **Guarantee.** For every spectrum and every grid point whose bin overlaps a needed range
    (:attr:`needed_ranges_nm`), the value is finite and in [0, 1]. Elsewhere a value can be NaN
    (:attr:`has_missing_outside_needed`) unless the view was made with
    :attr:`FillPolicy.NEAREST`, which fills every NaN and records where
    (:attr:`filled_ranges_nm`).

    Attributes:
        grid: the run grid.
        values: read-only float32 array ``(n_spectra, grid.size)``, spectra sorted by id.
        records: the pack's :class:`SpectrumRecord` of each row (unchanged: they describe the
            spectrum on the pack grid).
        requested_ranges_nm: the needed wavelengths as asked (merged).
        left_out_ranges_nm: the ranges left out of them (merged).
        needed_ranges_nm: ``requested - left out``: where the guarantee holds.
        measured_ranges_nm: per row, ``(low, high)`` nm of each run of finite values on the run
            grid before any fill, from bin edge to bin edge.
        fill: the fill policy or None.
        filled_ranges_nm: per row, the ranges filled by the policy (empty without one).
        skipped: every pack spectrum left out and why.
        pack_sha256: the ``content_sha256`` of the pack the view was made from.
        same_grid: True if the run grid is the pack grid (values are the pack's, unchanged).
    """

    __slots__ = (
        "_classes",
        "_index",
        "_pack_counts",
        "fill",
        "filled_ranges_nm",
        "grid",
        "left_out_ranges_nm",
        "measured_ranges_nm",
        "needed_ranges_nm",
        "pack_sha256",
        "records",
        "requested_ranges_nm",
        "same_grid",
        "skipped",
        "values",
    )

    grid: SpectralGrid
    values: NDArray[np.float32]
    records: tuple[SpectrumRecord, ...]
    requested_ranges_nm: tuple[tuple[float, float], ...]
    left_out_ranges_nm: tuple[tuple[float, float], ...]
    needed_ranges_nm: tuple[tuple[float, float], ...]
    measured_ranges_nm: tuple[tuple[tuple[float, float], ...], ...]
    fill: FillPolicy | None
    filled_ranges_nm: tuple[tuple[tuple[float, float], ...], ...]
    skipped: tuple[SkippedSpectrum, ...]
    pack_sha256: str
    same_grid: bool
    _classes: dict[str, tuple[int, ...]]
    _index: dict[str, int]
    _pack_counts: dict[str, dict[str, int]]

    def __init__(
        self,
        *,
        grid: SpectralGrid,
        values: NDArray[np.float32],
        records: Sequence[SpectrumRecord],
        requested_ranges_nm: Sequence[tuple[float, float]],
        left_out_ranges_nm: Sequence[tuple[float, float]],
        needed_ranges_nm: Sequence[tuple[float, float]],
        measured_ranges_nm: Sequence[Sequence[tuple[float, float]]],
        fill: FillPolicy | None,
        filled_ranges_nm: Sequence[Sequence[tuple[float, float]]],
        skipped: Sequence[SkippedSpectrum],
        pack_sha256: str,
        same_grid: bool,
        pack_counts: Mapping[str, Mapping[str, int]],
    ) -> None:
        array = np.array(values, dtype=np.float32, copy=True)
        array.flags.writeable = False
        classes: dict[str, list[int]] = {}
        for row, record in enumerate(records):
            classes.setdefault(record.class_name, []).append(row)
        state: dict[str, Any] = {
            "grid": grid,
            "values": array,
            "records": tuple(records),
            "requested_ranges_nm": tuple(requested_ranges_nm),
            "left_out_ranges_nm": tuple(left_out_ranges_nm),
            "needed_ranges_nm": tuple(needed_ranges_nm),
            "measured_ranges_nm": tuple(tuple(r) for r in measured_ranges_nm),
            "fill": fill,
            "filled_ranges_nm": tuple(tuple(r) for r in filled_ranges_nm),
            "skipped": tuple(skipped),
            "pack_sha256": pack_sha256,
            "same_grid": same_grid,
            "_classes": {name: tuple(rows) for name, rows in sorted(classes.items())},
            "_index": {r.spectrum_id: row for row, r in enumerate(records)},
            "_pack_counts": {k: dict(v) for k, v in pack_counts.items()},
        }
        for name, value in state.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("RunView is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("RunView is immutable")

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[PackSpectrum]:
        from orss.materials.pack import PackSpectrum

        for row, record in enumerate(self.records):
            yield PackSpectrum(record, self.values[row])

    def __repr__(self) -> str:
        return (
            f"RunView(n_spectra={len(self)}, n_classes={len(self._classes)}, "
            f"n_skipped={len(self.skipped)}, grid={self.grid!r})"
        )

    # ---------------------------------------------------------------- content

    @property
    def classes(self) -> tuple[str, ...]:
        """Classes with at least one usable spectrum, sorted."""
        return tuple(self._classes)

    @property
    def has_missing_outside_needed(self) -> bool:
        """True if some value is NaN (always outside the needed ranges: inside them none is)."""
        return bool(np.isnan(self.values).any())

    @property
    def is_finite_everywhere(self) -> bool:
        """True if no value is NaN (always so with a fill policy)."""
        return not self.has_missing_outside_needed

    def members(self, class_name: str) -> tuple[str, ...]:
        """Ids of the usable spectra of a class, sorted.

        Raises:
            UnknownMaterialClassError: no usable spectrum of this class in the view.
        """
        return tuple(self.records[row].spectrum_id for row in self.rows(class_name))

    def rows(self, class_name: str) -> tuple[int, ...]:
        """Rows of ``values`` (and ``records``) of a class."""
        try:
            return self._classes[class_name]
        except (KeyError, TypeError):
            skipped = sorted({s.class_name for s in self.skipped})
            hint = (
                f"; every spectrum of {class_name!r} was skipped (not measured over the needed "
                "wavelengths)"
                if class_name in skipped
                else ""
            )
            raise UnknownMaterialClassError(
                f"no usable spectrum of class {class_name!r} in this view; classes: "
                f"{list(self._classes)}{hint}"
            ) from None

    def get(self, spectrum_id: str) -> PackSpectrum:
        """The spectrum with this id, on the run grid.

        Raises:
            UnknownSpectrumError: not in the view (unknown, or skipped for this run).
        """
        from orss.materials.pack import PackSpectrum

        try:
            row = self._index[spectrum_id]
        except (KeyError, TypeError):
            raise UnknownSpectrumError(
                f"no spectrum {spectrum_id!r} in this view (not in the pack, or skipped for "
                "this run)"
            ) from None
        return PackSpectrum(self.records[row], self.values[row])

    def scales(self, class_name: str) -> dict[str, int]:
        """The number of usable spectra of each measurement scale in a class."""
        counts = Counter(self.records[row].scale for row in self.rows(class_name))
        return dict(sorted(counts.items()))

    # ---------------------------------------------------------------- reports

    @property
    def skipped_by_class(self) -> dict[str, dict[str, int]]:
        """``{class: {reason: number of spectra skipped}}``, sorted."""
        counts: dict[str, Counter[str]] = {}
        for item in self.skipped:
            counts.setdefault(item.class_name, Counter())[item.reason] += 1
        return {name: dict(sorted(c.items())) for name, c in sorted(counts.items())}

    @property
    def composition(self) -> dict[str, dict[str, Any]]:
        """Each class's make-up by dataset before and after the view.

        ``{class: {"pack": {dataset: n}, "view": {dataset: n}, "skipped": n}}``: the spectra
        of the class in the pack, the usable ones, and the number skipped. Dataset names are
        ``"<collection>/<dataset id>"`` (``"<collection>/(no dataset)"`` for none). A class
        with no usable spectrum has an empty ``"view"``.
        """
        after = class_dataset_counts(self.records)
        skipped = self.skipped_by_class
        return {
            name: {
                "pack": dict(counts),
                "view": after.get(name, {}),
                "skipped": sum(skipped.get(name, {}).values()),
            }
            for name, counts in sorted(self._pack_counts.items())
        }

    # ---------------------------------------------------------------- sampling

    def probabilities(
        self, class_name: str, options: SamplingOptions | None = None
    ) -> dict[str, float]:
        """The probability of each usable spectrum of a class under ``options`` (default:
        hierarchical). See :func:`orss.materials.selection_probabilities`.

        Raises:
            UnknownMaterialClassError: no usable spectrum of the class.
            MixedScaleError: the class holds more than one scale and ``options`` chooses none.
            SamplingError: invalid options or weights.
        """
        from orss.materials.sampling import SamplingOptions as Options
        from orss.materials.sampling import class_probabilities

        chosen = Options() if options is None else options
        rows, probability = class_probabilities(self, class_name, chosen)
        return {
            self.records[row].spectrum_id: float(p)
            for row, p in zip(rows, probability, strict=True)
        }

    def sample(
        self,
        class_name: str,
        rng: np.random.Generator,
        options: SamplingOptions | None = None,
    ) -> PackSpectrum:
        """Draw one spectrum of a class with the caller's generator.

        Draws of different classes from **one** generator share its stream: drawing a class
        first changes the draws of the next. For draws of one class that do not depend on
        other classes, use :meth:`sampler`.

        Raises:
            TypeError: ``rng`` is not a ``numpy.random.Generator``.
            UnknownMaterialClassError, MixedScaleError, SamplingError: see :meth:`probabilities`.
        """
        from orss.materials.sampling import SamplingOptions as Options
        from orss.materials.sampling import draw_rows

        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng must be a numpy.random.Generator, e.g. numpy.random.default_rng(seed); "
                f"got {type(rng).__name__}"
            )
        row = draw_rows(self, class_name, rng, 1, Options() if options is None else options)[0]
        from orss.materials.pack import PackSpectrum

        return PackSpectrum(self.records[row], self.values[row])

    def sampler(
        self, seed: np.random.SeedSequence | int, options: SamplingOptions | None = None
    ) -> ClassSampler:
        """A sampler whose draws of each class come from a generator of its own, derived from
        ``seed`` and the class name (:func:`orss.materials.class_generator`): drawing one
        class never changes the draws of another, whatever the order."""
        from orss.materials.sampling import ClassSampler
        from orss.materials.sampling import SamplingOptions as Options

        return ClassSampler(self, seed, Options() if options is None else options)


# ---------------------------------------------------------------------------- building


def make_run_view(
    pack: MaterialPack,
    grid: SpectralGrid,
    needed: BandSet | Sequence[tuple[float, float]],
    *,
    leave_out_nm: Sequence[tuple[float, float]] = (),
    fill: FillPolicy | str | None = None,
) -> RunView:
    """Implementation of :meth:`MaterialPack.for_run`."""
    if not isinstance(grid, SpectralGrid):
        raise InvalidRunRequestError(
            f"grid must be an orss.core.SpectralGrid, got {type(grid).__name__}"
        )
    policy: FillPolicy | None
    try:
        policy = None if fill is None else FillPolicy(fill)
    except ValueError:
        raise InvalidRunRequestError(
            f"fill must be None or one of {[p.value for p in FillPolicy]}, got {fill!r}"
        ) from None
    requested = _merge(_needed_ranges(needed))
    left_out = _merge(_ranges(leave_out_nm, "leave_out_nm"))
    if not requested:
        raise InvalidRunRequestError("needed lists no wavelength range; the run needs none")
    effective = _subtract(requested, left_out)
    if not effective:
        raise InvalidRunRequestError(
            f"every needed range {requested} lies inside the ranges left out {left_out}: "
            "nothing is needed, so no spectrum can be checked"
        )
    for low, high in effective:
        for name, start, stop in (
            ("the pack grid", pack.grid.start_nm, pack.grid.stop_nm),
            ("the run grid", grid.start_nm, grid.stop_nm),
        ):
            if low < start - _OVERLAP_TOL_NM or high > stop + _OVERLAP_TOL_NM:
                raise InvalidRunRequestError(
                    f"the needed range [{low:.6g}, {high:.6g}] nm is not inside {name} "
                    f"[{start:.6g}, {stop:.6g}] nm, so no spectrum can be measured there: use a "
                    "grid that covers it, or list the part you cannot cover in leave_out_nm"
                )

    same_grid = grid == pack.grid
    pack_finite = np.isfinite(pack.values)
    pack_need = _node_mask(pack.grid, effective)
    ok = pack_finite[:, pack_need].all(axis=1)
    if same_grid:
        run_values = np.array(pack.values, dtype=np.float64)
        run_finite = pack_finite
    else:
        run_values, _rule = resample_to_grid(pack.grid, np.asarray(pack.values, np.float64), grid)
        run_finite = np.isfinite(run_values)
        ok &= run_finite[:, _node_mask(grid, effective)].all(axis=1)

    pack_masks = [_node_mask(pack.grid, [r]) for r in effective]
    run_masks = [_node_mask(grid, [r]) for r in effective]
    skipped: list[SkippedSpectrum] = []
    for row in np.flatnonzero(~ok):
        record = pack.records[int(row)]
        failed = tuple(
            effective[k]
            for k in range(len(effective))
            if not pack_finite[int(row), pack_masks[k]].all()
            or not run_finite[int(row), run_masks[k]].all()
        )
        skipped.append(
            SkippedSpectrum(record.spectrum_id, record.class_name, SKIP_UNMEASURED, failed)
        )
    keep = np.flatnonzero(ok)
    values = run_values[keep]
    finite = run_finite[keep]
    required = _node_mask(grid, effective)
    if values.size:
        inside = values[:, required]
        if float(np.min(inside)) < -_ROUNDING or float(np.max(inside)) > 1.0 + _ROUNDING:
            raise AssertionError(  # pragma: no cover - the pack's values are in [0, 1]
                "internal error: a resampled value left [0, 1]"
            )
        np.clip(values, 0.0, 1.0, out=values)  # NaN stays NaN; undoes rounding at 0 and 1
    measured = [_grid_ranges(grid.bin_edges_nm, finite[i]) for i in range(len(keep))]
    filled_ranges: list[tuple[tuple[float, float], ...]] = [() for _ in keep]
    if policy is FillPolicy.NEAREST and values.size:
        mask = _fill_nearest(values, grid.wavelength_nm)
        filled_ranges = [_grid_ranges(grid.bin_edges_nm, mask[i]) for i in range(len(keep))]
    final = values.astype(np.float32)  # a float64 value in [0, 1] rounds to a float32 in [0, 1]
    records = [pack.records[int(i)] for i in keep]
    return RunView(
        grid=grid,
        values=final,
        records=records,
        requested_ranges_nm=requested,
        left_out_ranges_nm=left_out,
        needed_ranges_nm=effective,
        measured_ranges_nm=measured,
        fill=policy,
        filled_ranges_nm=filled_ranges,
        skipped=skipped,
        pack_sha256=pack.content_sha256,
        same_grid=same_grid,
        pack_counts=class_dataset_counts(pack.records),
    )
