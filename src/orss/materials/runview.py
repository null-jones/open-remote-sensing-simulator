"""The per-run view of a material pack: spectra on the run's own grid, measured over every
wavelength the run needs.

A pack keeps partly measured spectra (NaN where unmeasured) on its own grid. A *run* has its
own spectral grid and a sensor that needs only some wavelengths. :meth:`MaterialPack.for_run`
returns a :class:`RunView`: the spectra measured over **every needed wavelength**, on the
run grid, with the guarantee the renderer relies on. The rules and the decisions behind them
are in ``docs/physics/materials.md`` section 5.3.

**Guarantee.** Within the needed ranges (the requested ranges minus the ones left out), every
value of every spectrum in the view is finite and in [0, 1]. Outside them a value may be NaN,
and the view says so (:attr:`RunView.has_missing_outside_needed`); the caller may opt in to a
:class:`FillPolicy`, which gives those values a number (linear between the measured values on
both sides, the nearest value beyond the ends) and records every range it filled.

**A view spectrum is not a pack spectrum.** A :class:`ViewSpectrum` carries the *run-grid*
``has_missing``, ``measured_ranges_nm`` and ``filled_ranges_nm`` of its own values (computed from
them), not the pack-grid ones that its :attr:`~ViewSpectrum.record` describes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from orss.core import BandSet, SpectralGrid
from orss.errors import InvalidRunRequestError, UnknownMaterialClassError, UnknownSpectrumError
from orss.materials._composition import class_dataset_counts
from orss.materials._progress import ProgressCallback, report
from orss.materials._ranges import (
    OVERLAP_TOL_NM,
    mask_to_ranges,
    merge_ranges,
    node_mask,
    parse_ranges,
    subtract_ranges,
    unit_hint,
)
from orss.materials.bridging import BridgedRange, GapBridge, bridge_row
from orss.materials.processing import resample_to_grid

if TYPE_CHECKING:
    from orss.materials._pack_records import SpectrumRecord
    from orss.materials.pack import MaterialPack
    from orss.materials.sampling import ClassSampler, SamplingOptions

__all__ = [
    "OPAQUE_WATER_VAPOUR_NM",
    "FillPolicy",
    "RunView",
    "SkipReason",
    "SkippedSpectrum",
    "ViewSpectrum",
]

#: The ranges of strong atmospheric water-vapour absorption to leave out of a run's needs
#: (``for_run(..., leave_out_nm=OPAQUE_WATER_VAPOUR_NM)``): 1340 to 1460 nm and 1790 to 1960 nm
#: (about 1.38 and 1.88 µm). In them the atmosphere is nearly opaque, so almost no
#: surface-reflected light reaches a sensor and the reflectance of the surface cannot be told
#: from noise; field spectrometers also leave these regions unmeasured or noisy. The limits are
#: the conventional "bad band" windows of hyperspectral products, widened slightly to cover the
#: shoulders of the two absorption bands (B.-C. Gao et al., "Atmospheric correction algorithms
#: for hyperspectral remote sensing data of land and ocean", Remote Sensing of Environment 113
#: (2009) S17-S24, on the 1.38 and 1.88 µm bands). They are a convention, not a measured
#: property: pass your own ranges for a drier or wetter atmosphere.
OPAQUE_WATER_VAPOUR_NM: Final = ((1340.0, 1460.0), (1790.0, 1960.0))

#: A float64 value in [0, 1] after resampling may differ from it by this much (rounding).
_ROUNDING: Final = 1e-9
#: Elements of one resampling block (rows x max(pack, run grid points)): bounds the temporary
#: float64 arrays of ``for_run`` to about 32 MB each.
_BLOCK_ELEMENTS: Final = 4_000_000


class SkipReason(StrEnum):
    """Why a spectrum of the pack is not in a :class:`RunView`."""

    UNMEASURED_IN_NEEDED_RANGE = "unmeasured_in_needed_range"
    GEOMETRY_ASSUMED_EXCLUDED = "geometry_assumed_excluded"

    @property
    def description(self) -> str:
        """A sentence for a person or a language model."""
        if self is SkipReason.GEOMETRY_ASSUMED_EXCLUDED:
            return (
                "the spectrum's measurement geometry is unknown and was assumed to be a "
                "laboratory reflectance factor, and the run asked to leave such spectra out "
                "(include_geometry_assumed=False)"
            )
        return "the spectrum is not measured over every wavelength the run needs"


class FillPolicy(StrEnum):
    """How to give a value to a wavelength outside the needed ranges that is not measured.

    * ``LINEAR`` (recommended): between two measured values of the spectrum, the straight line
      in wavelength between the nearest measured value on each side; beyond the first or last
      measured value, that value held (never extrapolated with a slope).
    * ``NEAREST``: the nearest measured value everywhere (the lower wavelength on a tie).

    Either is a placeholder so that every value is finite for a renderer that needs a finite
    reflectance at every transfer wavelength (ADR-0001); it is not a measurement and is
    recorded in :attr:`RunView.filled_ranges_nm`. Why ``LINEAR`` is recommended: inside an
    unmeasured gap the nearest value is a step, and a step is wrong where the spectrum slopes
    (laboratory vegetation in the opaque water bands: a median error of 0.19 at 1400 nm for the
    nearest value against 0.054 for the line between the edges, 0.096 against 0.013 at 1875 nm;
    ``docs/physics/materials.md`` 5.3). Every fill value is a convex combination of measured
    values, so it stays in [0, 1].
    """

    LINEAR = "linear"
    NEAREST = "nearest"


@dataclass(frozen=True, slots=True)
class SkippedSpectrum:
    """A spectrum left out of a view.

    Attributes:
        spectrum_id: its id.
        class_name: its class.
        reason: a :class:`SkipReason`.
        ranges_nm: the needed ranges ``(low, high)`` it is not measured over: for a spectrum
            that fails on the pack grid, those where a pack value is NaN; for one that passes
            there and fails on the run grid, those where a resampled value is NaN.
        detail: what the spectrum lacks and, with a bridge, why it was not estimated; empty
            for the other reasons.
    """

    spectrum_id: str
    class_name: str
    reason: SkipReason
    ranges_nm: tuple[tuple[float, float], ...]
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ViewSpectrum:
    """A spectrum taken from a :class:`RunView`: its values **on the run grid** and what is known
    about them there.

    Attributes:
        record: the pack's :class:`~orss.materials.SpectrumRecord` (it describes the spectrum on
            the *pack* grid: its ``has_missing`` and ``measured_ranges_nm`` are not those of
            ``values``).
        values: read-only float32 array of the run grid's length, in [0, 1]; NaN where the
            spectrum is not measured and not filled.
        measured_ranges_nm: ``(low, high)`` nm of each run of values that were finite on the run
            grid before any fill, from bin edge to bin edge.
        filled_ranges_nm: ``(low, high)`` nm of each run of values given by the view's
            :class:`FillPolicy` (empty without one).
        bridged: the stretches estimated by the view's :class:`~orss.materials.GapBridge`
            (empty without one, and for a spectrum measured over every needed wavelength).
    """

    record: SpectrumRecord
    values: NDArray[np.float32]
    measured_ranges_nm: tuple[tuple[float, float], ...]
    filled_ranges_nm: tuple[tuple[float, float], ...]
    bridged: tuple[BridgedRange, ...] = ()

    @property
    def has_missing(self) -> bool:
        """True if ``values`` contain NaN (always ``np.isnan(values).any()``)."""
        return bool(np.isnan(self.values).any())


def _fill_rows(
    values: NDArray[np.float64], wavelength_nm: NDArray[np.float64], policy: FillPolicy
) -> NDArray[np.bool_]:
    """Give every NaN of each row a value, in place; return the mask of the values filled.

    ``LINEAR``: ``numpy.interp`` over the finite values of the row (linear between neighbours,
    the end values held beyond them). ``NEAREST``: the value at the nearest finite wavelength.
    """
    filled = np.isnan(values)
    for row in np.flatnonzero(filled.any(axis=1)):
        data = values[row]
        bad = np.flatnonzero(filled[row])
        good = np.flatnonzero(~filled[row])
        if good.size == 0:  # pragma: no cover - a usable row has finite needed values
            filled[row] = False
            continue
        if policy is FillPolicy.LINEAR:
            data[bad] = np.interp(wavelength_nm[bad], wavelength_nm[good], data[good])
        else:
            position = np.searchsorted(good, bad)
            left = good[np.clip(position - 1, 0, good.size - 1)]
            right = good[np.clip(position, 0, good.size - 1)]
            use_left = (wavelength_nm[bad] - wavelength_nm[left]) <= (
                wavelength_nm[right] - wavelength_nm[bad]
            )
            data[bad] = data[np.where(use_left, left, right)]
    return filled


# ---------------------------------------------------------------------------- the view


class RunView:
    """The spectra of a pack usable for one run, on the run's grid. Immutable.

    Made by :meth:`MaterialPack.for_run`; read its arguments there. It holds only spectra that
    are measured over every needed wavelength, so a draw never returns a spectrum unusable for
    the run.

    **Guarantee.** For every spectrum and every grid point whose bin overlaps a needed range
    (:attr:`needed_ranges_nm`), the value is finite and in [0, 1]. Elsewhere a value can be NaN
    (:attr:`has_missing_outside_needed`) unless the view was made with a :class:`FillPolicy`,
    which fills every NaN and records where (:attr:`filled_ranges_nm`).

    Spectra come out of the view as :class:`ViewSpectrum` (``get``, iteration, ``sample``,
    ``sampler().draw``), whose missing-value fields describe the values on the run grid.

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
        bridged: per row, the stretches estimated by the ``bridge``; they are not part of
            ``measured_ranges_nm``.
        filled_ranges_nm: per row, the ranges filled by the policy (empty without one).
        skipped: every pack spectrum left out and why.
        pack_sha256: the ``content_sha256`` of the pack the view was made from.
        same_grid: True if the run grid is the pack grid (values are the pack's, unchanged).
    """

    __slots__ = (
        "_classes",
        "_index",
        "_pack_counts",
        "bridged",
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
    bridged: tuple[tuple[BridgedRange, ...], ...]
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
        bridged: Sequence[tuple[BridgedRange, ...]],
        take_ownership: bool = False,
    ) -> None:
        if take_ownership and values.dtype == np.float32 and values.flags.c_contiguous:
            array = values  # the caller made it and keeps no other reference: no copy
        else:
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
            "bridged": tuple(bridged),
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

    def __iter__(self) -> Iterator[ViewSpectrum]:
        for row in range(len(self.records)):
            yield self.spectrum(row)

    def __repr__(self) -> str:
        return (
            f"RunView(n_spectra={len(self)}, n_classes={len(self._classes)}, "
            f"n_skipped={len(self.skipped)}, grid={self.grid!r})"
        )

    def spectrum(self, row: int) -> ViewSpectrum:
        """The spectrum in row ``row`` of :attr:`values`, with the run-grid fields."""
        return ViewSpectrum(
            self.records[row],
            self.values[row],
            self.measured_ranges_nm[row],
            self.filled_ranges_nm[row],
            self.bridged[row],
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

    def get(self, spectrum_id: str) -> ViewSpectrum:
        """The spectrum with this id, on the run grid.

        Raises:
            UnknownSpectrumError: not in the view (unknown, or skipped for this run).
        """
        try:
            row = self._index[spectrum_id]
        except (KeyError, TypeError):
            raise UnknownSpectrumError(
                f"no spectrum {spectrum_id!r} in this view (not in the pack, or skipped for "
                "this run)"
            ) from None
        return self.spectrum(row)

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
            counts.setdefault(item.class_name, Counter())[item.reason.value] += 1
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
        from orss.materials.sampling import class_probabilities, resolve_options

        rows, probability = class_probabilities(self, class_name, resolve_options(options))
        return {
            self.records[row].spectrum_id: float(p)
            for row, p in zip(rows, probability, strict=True)
        }

    def sample(
        self,
        class_name: str,
        rng: np.random.Generator,
        options: SamplingOptions | None = None,
    ) -> ViewSpectrum:
        """Draw one spectrum of a class with the caller's generator.

        Draws of different classes from **one** generator share its stream: drawing a class
        first changes the draws of the next. For draws of one class that do not depend on
        other classes, use :meth:`sampler`.

        Raises:
            TypeError: ``rng`` is not a ``numpy.random.Generator``.
            UnknownMaterialClassError, MixedScaleError, SamplingError: see :meth:`probabilities`.
        """
        from orss.materials.sampling import draw_rows, resolve_options

        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng must be a numpy.random.Generator, e.g. numpy.random.default_rng(seed); "
                f"got {type(rng).__name__}"
            )
        row = int(draw_rows(self, class_name, rng, 1, resolve_options(options))[0])
        return self.spectrum(row)

    def sampler(
        self,
        seed: np.random.SeedSequence | int,
        options: SamplingOptions | None = None,
        *,
        options_by_class: Mapping[str, SamplingOptions] | None = None,
    ) -> ClassSampler:
        """A sampler whose draws of each class come from a generator of its own, derived from
        ``seed`` and the class name (:func:`orss.materials.class_generator`): drawing one
        class never changes the draws of another, whatever the order.

        Options are chosen per class and per draw: ``options`` is the default for every class,
        ``options_by_class`` overrides it for the classes it names, and
        ``sampler.draw(class_name, n, options=...)`` overrides both for one draw. A class that
        holds both leaf-scale and canopy-scale spectra needs a ``scale`` (or ``mixed_scales``):
        give each such class its own, for example
        ``options_by_class={"vegetation": SamplingOptions(scale="canopy"), "soil":
        SamplingOptions(scale="sample")}``.

        Raises:
            SamplingError: ``seed`` is not a non-negative integer or a ``SeedSequence``, or an
                option is not a :class:`SamplingOptions`.
            UnknownMaterialClassError: ``options_by_class`` names a class with no usable
                spectrum in this view.
        """
        from orss.materials.sampling import ClassSampler

        return ClassSampler(self, seed, options, options_by_class=options_by_class)


# ---------------------------------------------------------------------------- building


def _check_ranges(
    effective: Sequence[tuple[float, float]],
    requested: Sequence[tuple[float, float]],
    left_out: Sequence[tuple[float, float]],
    pack_grid: SpectralGrid,
    run_grid: SpectralGrid,
) -> None:
    """Every needed range is wide enough and inside both grids."""
    for low, high in effective:
        hint = unit_hint(low, high)
        if high - low <= OVERLAP_TOL_NM:
            raise InvalidRunRequestError(
                f"the needed range [{low:.12g}, {high:.12g}] nm is {high - low:.3g} nm wide, "
                f"narrower than the {OVERLAP_TOL_NM:g} nm below which an overlap with a grid "
                "bin is not counted, so no grid point could be required to be measured there: "
                "widen it, or remove it from needed (a range left by leave_out_nm that cuts a "
                f"needed range to a sliver: needed {list(requested)}, left out "
                f"{list(left_out)}){hint}"
            )
        for name, start, stop in (
            ("the pack grid", pack_grid.start_nm, pack_grid.stop_nm),
            ("the run grid", run_grid.start_nm, run_grid.stop_nm),
        ):
            if low < start - OVERLAP_TOL_NM or high > stop + OVERLAP_TOL_NM:
                raise InvalidRunRequestError(
                    f"the needed range [{low:.6g}, {high:.6g}] nm is not inside {name} "
                    f"[{start:.6g}, {stop:.6g}] nm, so no spectrum can be measured there: use a "
                    f"grid that covers it, or list the part you cannot cover in leave_out_nm{hint}"
                )


def _on_run_grid(
    pack_grid: SpectralGrid,
    source: NDArray[np.float64],
    grid: SpectralGrid,
    hold_beyond_pack: bool,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Rows of pack values on the run grid, and the mask of the values held from a pack end."""
    block, _rule = resample_to_grid(pack_grid, source, grid)
    held = np.zeros(block.shape, dtype=bool)
    if hold_beyond_pack:
        for beyond, end in (
            (grid.wavelength_nm < pack_grid.start_nm, 0),
            (grid.wavelength_nm > pack_grid.stop_nm, -1),
        ):
            block[:, beyond] = source[:, [end]]
            held[:, beyond] = np.isfinite(source[:, [end]])
    return block, held


def make_run_view(
    pack: MaterialPack,
    grid: SpectralGrid,
    needed: BandSet | Sequence[tuple[float, float]],
    *,
    leave_out_nm: Sequence[tuple[float, float]] = (),
    fill: FillPolicy | str | None = None,
    include_geometry_assumed: bool = True,
    bridge: GapBridge | None = None,
    hold_beyond_pack: bool = False,
    progress: ProgressCallback | None = None,
) -> RunView:
    """Implementation of :meth:`MaterialPack.for_run`.

    Memory: the pack-grid test needs no copy of the values; a spectrum that passes it is
    resampled in blocks of at most ``_BLOCK_ELEMENTS`` values, so the float64 temporaries are a
    few tens of megabytes whatever the pack and grid sizes, and the view's float32 array is the
    only array that grows with them (it is handed to the view without a copy).
    """
    if not isinstance(grid, SpectralGrid):
        raise InvalidRunRequestError(
            f"grid must be an orss.core.SpectralGrid, got {type(grid).__name__}"
        )
    if not isinstance(include_geometry_assumed, bool):
        raise InvalidRunRequestError(
            f"include_geometry_assumed must be True or False, got {include_geometry_assumed!r}"
        )
    policy: FillPolicy | None
    try:
        policy = None if fill is None else FillPolicy(fill)
    except ValueError:
        raise InvalidRunRequestError(
            f"fill must be None or one of {[p.value for p in FillPolicy]}, got {fill!r}"
        ) from None
    if isinstance(needed, BandSet):
        needed_ranges = [(float(r.support_nm[0]), float(r.support_nm[1])) for r in needed.responses]
    else:
        needed_ranges = parse_ranges(needed, "needed")
    requested = merge_ranges(needed_ranges)
    left_out = merge_ranges(parse_ranges(leave_out_nm, "leave_out_nm"))
    if not requested:
        raise InvalidRunRequestError("needed lists no wavelength range; the run needs none")
    effective = subtract_ranges(requested, left_out)
    if not effective:
        raise InvalidRunRequestError(
            f"every needed range {requested} lies inside the ranges left out {left_out}: "
            "nothing is needed, so no spectrum can be checked"
        )
    _check_ranges(effective, requested, left_out, pack.grid, grid)

    same_grid = grid == pack.grid
    n_rows = len(pack)
    pack_masks = [node_mask(pack.grid, [r]) for r in effective]
    run_masks = [node_mask(grid, [r]) for r in effective]
    for (low, high), on_pack, on_run in zip(effective, pack_masks, run_masks, strict=True):
        if not on_pack.any() or not on_run.any():
            raise InvalidRunRequestError(  # pragma: no cover - a range this wide overlaps a bin
                f"the needed range [{low:.6g}, {high:.6g}] nm overlaps no grid point's bin"
            )
    run_need = np.logical_or.reduce(run_masks)

    # 1. The pack-grid test, block by block, per needed range.
    report(progress, "checking the pack grid", 0, n_rows)
    block_rows = max(1, _BLOCK_ELEMENTS // max(pack.grid.size, grid.size))
    pack_ok_by_range = np.ones((len(effective), n_rows), dtype=bool)
    for begin in range(0, n_rows, block_rows):
        part = pack.values[begin : begin + block_rows]
        for k, mask in enumerate(pack_masks):
            pack_ok_by_range[k, begin : begin + len(part)] = np.isfinite(part[:, mask]).all(axis=1)
        report(progress, "checking the pack grid", min(begin + block_rows, n_rows), n_rows)
    # Spectra of assumed geometry are left out first if the run asks (the reason that wins).
    if include_geometry_assumed:
        keep = np.ones(n_rows, dtype=bool)
    else:
        keep = ~np.asarray(
            pack._columns.column("geometry_assumed")
            .combine_chunks()
            .to_numpy(zero_copy_only=False),
            dtype=bool,
        )
    usable = pack_ok_by_range.all(axis=0)
    completed: dict[int, tuple[NDArray[np.float64], tuple[BridgedRange, ...]]] = {}
    refused: dict[int, list[str]] = {}
    outside = np.zeros(pack.grid.size, dtype=bool)
    for low, high in left_out:
        outside |= (pack.grid.wavelength_nm > low) & (pack.grid.wavelength_nm < high)
    if bridge is not None:
        need = np.logical_or.reduce(pack_masks)
        for short in np.flatnonzero(~usable & keep).tolist():
            values = pack.values[short].astype(np.float64)
            class_name = pack.records[short].class_name
            estimated = bridge_row(
                values,
                pack.grid,
                need,
                outside,
                class_name,
                bridge,
                why=refused.setdefault(short, []),
            )
            if estimated is not None:
                completed[short] = (values, estimated)
                usable[short] = True
    candidates = np.flatnonzero(usable & keep)

    skipped: dict[int, SkippedSpectrum] = {}
    for left_out_row in np.flatnonzero(~keep).tolist():
        record = pack.records[left_out_row]
        skipped[left_out_row] = SkippedSpectrum(
            record.spectrum_id, record.class_name, SkipReason.GEOMETRY_ASSUMED_EXCLUDED, ()
        )
    for failed_row in np.flatnonzero(~usable & keep).tolist():
        record = pack.records[failed_row]
        failed = tuple(
            effective[k] for k in range(len(effective)) if not pack_ok_by_range[k, failed_row]
        )
        skipped[failed_row] = SkippedSpectrum(
            record.spectrum_id,
            record.class_name,
            SkipReason.UNMEASURED_IN_NEEDED_RANGE,
            failed,
            "".join(refused.get(failed_row, [])[:1]),
        )

    read = np.zeros(pack.grid.size, dtype=bool)
    for on_run in run_masks:
        nodes = np.flatnonzero(on_run)
        span = (float(grid.bin_edges_nm[nodes[0]]), float(grid.bin_edges_nm[nodes[-1] + 1]))
        read |= node_mask(pack.grid, [span])

    # 2. The run grid: resample the candidates in blocks, keep those finite where needed.
    out = np.empty((len(candidates), grid.size), dtype=np.float32)
    kept_rows: list[int] = []
    measured: list[tuple[tuple[float, float], ...]] = []
    filled_ranges: list[tuple[tuple[float, float], ...]] = []
    bridged: list[tuple[BridgedRange, ...]] = []
    edges = grid.bin_edges_nm
    position = 0
    report(progress, "resampling to the run grid", 0, len(candidates))
    for begin in range(0, len(candidates), block_rows):
        rows = candidates[begin : begin + block_rows]
        block = pack.values[rows].astype(np.float64)
        for local, row in enumerate(rows.tolist()):
            if row in completed:
                block[local] = completed[row][0]
        held = np.zeros((len(rows), grid.size), dtype=bool)
        if not same_grid:
            block, held = _on_run_grid(pack.grid, block, grid, hold_beyond_pack)
            if bridge is not None:
                # A run bin reads pack wavelengths a little past the needed range, which the
                # first estimate (of the needed ones) leaves empty: estimate those too.
                short = ~np.logical_and.reduce(
                    [np.isfinite(block[:, mask]).all(axis=1) for mask in run_masks]
                )
                for local in np.flatnonzero(short).tolist():
                    row = int(rows[local])
                    values = pack.values[row].astype(np.float64)
                    estimated = bridge_row(
                        values,
                        pack.grid,
                        read,
                        outside,
                        pack.records[row].class_name,
                        bridge,
                    )
                    if estimated is None:
                        continue
                    one, one_held = _on_run_grid(
                        pack.grid, values[None, :], grid, hold_beyond_pack
                    )
                    block[local], held[local] = one[0], one_held[0]
                    completed[row] = (values, estimated)
        usable_nodes = np.isfinite(block)
        finite = usable_nodes & ~held  # what is measured (or estimated), not merely held
        run_ok_by_range = np.stack([usable_nodes[:, mask].all(axis=1) for mask in run_masks])
        passed = run_ok_by_range.all(axis=0)
        for local in np.flatnonzero(~passed).tolist():
            run_failed_row = int(rows[local])
            record = pack.records[run_failed_row]
            failed = tuple(
                effective[k] for k in range(len(effective)) if not run_ok_by_range[k, local]
            )
            skipped[run_failed_row] = SkippedSpectrum(
                record.spectrum_id,
                record.class_name,
                SkipReason.UNMEASURED_IN_NEEDED_RANGE,
                failed,
            )
        block = block[passed]
        finite = finite[passed]
        held = held[passed]
        if block.size:
            inside = block[:, run_need]
            if float(inside.min()) < -_ROUNDING or float(inside.max()) > 1.0 + _ROUNDING:
                raise AssertionError(  # pragma: no cover - the pack's values are in [0, 1]
                    "internal error: a resampled value left [0, 1]"
                )
            del inside
            np.clip(block, 0.0, 1.0, out=block)  # NaN stays NaN; undoes rounding at 0 and 1
        for i, row in enumerate(rows[passed].tolist()):
            parts = completed[row][1] if row in completed else ()
            ranges = mask_to_ranges(edges, finite[i])
            if parts:
                ranges = tuple(subtract_ranges(ranges, [(p.low_nm, p.high_nm) for p in parts]))
            measured.append(ranges)
            bridged.append(parts)
        if policy is not None and len(block):
            mask = _fill_rows(block, grid.wavelength_nm, policy)
            filled_ranges += [mask_to_ranges(edges, mask[i] | held[i]) for i in range(len(block))]
        else:
            filled_ranges += [tuple(mask_to_ranges(edges, held[i])) for i in range(len(block))]
        out[position : position + len(block)] = block  # float64 in [0, 1] -> float32 in [0, 1]
        kept_rows += [int(r) for r in rows[passed]]
        position += len(block)
        report(
            progress,
            "resampling to the run grid",
            min(begin + block_rows, len(candidates)),
            len(candidates),
        )
    if position < len(candidates):
        out = out[:position].copy()  # give back the rows of the skipped spectra
    records = [pack.records[row] for row in kept_rows]
    return RunView(
        grid=grid,
        values=out,
        records=records,
        requested_ranges_nm=requested,
        left_out_ranges_nm=left_out,
        needed_ranges_nm=effective,
        measured_ranges_nm=measured,
        fill=policy,
        filled_ranges_nm=filled_ranges,
        skipped=[skipped[row] for row in sorted(skipped)],
        bridged=bridged,
        pack_sha256=pack.content_sha256,
        same_grid=same_grid,
        pack_counts=class_dataset_counts(pack.records),
        take_ownership=True,
    )
