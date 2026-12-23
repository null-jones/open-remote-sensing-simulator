"""Per-spectrum processing: unit conversion, marking of samples that cannot be trusted, narrow
gap filling, and the checks on the pack-grid result.

The rules and their justification are in ``docs/science/physics/materials.md`` section 4. In order:

1. **Axis to nm, ascending** (:func:`axis_to_nm`): ``λ = 1000 λ_µm`` or ``λ = 10⁷ / wavenumber``
   with :mod:`orss.core`; values are point samples (fractions), so they are not rescaled;
   a descending axis is reversed together with its values.
2. **Working window** (:func:`prepare`): the pack range widened on each side by a context
   margin (half a noise window, a flank length and the gap limit: the samples that a mark, a
   noise estimate or a fill at the edge of the range depends on), cut to the source axis. The
   first and last pack values are never taken from beyond the source.
3. **Scale, constant spectrum**: median above ``scale_median_limit`` is refused as percent or
   scaled integers; finite values that are all identical are refused.
4. **Marking** (rule R1): samples that cannot be trusted become *missing*, each range recorded
   with a reason (:class:`MissingReason`): ``not_finite``, ``axis_hole``, ``out_of_range``,
   ``zero_run``, ``noisy``. A spectrum is refused instead when more than
   ``max_out_of_range_fraction`` of its finite samples in the pack range are out of range, or
   when fewer than ``min_source_samples`` valid samples remain in the pack range.
5. **Filling** (rule R2): a run of missing samples is filled by linear interpolation only if
   it is at most ``max_gap_nm`` wide and the curvature guard passes. Nothing is ever
   extrapolated.
6. **Resampling** (:func:`resample_to_grid`): missing values are NaN on the source axis; a hole
   in the axis is made explicit by two NaN samples next to its edges, so that the bin mean and
   the point value both return NaN wherever they would depend on the hole. Each pack value is
   decided on its own: the mean over its full bin of the source's piecewise-linear
   interpolant where the bin is measured and holds at least two source samples, else the
   interpolated value at the grid wavelength, else missing.
7. **Pack-grid checks** (:func:`assess_pack_row`, rules R4 and R5): small excursions beyond
   [0, 1] are clipped *after* resampling, the measured share of the pack range is computed in
   nanometres, and the spectrum is kept when it reaches ``min_measured_fraction`` and every
   ``required_ranges_nm`` range.

Floating-point snapping: a window end within 1e-9 relative of the grid end (unit-conversion
rounding such as 0.35 µm -> 350.00000000000006 nm) is moved onto the grid end. That moves a
wavelength by at most 2.5e-6 nm at 2500 nm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from orss.core import Quantity, SpectralGrid, um_to_nm, wavenumber_cm1_to_nm
from orss.errors import (
    InvalidGridError,
    InvalidPhysicalInputError,
    MaterialError,
    UnusableAxisError,
)
from orss.materials.report import ReasonCode
from orss.materials.selection import ProcessingOptions

__all__ = [
    "MissingReason",
    "PackRow",
    "Prepared",
    "Rejected",
    "assess_pack_row",
    "axis_to_nm",
    "clip_limit",
    "coarse_noisy_mask",
    "coverage_span_nm",
    "estimate_coarse_noise",
    "estimate_noise",
    "estimate_noise_and_level",
    "find_axis_holes",
    "find_provider_bridges",
    "find_spikes",
    "is_sunlit",
    "point_value_ranges_nm",
    "prepare",
    "resample_to_grid",
    "summarise_rules",
]

#: Relative tolerance for float rounding in coverage and gap-width comparisons.
SNAP_RTOL: Final = 1e-9

#: ``SpectrumRecord.resampling``: every finite pack value is a bin mean (rule 1) ...
BIN_MEAN: Final = "bin_mean"
#: ... every one is a point value (rule 2) ...
POINT_VALUE: Final = "point_value"
#: ... or both rules were used.
MIXED: Final = "mixed"
#: Codes of the rule that produced a pack value, see :func:`resample_to_grid`.
RULE_MISSING: Final = 0
RULE_BIN_MEAN: Final = 1
RULE_POINT_VALUE: Final = 2

#: A source step is an axis hole only if it exceeds this multiple of the typical step beside it.
HOLE_RATIO: Final = 2.5
#: "Typical" step: the median of the (up to) this many narrow steps on each side of a run of
#: wide steps (see :func:`find_axis_holes`).
HOLE_NEIGHBOURS: Final = 5
#: Three or more consecutive exact zeros are a fill value, not a measurement.
ZERO_RUN_MIN: Final = 3
#: Two consecutive exact zeros are one too when the spectrum's other values are far from zero
#: (``ProcessingOptions.zero_pair_min_median``).
ZERO_PAIR_MIN: Final = 2
#: A provider bridge needs at least this many interior samples on the line.
BRIDGE_MIN_INTERIOR: Final = 3
#: Width of the windows of the coarse noise screen, nm (segments are ``NOISE_SEGMENT_NM``).
COARSE_WINDOW_NM: Final = 150.0
#: A coarse window needs this many residuals at each of its two lags.
COARSE_MIN_RESIDUALS: Final = 10
#: The coarse screen's absolute threshold is this multiple of ``noise_threshold`` (0.012 by
#: default), and its relative one this multiple of ``noise_relative_threshold`` (0.03): its
#: windows are 3 times wider and its lag 5 times longer than the fine screen's, so curvature the
#: fine screen's cubic removes remains in its second differences. Chosen by a grid over the
#: factors on the release (``docs/science/physics/materials.md`` section 4.4): lower values flagged
#: many
#: more laboratory spectra (USGS 8.6 % to 32 % of its spectra at the first trial), and the extra
#: windows at these values are mostly real instrument noise in the blue and at detector edges.
COARSE_THRESHOLD_FACTOR: Final = 6.0
COARSE_RELATIVE_FACTOR: Final = 3.0
#: A coarse window is noise only if its roughness at twice the lag is below this multiple of
#: its roughness at the lag, and (where the data have steps of at most half the lag) its
#: roughness at the lag is below this multiple of that at half the lag: noise is as rough at
#: every lag, a smooth feature's second difference grows with the square of the lag (4 times
#: per doubling).
COARSE_SCALE_RATIO: Final = 1.5
#: Where the data are too coarse for the finer-lag test (``ratio_down`` is NaN: 10 nm data at a
#: 10 nm lag) the up-ratio alone must say "noise": a 10 nm dickite doublet (USGS BECKb, 2160-2200
#: nm) has an up-ratio of 1.36, 10 nm noise at most about 1.2 in the mean.
COARSE_SCALE_RATIO_UNTESTED: Final = 1.25
#: Noise is estimated in windows this wide, nm, one per segment of ``NOISE_SEGMENT_NM``
#: (the window is the segment widened by half a segment on each side).
NOISE_WINDOW_NM: Final = 50.0
NOISE_SEGMENT_NM: Final = 25.0
#: A window needs at least this many usable residuals to give a noise estimate.
NOISE_MIN_RESIDUALS: Final = 12
#: Flank length for the slopes of the curvature guard, nm.
FLANK_NM: Final = 5.0
#: Width of the NaN margin, nm, inserted next to each side of an axis hole.
HOLE_MARGIN_NM: Final = 1e-6
#: The range of wavelengths over which a spectrum's measured fraction is judged when the pack
#: range extends beyond it (the range of the library's reflectance spectra).
COVERAGE_REFERENCE_NM: Final = (400.0, 2500.0)
#: Resampled values can leave the clip tolerance only by rounding, at most this much.
RESAMPLE_ROUNDING: Final = 1e-12


class MissingReason(StrEnum):
    """Why a range of the source is treated as missing (rule R1)."""

    NOT_FINITE = "not_finite"
    AXIS_HOLE = "axis_hole"
    OUT_OF_RANGE = "out_of_range"
    ZERO_RUN = "zero_run"
    NOISY = "noisy"
    OPAQUE_ATMOSPHERE = "opaque_atmosphere"
    INTERPOLATED_BY_PROVIDER = "interpolated_by_provider"
    SPIKE = "spike"


@dataclass(frozen=True, slots=True)
class Rejected:
    """A spectrum that fails a processing check."""

    reason: ReasonCode
    detail: str


@dataclass(frozen=True, slots=True)
class Prepared:
    """A spectrum ready to be resampled onto the pack grid.

    Attributes:
        grid: the working window's wavelengths, nm, with the two NaN margin samples of every
            axis hole included.
        values: values on ``grid``: NaN where missing, filled where a fill was allowed,
            never clipped.
        missing_ranges_nm: ``(low_nm, high_nm, reason)`` of every range marked missing, clipped
            to the pack range. A sample range is first to last marked sample; an axis hole is
            the interval between the two source wavelengths that bracket it. Ranges later
            filled are included (see ``filled_ranges_nm``).
        filled_ranges_nm: ``(low, high)``, the bracketing valid wavelengths of each fill.
        fills_refused: runs of missing samples narrow enough to fill that the curvature guard
            or a lack of flank samples refused.
        marked_samples: reason -> number of source samples in the window marked for it
            (an axis hole counts its two bracketing steps as 0: it marks an interval, not
            samples; see ``missing_ranges_nm``).
        noise_sigma_median, noise_sigma_max: the noise estimate (reflectance units) over the
            pack range: median and largest of the window estimates; None where the source is
            too coarse to estimate.
        source_max_step_nm: largest source step overlapping the pack range, axis holes
            excluded, nm.
        source_valid_samples: valid source samples inside the pack range.
        source_min_nm, source_max_nm: the full source axis extent, nm.
    """

    grid: SpectralGrid
    values: NDArray[np.float64]
    missing_ranges_nm: tuple[tuple[float, float, str], ...]
    filled_ranges_nm: tuple[tuple[float, float], ...]
    fills_refused: int
    marked_samples: dict[str, int]
    noise_sigma_median: float | None
    noise_sigma_max: float | None
    source_max_step_nm: float
    source_valid_samples: int
    source_min_nm: float
    source_max_nm: float


@dataclass(frozen=True, slots=True)
class PackRow:
    """A resampled spectrum after rules R4 and R5.

    Attributes:
        values: the pack-grid values, NaN where missing, clipped into [0, 1].
        measured_ranges_nm: ``(low, high)`` of each run of finite values, in nm: from the
            lower bin edge of the run's first value to the upper bin edge of its last
            (bin edges of the pack grid: midpoints between values, the grid ends at the ends).
        measured_fraction: nanometres inside those ranges / (last - first grid wavelength).
        clipped_samples: number of pack values clipped.
        clip_max_excursion: largest distance outside [0, 1] before clipping (0 if none).
        clip_ranges_nm: ``(first_nm, last_nm, sign)`` for each run of consecutive clipped grid
            values of one sign: +1 above 1, -1 below 0.
    """

    values: NDArray[np.float64]
    measured_ranges_nm: tuple[tuple[float, float], ...]
    measured_fraction: float
    clipped_samples: int
    clip_max_excursion: float
    clip_ranges_nm: tuple[tuple[float, float, int], ...] = field(default=())


def axis_to_nm(
    wavelengths: NDArray[np.float64], values: NDArray[np.float32], unit: str, quantity: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert a stored axis to ascending nm and return it with float64 values.

    ``quantity`` must be a dimensionless point-sampled quantity (reflectance, transmittance,
    emissivity): its values are unchanged by a change of spectral variable, unlike a density
    (``docs/science/physics/spectral.md`` section 9). The caller has checked F8 (strictly
    monotonic).

    Raises:
        ValueError: for a unit other than nm, um, cm-1, or a spectral-density quantity.
        InvalidPhysicalInputError: a wavelength or wavenumber that is non-finite or not > 0.
        UnusableAxisError: fewer than 2 samples, ``values`` of another length, or an axis that
            is not strictly monotonic (duplicates or an unsorted axis).
    """
    if Quantity(quantity).is_spectral_density:
        raise ValueError(f"{quantity} is a spectral density; material packs hold fractions")
    if np.shape(wavelengths) != np.shape(values) or np.ndim(wavelengths) != 1:
        raise UnusableAxisError("wavelengths and values must be 1-D arrays of the same length")
    if len(wavelengths) < 2:
        raise UnusableAxisError(f"the axis has {len(wavelengths)} sample(s), at least 2 needed")
    steps = np.diff(np.asarray(wavelengths, dtype=np.float64))
    if not (np.all(steps > 0.0) or np.all(steps < 0.0)):
        raise UnusableAxisError("the axis is not strictly monotonic (duplicate or unsorted)")
    if unit == "nm":
        axis = np.array(wavelengths, dtype=np.float64)
        if not (np.all(np.isfinite(axis)) and np.all(axis > 0.0)):
            raise InvalidPhysicalInputError("wavelength_nm must be finite and > 0")
    elif unit == "um":
        axis = um_to_nm(wavelengths)
    elif unit == "cm-1":
        axis = wavenumber_cm1_to_nm(wavelengths)
    else:
        raise ValueError(f"unsupported wavelength unit {unit!r}")
    data = np.array(values, dtype=np.float64)
    if axis[0] > axis[-1]:
        axis = axis[::-1].copy()
        data = data[::-1].copy()
    return axis, data


def bandpass_median_nm(
    wavelengths: NDArray[np.float64],
    bandpass_fwhm: NDArray[np.float32] | None,
    unit: str,
    start_nm: float,
    stop_nm: float,
) -> float | None:
    """Median source bandpass (FWHM) over the pack range, in nm, or None if not stated.

    The source stores the FWHM in the unit of its axis. Converting a width to nm: for ``nm``
    it is unchanged; for ``um`` it is multiplied by 1000; for ``cm-1`` a width ``dv`` at
    wavenumber ``v`` is ``dλ = 1e7 dv / v²`` nm (differentiating ``λ = 1e7 / v``).

    Args:
        wavelengths: the source axis as stored, in ``unit``.
        bandpass_fwhm: the stored FWHM per sample (NaN where unknown), or None.
        unit: ``"nm"``, ``"um"`` or ``"cm-1"``.
        start_nm, stop_nm: the pack range, nm; only samples whose wavelength lies inside count.

    Returns:
        The median of the finite, positive widths of the samples inside the range, nm; None if
        there is none (or the column is absent).
    """
    if bandpass_fwhm is None:
        return None
    axis = np.asarray(wavelengths, dtype=np.float64)
    width = np.asarray(bandpass_fwhm, dtype=np.float64)
    if unit == "nm":
        centre_nm, width_nm = axis, width
    elif unit == "um":
        centre_nm, width_nm = axis * 1000.0, width * 1000.0
    elif unit == "cm-1":
        centre_nm, width_nm = 1.0e7 / axis, 1.0e7 * width / axis**2
    else:
        return None
    keep = (
        np.isfinite(width_nm) & (width_nm > 0.0) & (centre_nm >= start_nm) & (centre_nm <= stop_nm)
    )
    if not keep.any():
        return None
    return float(np.median(width_nm[keep]))


#: Upper bound on the source samples of the rows resampled at once.
_RESAMPLE_BLOCK_ELEMENTS: Final = 400_000
#: Upper bound on the elements of the padded block used for vectorised medians.
_MEDIAN_BLOCK_ELEMENTS: Final = 2_000_000


def _row_medians(block: NDArray[np.float64], counts: NDArray[np.intp]) -> NDArray[np.float64]:
    """Median of the first ``counts[i]`` entries of each row (the rest is padding that sorts
    after any value: NaN or +inf), sorted in place. Equal to ``np.median`` of those entries:
    the mean of the two middle values, ``(a + b) / 2``, is exact for ``a == b`` and the same
    sum and halving as ``np.mean``."""
    block.sort(axis=1)
    low = np.take_along_axis(block, ((counts - 1) // 2)[:, None], axis=1)[:, 0]
    high = np.take_along_axis(block, (counts // 2)[:, None], axis=1)[:, 0]
    return np.asarray(0.5 * (low + high))


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """``(first, last)`` index of each run of True."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def _scale_message(median: float, peak: float, limit: float) -> str:
    likely = (
        "percent (0-100) data"
        if median <= 100.0 * (1.0 + 1e-6)
        else "scaled integers (for example 0-10000)"
    )
    return (
        f"median value {median:.4g} (maximum {peak:.4g}) exceeds {limit:g}: this looks like "
        f"{likely}, not a fraction. OpenSpecLib requires fractions; the producer must divide "
        "by the scale factor. ORSS never rescales silently."
    )


def find_axis_holes(wavelength_nm: NDArray[np.float64], max_gap_nm: float) -> NDArray[np.intp]:
    """Indices ``k`` such that the interval between samples ``k`` and ``k + 1`` is an axis hole.

    A step ``Δ_k = λ_{k+1} - λ_k`` is a candidate when it exceeds ``max_gap_nm``. A hole must
    also exceed ``HOLE_RATIO`` (2.5) times the *typical step beside it*, so that a coarsely
    sampled instrument segment (every step 15 nm, say) is not a hole while a 60 nm omission in
    a 15 nm axis is (``docs/science/physics/materials.md`` section 4.4). The typical step depends on
    where the candidate lies:

    * A candidate in a run of consecutive candidates that has samples beyond it on both sides
      (the run is interior): the larger of the medians of the (up to) 5 narrow steps (not
      candidates) just before the run and just after it. The run's own steps never enter the
      reference, so a run of any length, 6 or 60 steps of 30 nm in a 1 nm axis, is a hole run
      (the earlier local median was itself wide in the middle of a run of 6 or more).
    * A run that touches an end of the axis: the median of the (up to 10) steps among the 5
      before and the 5 after the step tested, step itself left out. A coarse segment at an end
      (ECOSTRESS: 2 nm to 800 nm, then 20 nm; 86 steps) is the instrument's sampling, not a
      hole; only its first step, beside the fine steps, can be.

    Args:
        wavelength_nm: strictly increasing axis, nm.
        max_gap_nm: the gap limit, nm.

    Returns:
        Sorted step indices (an index into ``np.diff(wavelength_nm)``).
    """
    steps = np.diff(wavelength_nm)
    wide = steps > max_gap_nm * (1.0 + SNAP_RTOL)
    candidates = np.flatnonzero(wide)
    if candidates.size == 0:
        return candidates
    holes: list[int] = []
    interior: list[tuple[int, int]] = []
    edge_candidates: list[int] = []
    for first, last in _runs(wide):
        if first > 0 and last < steps.size - 1:
            interior.append((first, last))
        else:
            edge_candidates.extend(range(first, last + 1))
    for first, last in interior:
        before = steps[max(first - HOLE_NEIGHBOURS, 0) : first]
        after = steps[last + 1 : last + 1 + HOLE_NEIGHBOURS]
        # The steps beside a run are narrow by construction; farther ones may be wide.
        medians = [float(np.median(side)) for side in (before, after) if side.size]
        reference = max(medians)
        holes.extend(
            first + int(i) for i in np.flatnonzero(steps[first : last + 1] > HOLE_RATIO * reference)
        )
    if edge_candidates:
        edge = np.asarray(edge_candidates, dtype=np.intp)
        offsets = np.concatenate(
            [np.arange(-HOLE_NEIGHBOURS, 0), np.arange(1, HOLE_NEIGHBOURS + 1)]
        )
        index = edge[:, None] + offsets[None, :]
        inside = (index >= 0) & (index < steps.size)
        neighbours = np.where(inside, steps[np.clip(index, 0, steps.size - 1)], np.nan)
        has_neighbours = inside.any(axis=1)
        local = np.full(edge.size, np.inf)
        if has_neighbours.any():
            local[has_neighbours] = _row_medians(
                neighbours[has_neighbours], inside[has_neighbours].sum(axis=1)
            )
        holes.extend(edge[has_neighbours & (steps[edge] > HOLE_RATIO * local)].tolist())
    return np.array(sorted(holes), dtype=np.intp)


class _Residuals:
    """Cubic residuals of the usable finite samples of one spectrum (see
    :func:`estimate_noise`): ``position`` indexes the original arrays, ``centre`` the
    wavelengths, ``raw`` the residuals, ``scaled`` the residuals divided by
    ``sqrt(1 + sum w_j^2)`` (standard deviation sigma for independent noise), ``level`` the
    values."""

    __slots__ = ("centre", "level", "position", "raw", "scaled", "toward_next", "toward_previous")

    def __init__(
        self,
        position: NDArray[np.intp],
        centre: NDArray[np.float64],
        raw: NDArray[np.float64],
        scaled: NDArray[np.float64],
        level: NDArray[np.float64],
        toward_previous: NDArray[np.float64],
        toward_next: NDArray[np.float64],
    ) -> None:
        self.toward_previous = toward_previous
        self.toward_next = toward_next
        self.position = position
        self.centre = centre
        self.raw = raw
        self.scaled = scaled
        self.level = level


def _cubic_residuals(
    wavelength_nm: NDArray[np.float64], values: NDArray[np.float64], max_step_nm: float
) -> _Residuals | None:
    """The residuals of :func:`estimate_noise` for every sample with a cubic fit, or None."""
    finite_index = np.flatnonzero(np.isfinite(values))
    x, y = wavelength_nm[finite_index], values[finite_index]
    if x.size < 5:
        return None
    steps = np.diff(x)
    widest = np.maximum.reduce([steps[:-3], steps[1:-2], steps[2:-1], steps[3:]])
    usable = widest <= max_step_nm * (1.0 + 1e-6)
    if not usable.any():
        return None
    # Only the usable samples are fitted (a coarsely sampled spectrum costs nothing here).
    centre = x[2:-2][usable]
    neighbours_x = tuple(a[usable] for a in (x[:-4], x[1:-3], x[3:-1], x[4:]))
    neighbours_y = tuple(a[usable] for a in (y[:-4], y[1:-3], y[3:-1], y[4:]))
    level = y[2:-2][usable]
    residual = level.copy()
    norm = np.ones_like(residual)
    for j in range(4):
        weight = np.ones_like(centre)
        for k in range(4):
            if k != j:
                weight *= (centre - neighbours_x[k]) / (neighbours_x[j] - neighbours_x[k])
        residual -= weight * neighbours_y[j]
        norm += weight * weight
    return _Residuals(
        finite_index[2:-2][usable],
        centre,
        residual,
        np.abs(residual) / np.sqrt(norm),
        level,
        level - y[1:-3][usable],
        level - y[3:-1][usable],
    )


def _segment_axis(wavelength_nm: NDArray[np.float64]) -> NDArray[np.int64]:
    return np.arange(
        int(np.floor(wavelength_nm[0] / NOISE_SEGMENT_NM)),
        int(np.floor(wavelength_nm[-1] / NOISE_SEGMENT_NM)) + 1,
        dtype=np.int64,
    )


def _window_medians(
    centre: NDArray[np.float64],
    quantities: tuple[NDArray[np.float64], ...],
    segments: NDArray[np.int64],
    margin_nm: float,
    min_count: int,
) -> list[NDArray[np.float64]]:
    """For each segment ``k`` the median of each of ``quantities`` over the samples with
    ``centre`` in ``[25 k - margin, 25 (k + 1) + margin]`` (NaN where there are fewer than
    ``min_count`` samples). ``centre`` is ascending."""
    first = np.searchsorted(centre, segments * NOISE_SEGMENT_NM - margin_nm, side="left")
    last = np.searchsorted(centre, (segments + 1) * NOISE_SEGMENT_NM + margin_nm, side="right")
    counts = last - first
    results = [np.full(segments.size, np.nan) for _ in quantities]
    enough = np.flatnonzero(counts >= min_count)
    if enough.size:
        width = int(counts[enough].max())
        chunk = max(1, _MEDIAN_BLOCK_ELEMENTS // width)
        columns = np.arange(width)
        for begin in range(0, enough.size, chunk):
            w = enough[begin : begin + chunk]
            index = np.minimum(first[w][:, None] + columns[None, :], centre.size - 1)
            valid = columns[None, :] < counts[w][:, None]
            for result, quantity in zip(results, quantities, strict=True):
                block = np.where(valid, quantity[index], np.inf)
                result[w] = _row_medians(block, counts[w])
    return results


def estimate_noise(
    wavelength_nm: NDArray[np.float64], values: NDArray[np.float64], max_step_nm: float
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Sample-to-sample noise, robust to real spectral features, in windows of about 50 nm.

    For each finite sample ``i`` with its two neighbours on each side, ``r_i`` is ``y_i`` minus
    the cubic through the four neighbours (Lagrange form), and ``s_i = r_i / sqrt(1 + sum
    w_j^2)`` with ``w_j`` the Lagrange weights. For independent noise of standard deviation
    ``sigma``, ``s_i`` has standard deviation ``sigma``. For a smooth feature ``r_i`` is about
    ``h^4 f''''/24`` (``h`` the step): a cubic, not a straight line (a second difference), is
    used so that curvature does not read as noise. Measured on a synthetic doublet of two
    Gaussians 10 nm wide (FWHM), 0.1 deep, 20 nm apart, sampled every 2 nm: the largest window
    estimate is 4e-4 with the cubic and 5e-3 with a second difference, against a threshold of
    2e-3. The estimate for a window is ``sigma_hat = 1.4826 median |s_i|`` over the samples
    inside it (the robust scale of a zero-mean Gaussian), so that a few spikes or one narrow
    feature do not decide it.

    Only samples whose four neighbouring steps are all at most ``max_step_nm`` count: where
    the source is coarser, a feature's curvature term grows as ``h^4`` and cannot be told from
    noise (:func:`estimate_coarse_noise` screens those). A window needs ``NOISE_MIN_RESIDUALS``
    (12) such samples.

    Segments are ``[25 k, 25 (k + 1))`` nm; segment ``k`` gets the estimate of the window
    ``[25 k - 12.5, 25 (k + 1) + 12.5]``.

    Args:
        wavelength_nm: strictly increasing, nm.
        values: reflectance (fraction); NaN are skipped.
        max_step_nm: finest-spacing bound, nm.

    Returns:
        ``(segments, sigma_hat)``: segment indices ``k`` and the estimate per segment
        (reflectance units, NaN where the window has too few usable samples).
    """
    segments, sigma, _ = estimate_noise_and_level(wavelength_nm, values, max_step_nm)
    return segments, sigma


def estimate_noise_and_level(
    wavelength_nm: NDArray[np.float64], values: NDArray[np.float64], max_step_nm: float
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """:func:`estimate_noise` and, per segment, the median reflectance of the samples in the
    same window (the level the noise is compared with; NaN where there is no estimate)."""
    ks = _segment_axis(wavelength_nm)
    residuals = _cubic_residuals(wavelength_nm, values, max_step_nm)
    if residuals is None:
        return ks, np.full(ks.size, np.nan), np.full(ks.size, np.nan)
    margin = 0.5 * (NOISE_WINDOW_NM - NOISE_SEGMENT_NM)
    sigma, level = _window_medians(
        residuals.centre, (residuals.scaled, residuals.level), ks, margin, NOISE_MIN_RESIDUALS
    )
    return ks, 1.4826 * sigma, level


def estimate_coarse_noise(
    wavelength_nm: NDArray[np.float64], values: NDArray[np.float64], lag_nm: float
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Noise estimate that also sees noise in coarsely sampled or provider-smoothed data.

    The fine estimate (:func:`estimate_noise`) needs steps of at most 2 nm; at 10 nm a real
    feature cannot be told from noise by a cubic, and data a provider interpolated from a
    coarser native step to 1 nm look smooth at every 1 nm step although the noise of the native
    samples is still there. This estimate works at the lag ``L = lag_nm`` instead:
    ``d_i = y_i - (y(λ_i - L) + y(λ_i + L)) / 2`` with ``y`` the piecewise-linear interpolant of
    the finite samples, for every sample whose two adjacent steps are at most ``L``. For
    independent noise ``d_i`` has standard deviation ``sqrt(3/2) sigma`` at every lag; for a
    smooth feature it grows as ``L^2``. So per window of 150 nm (segment ``k``:
    ``[25 k - 62.5, 25 (k + 1) + 62.5]``) the function returns

    * ``sigma_L = 1.4826 median |d_i| / sqrt(3/2)`` at the lag ``L``,
    * ``ratio_up = sigma_2L / sigma_L``, the same at ``2 L``: about 1 for noise (about 1.2 for
      noise correlated over one native step), about 4 for curvature (a feature),
    * ``ratio_down = sigma_L / sigma_{L/2}``, the same toward the finer lag: about 1 for noise
      and about 4 for a feature; NaN where the data are too coarse for lag ``L / 2`` (steps
      above ``L / 2``: 10 nm data at ``L = 10`` nm have only the lags ``L`` and ``2 L``),
    * ``level``: the median value of the samples in the window.

    A window needs ``COARSE_MIN_RESIDUALS`` (10) residuals at each lag, else NaN (the finer
    lag is only an extra test).

    Args:
        wavelength_nm: strictly increasing, nm.
        values: reflectance (fraction); NaN are skipped.
        lag_nm: ``L``, nm, above 0.

    Returns:
        ``(segments, sigma_L, ratio_up, ratio_down, level)``, one entry per segment.
    """
    ks = _segment_axis(wavelength_nm)
    nan = np.full(ks.size, np.nan)
    finite = np.isfinite(values)
    x, y = wavelength_nm[finite], values[finite]
    if x.size < 5:
        return ks, nan, nan.copy(), nan.copy(), nan.copy()
    margin = 0.5 * (COARSE_WINDOW_NM - NOISE_SEGMENT_NM)

    def at_lag(
        lag: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        step_before = np.diff(x, prepend=-np.inf)
        step_after = np.diff(x, append=np.inf)
        ok = (
            (x - lag >= x[0])
            & (x + lag <= x[-1])
            & (step_before <= max(lag, 0.0) * (1.0 + 1e-6))
            & (step_after <= max(lag, 0.0) * (1.0 + 1e-6))
        )
        centre = x[ok]
        d = y[ok] - 0.5 * (np.interp(centre - lag, x, y) + np.interp(centre + lag, x, y))
        return centre, np.abs(d) / np.sqrt(1.5), y[ok]

    centre1, scaled1, level1 = at_lag(lag_nm)
    centre2, scaled2, _ = at_lag(2.0 * lag_nm)
    if centre1.size == 0 or centre2.size == 0:
        return ks, nan, nan.copy(), nan.copy(), nan.copy()
    sigma1, level = _window_medians(centre1, (scaled1, level1), ks, margin, COARSE_MIN_RESIDUALS)
    (sigma2,) = _window_medians(centre2, (scaled2,), ks, margin, COARSE_MIN_RESIDUALS)
    sigma1 = 1.4826 * sigma1
    sigma2 = 1.4826 * sigma2
    sigma_half = nan.copy()
    centre_half, scaled_half, _ = at_lag(0.5 * lag_nm)
    if centre_half.size:
        (found,) = _window_medians(centre_half, (scaled_half,), ks, margin, COARSE_MIN_RESIDUALS)
        sigma_half = 1.4826 * found
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_up = np.where(sigma1 > 0.0, sigma2 / sigma1, np.inf)
        ratio_down = np.where(sigma_half > 0.0, sigma1 / sigma_half, np.inf)
    ratio_up[~np.isfinite(sigma1) | ~np.isfinite(sigma2)] = np.nan
    ratio_down[~np.isfinite(sigma1) | ~np.isfinite(sigma_half)] = np.nan
    return ks, sigma1, ratio_up, ratio_down, level


def find_spikes(
    wavelength_nm: NDArray[np.float64],
    values: NDArray[np.float64],
    max_step_nm: float,
    *,
    sigma_factor: float,
    min_amplitude: float,
) -> NDArray[np.bool_]:
    """Isolated outliers: samples that depart from the cubic through their four neighbours.

    A sample (with a cubic fit, see :func:`estimate_noise`) is a spike when its scaled residual
    exceeds ``sigma_factor`` times the robust noise estimate of its 25 nm segment, its raw
    residual exceeds ``min_amplitude`` (reflectance units), it departs from both adjacent samples
    in the same direction by more than half of ``min_amplitude`` (the edge of a step or a plateau
    matches one neighbour and is not a spike), and its raw residual is the largest
    in magnitude of the usable samples within two positions (a spike also bends the cubics of
    its four neighbours, by up to 0.67 of its height, but not as much as its own). Segments
    without a noise estimate are not tested. The robust scale ignores isolated spikes, which is
    why the noise screen alone passes them (a spike of +0.25 on 5 % of the samples).

    Returns:
        A boolean mask over ``values``.
    """
    mask = np.zeros(values.size, dtype=bool)
    residuals = _cubic_residuals(wavelength_nm, values, max_step_nm)
    if residuals is None:
        return mask
    ks = _segment_axis(wavelength_nm)
    margin = 0.5 * (NOISE_WINDOW_NM - NOISE_SEGMENT_NM)
    (sigma,) = _window_medians(
        residuals.centre, (residuals.scaled,), ks, margin, NOISE_MIN_RESIDUALS
    )
    sigma = 1.4826 * sigma
    segment_of = np.floor(residuals.centre / NOISE_SEGMENT_NM).astype(np.int64) - ks[0]
    local_sigma = sigma[segment_of]
    magnitude = np.abs(residuals.raw)
    candidate = (
        np.isfinite(local_sigma)
        & (residuals.scaled > sigma_factor * local_sigma)
        & (magnitude > min_amplitude)
        # isolated: it departs from both adjacent samples, in the same direction (the edge of
        # a step or plateau matches one neighbour)
        & (residuals.toward_previous * residuals.toward_next > 0.0)
        & (
            np.minimum(np.abs(residuals.toward_previous), np.abs(residuals.toward_next))
            > 0.5 * min_amplitude
        )
    )
    if not candidate.any():
        return mask
    # Largest within two positions *of the original samples* (not of the usable subset).
    position = residuals.position
    largest = candidate.copy()
    for shift in (1, 2, 3, 4):
        near = position[shift:] - position[:-shift] <= 2
        larger_after = near & (magnitude[shift:] > magnitude[:-shift])
        larger_before = near & (magnitude[:-shift] >= magnitude[shift:])
        largest[:-shift] &= ~larger_after
        largest[shift:] &= ~larger_before
    mask[position[candidate & largest]] = True
    return mask


def find_provider_bridges(
    wavelength_nm: NDArray[np.float64],
    values: NDArray[np.float64],
    max_gap_nm: float,
    max_residual: float,
    min_width_nm: float = 0.0,
) -> NDArray[np.bool_]:
    """Samples a data provider drew as a straight line across a gap.

    A *bridge* is a maximal chain of consecutive finite samples ``a, a+1, ..., b`` (no missing
    sample between them) such that every sample strictly between the anchors ``a`` and ``b``
    lies within ``max_residual`` of the chord from ``(λ_a, y_a)`` to ``(λ_b, y_b)``, the
    anchors are more than ``max_gap_nm`` and at least ``min_width_nm`` apart and at least
    ``BRIDGE_MIN_INTERIOR`` (3) samples lie between them. The interior samples are marked; the
    anchors are measured values and stay. A candidate chain is split at its farthest sample
    until every piece lies within ``max_residual`` of its chord (Douglas and Peucker, 1973), so a
    long straight line is one bridge. A measured spectrum is not straight over more than 10 nm
    to within float32 rounding: the deviation of a smooth curve from its chord over a width ``W`` is
    ``f'' W^2 / 8``, which reaches 1e-6 over 20 nm only for ``f'' = 2e-8`` per nm squared. A
    tolerance of 1e-4 is not usable: many sources store four decimals, and 74 % of 2 141
    laboratory spectra of the release then contain such a "line"
    (``docs/science/physics/materials.md``
    section 4.4).

    Args:
        wavelength_nm: strictly increasing, nm.
        values: reflectance (fraction); NaN are skipped (and end a chain).
        max_gap_nm: the gap limit, nm.
        max_residual: reflectance units; 0 or less marks nothing.
        min_width_nm: the anchors must be at least this far apart (nm).

    Returns:
        A boolean mask over ``values``.
    """
    mask = np.zeros(values.size, dtype=bool)
    if max_residual <= 0.0 or values.size < BRIDGE_MIN_INTERIOR + 2:
        return mask
    limit = max_gap_nm * (1.0 + SNAP_RTOL)
    for first, last in _runs(np.isfinite(values)):
        if last - first + 1 < BRIDGE_MIN_INTERIOR + 2:
            continue
        x = wavelength_nm[first : last + 1]
        y = values[first : last + 1]
        # Necessary condition for a chord deviation below ``max_residual``: each sample is
        # within 2 ``max_residual`` of the line through its neighbours.
        before, after = x[1:-1] - x[:-2], x[2:] - x[1:-1]
        predicted = y[:-2] + (y[2:] - y[:-2]) * before / (before + after)
        straight = np.abs(y[1:-1] - predicted) < 2.0 * max_residual
        if int(straight.sum()) < BRIDGE_MIN_INTERIOR:
            continue
        for run_first, run_last in _runs(straight):
            # Interior samples run_first + 1 .. run_last + 1 of x; the anchors are one beyond.
            stack = [(run_first, run_last + 2)]
            while stack:
                lo, hi = stack.pop()
                span = x[hi] - x[lo]
                if hi - lo - 1 < BRIDGE_MIN_INTERIOR or span <= limit or span < min_width_nm:
                    continue
                chord = y[lo] + (y[hi] - y[lo]) * (x[lo + 1 : hi] - x[lo]) / (x[hi] - x[lo])
                deviation = np.abs(y[lo + 1 : hi] - chord)
                worst = int(np.argmax(deviation))
                if deviation[worst] < max_residual:
                    mask[first + lo + 1 : first + hi] = True
                else:  # Douglas-Peucker: split at the farthest sample, which stays an anchor
                    stack.append((lo, lo + 1 + worst))
                    stack.append((lo + 1 + worst, hi))
    return mask


def is_sunlit(light_source: str | None, geometry: str) -> bool:
    """True if a spectrum was measured under sunlight, so that the water-vapour absorption
    bands carry no surface signal (``ProcessingOptions.sunlit_water_bands_nm``).

    The rule: the row's ``measurement_light_source`` is ``sun`` (case-insensitive). If it
    states none, the geometry decides: ``hemispherical_conical`` and
    ``hemispherical_directional`` (a hemispherical illumination of a field target is the sky
    and the sun) are sunlit; every other geometry is not (laboratory lamps, FTIR sources and
    unknown illumination are not assumed to be the sun). In the OpenSpecLib v0.3.0 release every
    row with either of those two geometries states ``sun``.
    """
    if light_source is not None:
        return light_source.strip().casefold() == "sun"
    return geometry in {"hemispherical_conical", "hemispherical_directional"}


def clip_limit(options: ProcessingOptions) -> float:
    """The largest excursion outside [0, 1] a source sample may have and not be marked
    ``out_of_range``: ``clip_tolerance (1 + 1e-9)`` (the relative slack absorbs float32
    rounding of values such as 1.02). :func:`assess_pack_row` accepts a resampled value up to
    the same limit plus ``RESAMPLE_ROUNDING``, so a sample ``prepare`` admits cannot trip the
    internal-error check."""
    return float(options.clip_tolerance * (1.0 + SNAP_RTOL))


def coarse_noisy_mask(
    sigma: NDArray[np.float64],
    ratio_up: NDArray[np.float64],
    ratio_down: NDArray[np.float64],
    level: NDArray[np.float64],
    options: ProcessingOptions,
) -> NDArray[np.bool_]:
    """Which windows of :func:`estimate_coarse_noise` are noise
    (``docs/science/physics/materials.md``
    section 4.4): ``sigma`` above ``COARSE_THRESHOLD_FACTOR * noise_threshold`` and
    ``COARSE_RELATIVE_FACTOR * noise_relative_threshold * level``; ``ratio_up`` below
    ``COARSE_SCALE_RATIO``, or below ``COARSE_SCALE_RATIO_UNTESTED`` where ``ratio_down`` does
    not exist (NaN); and ``ratio_down``, where it exists, below ``COARSE_SCALE_RATIO``. A NaN
    estimate is never noisy."""
    estimate = np.nan_to_num(sigma, nan=0.0)
    relative = (
        COARSE_RELATIVE_FACTOR * options.noise_relative_threshold * np.nan_to_num(level, nan=0.0)
    )
    up_limit = np.where(np.isfinite(ratio_down), COARSE_SCALE_RATIO, COARSE_SCALE_RATIO_UNTESTED)
    mask: NDArray[np.bool_] = (
        (estimate > COARSE_THRESHOLD_FACTOR * options.noise_threshold)
        & (estimate > relative)
        & (np.nan_to_num(ratio_up, nan=np.inf) < up_limit)
        & (np.nan_to_num(ratio_down, nan=0.0) < COARSE_SCALE_RATIO)
    )
    return mask


def _noisy_segments(
    segments: NDArray[np.int64],
    sigma: NDArray[np.float64],
    level: NDArray[np.float64],
    options: ProcessingOptions,
) -> NDArray[np.int64]:
    """Segments whose estimate exceeds the absolute threshold and the relative one, that is
    ``noise_relative_threshold`` times the window's median reflectance."""
    estimate = np.nan_to_num(sigma, nan=0.0)
    relative = options.noise_relative_threshold * np.nan_to_num(level, nan=0.0)
    return segments[(estimate > options.noise_threshold) & (estimate > relative)]


def _clip_range(low: float, high: float, g0: float, g1: float) -> tuple[float, float] | None:
    low, high = max(low, g0), min(high, g1)
    return (low, high) if low <= high else None


def _flank_slope(
    axis: NDArray[np.float64], data: NDArray[np.float64], edge: int, step: int
) -> float | None:
    """Least-squares slope over the contiguous valid samples within ``FLANK_NM`` of ``edge``,
    going in direction ``step`` (-1 left, +1 right); None with fewer than 2 samples."""
    members = [edge]
    position = edge + step
    while (
        0 <= position < axis.size
        and np.isfinite(data[position])
        and abs(axis[position] - axis[edge]) <= FLANK_NM * (1.0 + SNAP_RTOL)
    ):
        members.append(position)
        position += step
    if len(members) < 2:
        return None
    x, y = axis[members], data[members]
    x_centred = x - x.mean()
    return float(np.dot(x_centred, y - y.mean()) / np.dot(x_centred, x_centred))


def _fill_gaps(
    axis: NDArray[np.float64], data: NDArray[np.float64], options: ProcessingOptions
) -> tuple[list[tuple[float, float]], int]:
    """Rule R2, in place on ``data``: returns the filled ranges and the refused count."""
    filled: list[tuple[float, float]] = []
    refused = 0
    limit = options.max_gap_nm * (1.0 + SNAP_RTOL)
    for start, stop in _runs(np.isnan(data)):
        if start == 0 or stop == axis.size - 1:
            continue  # never extrapolated
        left, right = start - 1, stop + 1
        width = float(axis[right] - axis[left])
        if width > limit:
            continue
        slope_left = _flank_slope(axis, data, left, -1)
        slope_right = _flank_slope(axis, data, right, +1)
        if slope_left is None or slope_right is None:
            refused += 1
            continue
        error = width * abs(slope_right - slope_left) / 8.0
        if error > options.max_fill_error * (1.0 + SNAP_RTOL):
            refused += 1
            continue
        data[start : stop + 1] = np.interp(
            axis[start : stop + 1], axis[[left, right]], data[[left, right]]
        )
        filled.append((float(axis[left]), float(axis[right])))
    return filled, refused


def prepare(
    wavelength_nm: NDArray[np.float64],
    values: NDArray[np.float64],
    *,
    grid: SpectralGrid,
    coverage_nm: tuple[float, float] | None,
    options: ProcessingOptions,
    sunlit: bool = False,
    simulated: bool = False,
) -> Prepared | Rejected:
    """Rules R1, R2 and R6 for one spectrum on an ascending nm axis (module docstring).

    Args:
        wavelength_nm: strictly increasing, nm.
        values: same length; NaN for missing.
        grid: the pack grid.
        coverage_nm: if given, the first to last finite source sample must cover it
            (``Selection.coverage_nm``); None for no such requirement.
        options: thresholds.
        sunlit: the spectrum was measured under sunlight (:func:`is_sunlit`): the water-vapour
            bands of ``options.sunlit_water_bands_nm`` are marked ``opaque_atmosphere``.
        simulated: the spectrum is modelled, not measured: it may be constant or run straight
            (an ideal flat panel), so the constant-spectrum and provider-bridge screens, which
            detect artefacts of measurement files, do not apply.

    Returns:
        :class:`Prepared`, or :class:`Rejected` with the reason and the numbers behind it.
    """
    g0, g1 = grid.start_nm, grid.stop_nm
    n = wavelength_nm.size
    finite_all = np.isfinite(values)
    if not finite_all.any():
        return Rejected(ReasonCode.INSUFFICIENT_COVERAGE, "every value is missing (NaN)")
    if coverage_nm is not None:
        lo, hi = coverage_nm
        first = int(np.argmax(finite_all))
        last = int(n - 1 - np.argmax(finite_all[::-1]))
        span_lo, span_hi = float(wavelength_nm[first]), float(wavelength_nm[last])
        if span_lo > lo * (1.0 + SNAP_RTOL) or span_hi < hi * (1.0 - SNAP_RTOL):
            return Rejected(
                ReasonCode.INSUFFICIENT_COVERAGE,
                f"measured (non-NaN) range [{span_lo:.6g}, {span_hi:.6g}] nm does not cover "
                f"the required [{lo:.6g}, {hi:.6g}] nm (axis [{wavelength_nm[0]:.6g}, "
                f"{wavelength_nm[-1]:.6g}] nm)",
            )
    if wavelength_nm[-1] <= g0 or wavelength_nm[0] >= g1:
        return Rejected(
            ReasonCode.INSUFFICIENT_COVERAGE,
            f"the source axis [{wavelength_nm[0]:.6g}, {wavelength_nm[-1]:.6g}] nm does not "
            f"overlap the pack range [{g0:.6g}, {g1:.6g}] nm",
        )
    context = NOISE_WINDOW_NM / 2.0 + FLANK_NM + options.max_gap_nm
    a = max(int(np.searchsorted(wavelength_nm, g0 - context, side="right")) - 1, 0)
    b = min(int(np.searchsorted(wavelength_nm, g1 + context, side="left")), n - 1)
    axis = np.array(wavelength_nm[a : b + 1], dtype=np.float64)
    data = np.array(values[a : b + 1], dtype=np.float64)
    if not bool(np.all(np.diff(axis) > 0.0)):
        return Rejected(
            ReasonCode.AXIS_UNUSABLE,
            "the source axis is not strictly increasing near the pack range "
            "(duplicate wavelengths?)",
        )
    if g0 < axis[0] <= g0 * (1.0 + SNAP_RTOL):
        axis[0] = g0
    if g1 > axis[-1] >= g1 * (1.0 - SNAP_RTOL):
        axis[-1] = g1
    in_range = (axis >= g0 * (1.0 - SNAP_RTOL)) & (axis <= g1 * (1.0 + SNAP_RTOL))
    finite = np.isfinite(data)
    finite_in = finite & in_range
    n_in = int(finite_in.sum())
    if n_in == 0:
        return Rejected(
            ReasonCode.INSUFFICIENT_COVERAGE,
            f"no finite value inside the pack range [{g0:.6g}, {g1:.6g}] nm",
        )

    values_in = data[finite_in]
    median = float(np.median(data[finite]))
    if median > options.scale_median_limit:
        return Rejected(
            ReasonCode.SCALE_SUSPECT,
            _scale_message(median, float(data[finite].max()), options.scale_median_limit),
        )
    tolerance = clip_limit(options)
    excursion = np.where(finite, np.maximum(data - 1.0, -data), 0.0)
    out_of_range = finite & (excursion > tolerance)
    n_out = int((out_of_range & in_range).sum())
    if n_out / n_in > options.max_out_of_range_fraction:
        peak, trough = float(values_in.max()), float(values_in.min())
        return Rejected(
            ReasonCode.OUT_OF_RANGE,
            f"{n_out} of {n_in} finite samples in the pack range ({n_out / n_in:.3g}) are "
            f"outside [-{options.clip_tolerance:g}, 1 + {options.clip_tolerance:g}], more than "
            f"max_out_of_range_fraction={options.max_out_of_range_fraction:g}; values span "
            f"[{trough:.6g}, {peak:.6g}], so the whole spectrum is suspect"
            + (
                "; reflectance factors (biconical, field geometries) can exceed 1 but cannot "
                "be used as an albedo"
                if peak > 1.0 + options.clip_tolerance
                else ""
            ),
        )

    if not simulated and n_in >= 2 and bool(np.all(values_in == values_in[0])):
        return Rejected(
            ReasonCode.CONSTANT_VALUES,
            f"all {n_in} finite values in the pack range equal {values_in[0]:.6g}: not a spectrum",
        )

    zero = np.zeros(axis.size, dtype=bool)
    nonzero_in = values_in[values_in != 0.0]
    pairs_are_fill = (
        options.zero_pair_min_median > 0.0
        and nonzero_in.size > 0
        and float(np.median(nonzero_in)) > options.zero_pair_min_median
    )
    zero_min = ZERO_PAIR_MIN if pairs_are_fill else ZERO_RUN_MIN
    for start, stop in _runs(finite & (data == 0.0)):
        if stop - start + 1 >= zero_min:
            zero[start : stop + 1] = True
    segments, sigma, level = estimate_noise_and_level(axis, data, options.noise_max_step_nm)
    noisy_segments = _noisy_segments(segments, sigma, level, options)
    estimated_sigma = sigma
    if options.coarse_noise_lag_nm > 0.0:
        coarse_k, coarse_sigma, coarse_up, coarse_down, coarse_level = estimate_coarse_noise(
            axis, data, options.coarse_noise_lag_nm
        )
        coarse_bad = coarse_noisy_mask(coarse_sigma, coarse_up, coarse_down, coarse_level, options)
        noisy_segments = np.union1d(noisy_segments, coarse_k[coarse_bad])
        if not np.isfinite(sigma).any():
            segments, estimated_sigma = coarse_k, coarse_sigma
    noisy = np.isin(np.floor(axis / NOISE_SEGMENT_NM).astype(np.int64), noisy_segments)
    pack_segments = (segments + 1) * NOISE_SEGMENT_NM > g0
    pack_segments &= segments * NOISE_SEGMENT_NM < g1
    estimated = estimated_sigma[pack_segments & np.isfinite(estimated_sigma)]
    holes = find_axis_holes(axis, options.max_gap_nm)

    opaque = np.zeros(axis.size, dtype=bool)
    if sunlit:
        for low, high in options.sunlit_water_bands_nm:
            opaque |= (axis >= low * (1.0 - SNAP_RTOL)) & (axis <= high * (1.0 + SNAP_RTOL))
    bridge = find_provider_bridges(
        axis,
        data,
        options.max_gap_nm,
        0.0 if simulated else options.bridge_max_residual,
        options.bridge_min_width_nm,
    )
    spike = np.zeros(axis.size, dtype=bool)
    if options.spike_sigma > 0.0:
        spike = find_spikes(
            axis,
            np.where(out_of_range, np.nan, data),  # already marked: not also a spike
            options.noise_max_step_nm,
            sigma_factor=options.spike_sigma,
            min_amplitude=options.spike_min_amplitude,
        )
    opaque &= finite
    bridge &= finite
    spike &= finite

    invalid = ~finite | out_of_range | zero | noisy | opaque | bridge | spike
    valid_in = int((~invalid & in_range).sum())
    if valid_in < options.min_source_samples:
        return Rejected(
            ReasonCode.TOO_FEW_SAMPLES,
            f"{valid_in} valid source samples in the pack range after marking, fewer than "
            f"min_source_samples={options.min_source_samples}: a set of bands, not a spectrum",
        )

    marks: list[tuple[float, float, str]] = []
    for mask, reason in (
        (~finite, MissingReason.NOT_FINITE),
        (out_of_range, MissingReason.OUT_OF_RANGE),
        (zero, MissingReason.ZERO_RUN),
        (noisy, MissingReason.NOISY),
        (opaque, MissingReason.OPAQUE_ATMOSPHERE),
        (bridge, MissingReason.INTERPOLATED_BY_PROVIDER),
        (spike, MissingReason.SPIKE),
    ):
        for start, stop in _runs(mask):
            marks.append((float(axis[start]), float(axis[stop]), str(reason)))
    for hole in holes.tolist():
        marks.append((float(axis[hole]), float(axis[hole + 1]), str(MissingReason.AXIS_HOLE)))
    missing_ranges_nm = []
    for low, high, why in marks:
        clipped = _clip_range(low, high, g0, g1)
        if clipped is not None:
            missing_ranges_nm.append((clipped[0], clipped[1], why))
    missing_ranges_nm.sort()
    marked = {
        str(MissingReason.NOT_FINITE): int((~finite).sum()),
        str(MissingReason.OUT_OF_RANGE): int(out_of_range.sum()),
        str(MissingReason.ZERO_RUN): int(zero.sum()),
        str(MissingReason.NOISY): int(noisy.sum()),
        str(MissingReason.OPAQUE_ATMOSPHERE): int(opaque.sum()),
        str(MissingReason.INTERPOLATED_BY_PROVIDER): int(bridge.sum()),
        str(MissingReason.SPIKE): int(spike.sum()),
        str(MissingReason.AXIS_HOLE): int(holes.size),
    }

    steps = np.diff(axis)
    keep_step = np.ones(steps.size, dtype=bool)
    keep_step[holes] = False
    overlapping = (axis[1:] > g0) & (axis[:-1] < g1) & keep_step
    max_step = float((steps[overlapping] if overlapping.any() else steps).max())

    data[invalid] = np.nan
    if holes.size:
        margin = np.minimum(HOLE_MARGIN_NM, 0.25 * steps[holes])
        inserted = np.column_stack([axis[holes] + margin, axis[holes + 1] - margin]).ravel()
        at = np.repeat(holes + 1, 2)
        axis = np.insert(axis, at, inserted)
        data = np.insert(data, at, np.nan)
    filled, refused = _fill_gaps(axis, data, options)
    try:
        source = SpectralGrid(axis)
    except InvalidGridError as exc:
        return Rejected(ReasonCode.AXIS_UNUSABLE, f"the source axis cannot form a grid: {exc}")
    filled_ranges = []
    for low, high in filled:
        clipped_fill = _clip_range(low, high, g0, g1)
        if clipped_fill is not None:
            filled_ranges.append(clipped_fill)
    return Prepared(
        grid=source,
        values=data,
        missing_ranges_nm=tuple(missing_ranges_nm),
        filled_ranges_nm=tuple(filled_ranges),
        fills_refused=refused,
        marked_samples=marked,
        noise_sigma_median=float(np.median(estimated)) if estimated.size else None,
        noise_sigma_max=float(estimated.max()) if estimated.size else None,
        source_max_step_nm=max_step,
        source_valid_samples=valid_in,
        source_min_nm=float(wavelength_nm[0]),
        source_max_nm=float(wavelength_nm[-1]),
    )


def _full_bin_edges(wavelength_nm: NDArray[np.float64]) -> NDArray[np.float64]:
    """Edges of the full bins: midpoints between neighbours; the first and last bins are
    symmetric about their grid point, using the adjacent step (``m + 1`` edges)."""
    edges = np.empty(wavelength_nm.size + 1)
    edges[1:-1] = 0.5 * (wavelength_nm[:-1] + wavelength_nm[1:])
    edges[0] = wavelength_nm[0] - (edges[1] - wavelength_nm[0])
    edges[-1] = wavelength_nm[-1] + (wavelength_nm[-1] - edges[-2])
    return edges


def resample_to_grid(
    source: SpectralGrid, values: NDArray[np.float64], target: SpectralGrid
) -> tuple[NDArray[np.float64], NDArray[np.int8]]:
    """Resample spectra from the source axis onto the pack grid, one decision per pack value.

    Let ``f`` be the piecewise-linear interpolant of the valid source samples
    (``docs/science/physics/materials.md`` section 4.5), ``λ_j`` a pack wavelength and
    ``[a_j, b_j]`` its *full bin*: edges at the midpoints to its neighbours, the first and
    last bins symmetric about their grid point (the adjacent step on both sides). Then

    1. **Bin mean** (``RULE_BIN_MEAN``): if ``[a_j, b_j]`` lies inside the source axis, no
       missing sample (NaN) lies on an interval of the interpolant that overlaps the bin, and
       at least two source samples ``a_j <= λ_i <= b_j`` exist,
       ``F_j = (1 / (b_j - a_j)) ∫ f(λ) dλ`` over the bin, exactly (trapezoids plus the two
       partial intervals at its edges).
    2. **Point value** (``RULE_POINT_VALUE``): otherwise, if ``λ_j`` is inside the source axis
       and the (one or two) valid samples that bracket it are not missing,
       ``F_j = (1 - t) f_k + t f_{k+1}``, ``t = (λ_j - λ_k) / (λ_{k+1} - λ_k)``; a grid
       wavelength on a sample takes that sample alone.
    3. **Missing** (``RULE_MISSING``): NaN, never extrapolated.

    Units: wavelengths nm; values are fractions (any quantity: the rules are linear). Valid for
    a strictly increasing source axis of at least two samples. The mean of a piecewise-linear
    function is bounded by its extreme values, so results stay within the range of the inputs.
    Every row is processed independently (no row's result depends on another).

    Args:
        source: the source axis (with NaN margin samples at holes).
        values: ``(S, n)`` with ``n = source.size``; NaN for missing.
        target: the pack grid (a :class:`SpectralGrid` has at least 2 points).

    Returns:
        ``(resampled, rule)``: float64 ``(S, m)`` (NaN where missing) and int8 ``(S, m)``
        with the rule code of each value.

    Reference: the mean of a piecewise-linear interpolant is the trapezoid-weighted mean
    (Press et al., *Numerical Recipes*, 3rd ed. 2007, section 4.1).
    """
    data = np.asarray(values, dtype=np.float64)
    rows_per_chunk = max(1, _RESAMPLE_BLOCK_ELEMENTS // source.size)  # bounds peak memory
    resampled = np.empty((data.shape[0], target.size))
    rule = np.empty((data.shape[0], target.size), dtype=np.int8)
    for begin in range(0, data.shape[0], rows_per_chunk):
        part = slice(begin, begin + rows_per_chunk)
        resampled[part], rule[part] = _resample_rows(source, data[part], target)
    return resampled, rule


def _resample_rows(
    source: SpectralGrid, data: NDArray[np.float64], target: SpectralGrid
) -> tuple[NDArray[np.float64], NDArray[np.int8]]:
    """The body of :func:`resample_to_grid` for a block of rows."""
    x = source.wavelength_nm
    g = target.wavelength_nm
    n = x.size
    edges = _full_bin_edges(g)
    lo, hi = edges[:-1], edges[1:]
    rows = data.shape[0]
    dx = np.diff(x)

    # Rule 2: point values.
    inside_pt = (g >= x[0]) & (g <= x[-1])
    k_pt = np.clip(np.searchsorted(x, g, side="right") - 1, 0, n - 2)
    frac = (g - x[k_pt]) / dx[k_pt]
    left, right = data[:, k_pt], data[:, k_pt + 1]
    point = (1.0 - frac) * left + frac * right
    point = np.where(frac == 0.0, left, np.where(frac == 1.0, right, point))
    point[:, ~inside_pt] = np.nan
    del left, right

    # Rule 1: bin means from the exact integral of the interpolant.
    in_bin = (np.searchsorted(x, hi, side="right") - np.searchsorted(x, lo, side="left")) >= 2
    eligible = (lo >= x[0]) & (hi <= x[-1]) & in_bin
    mean = np.full((rows, g.size), np.nan)
    if eligible.any():
        zero = np.where(np.isnan(data), 0.0, data)
        cumulative = np.zeros((rows, n))
        np.cumsum(0.5 * (zero[:, :-1] + zero[:, 1:]) * dx, axis=1, out=cumulative[:, 1:])
        bad = np.zeros((rows, n), dtype=np.int32)
        np.cumsum(np.isnan(data[:, :-1]) | np.isnan(data[:, 1:]), axis=1, out=bad[:, 1:])
        first = np.clip(np.searchsorted(x, lo, side="right") - 1, 0, n - 2)
        last = np.clip(np.searchsorted(x, hi, side="left") - 1, 0, n - 2)
        clean = bad[:, last + 1] == bad[:, first]
        del bad

        def integral_to(at: NDArray[np.float64]) -> NDArray[np.float64]:
            k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, n - 2)
            u = at - x[k]
            y0, y1 = zero[:, k], zero[:, k + 1]
            area: NDArray[np.float64] = cumulative[:, k] + u * (y0 + 0.5 * u * (y1 - y0) / dx[k])
            return area

        mean = (integral_to(hi) - integral_to(lo)) / (hi - lo)
        mean = np.where(clean & eligible, mean, np.nan)
    use_mean = np.isfinite(mean)
    resampled = np.where(use_mean, mean, point)
    rule = np.where(
        use_mean,
        np.int8(RULE_BIN_MEAN),
        np.where(np.isfinite(point), np.int8(RULE_POINT_VALUE), np.int8(RULE_MISSING)),
    ).astype(np.int8)
    return resampled, rule


def summarise_rules(rule: NDArray[np.int8]) -> tuple[str, float]:
    """``(resampling, step_ratio)`` record values of one spectrum from its rule codes.

    ``resampling`` is ``"bin_mean"`` when every finite pack value came from rule 1,
    ``"point_value"`` when every one came from rule 2, else ``"mixed"``; the second value is
    the share of the finite pack values that are bin means (0 to 1; stored in the record's
    ``step_ratio`` field, see ``docs/science/physics/materials.md`` section 4.5).
    """
    bins = int((rule == RULE_BIN_MEAN).sum())
    points = int((rule == RULE_POINT_VALUE).sum())
    share = bins / (bins + points) if bins + points else 0.0
    method = BIN_MEAN if points == 0 else POINT_VALUE if bins == 0 else MIXED
    return method, share


def point_value_ranges_nm(
    rule: NDArray[np.int8], grid: SpectralGrid
) -> tuple[tuple[float, float], ...]:
    """``(low, high)`` of each run of rule-2 pack values: from the lower bin edge of the run's
    first value to the upper bin edge of its last (the pack grid's own bin edges)."""
    return _grid_ranges(grid.bin_edges_nm, rule == RULE_POINT_VALUE)


def _grid_ranges(
    edges: NDArray[np.float64], mask: NDArray[np.bool_]
) -> tuple[tuple[float, float], ...]:
    return tuple((float(edges[a]), float(edges[b + 1])) for a, b in _runs(mask))


def coverage_span_nm(grid: SpectralGrid) -> tuple[float, float]:
    """The wavelength range over which the measured fraction of a pack row is computed.

    The pack range ``[grid.start_nm, grid.stop_nm]`` itself, unless it extends beyond
    ``COVERAGE_REFERENCE_NM`` (400 to 2500 nm) on either side *and* overlaps it: then its
    intersection with 400 to 2500 nm. Extending a pack below 400 nm or above 2500 nm, where the
    library's spectra rarely reach, then does not dilute the fraction of a spectrum that is
    well measured inside 400 to 2500 nm. A pack that does not overlap 400 to 2500 nm (thermal
    infrared) uses its whole range.
    """
    ref_lo, ref_hi = COVERAGE_REFERENCE_NM
    lo, hi = max(grid.start_nm, ref_lo), min(grid.stop_nm, ref_hi)
    if lo < hi:
        return lo, hi
    return grid.start_nm, grid.stop_nm


def assess_pack_row(
    resampled: NDArray[np.float64],
    grid: SpectralGrid,
    options: ProcessingOptions,
) -> PackRow | Rejected:
    """Rules R4 and R5 on one resampled spectrum (NaN where missing).

    Clipping happens here, on the pack values, so that averaging precedes clipping. A value in
    ``[-clip_tolerance, 0)`` or ``(1, 1 + clip_tolerance]`` is clipped and recorded; the
    measured fraction is the nanometre-weighted share of the pack range (first to last grid
    wavelength) with a finite value, weights from the grid's bin edges.

    Raises:
        MaterialError: a value beyond the clip tolerance (resampling cannot produce one from
            marked samples: an internal error).
    """
    finite = np.isfinite(resampled)
    values = np.array(resampled, dtype=np.float64)
    low = np.where(finite, -values, 0.0)
    high = np.where(finite, values - 1.0, 0.0)
    excursion_all = np.maximum(low, high)
    if excursion_all.size and float(excursion_all.max()) > clip_limit(options) + RESAMPLE_ROUNDING:
        raise MaterialError(
            f"internal error: a resampled value left [-{options.clip_tolerance:g}, "
            f"1 + {options.clip_tolerance:g}] ({float(excursion_all.max()):.6g} outside)"
        )
    below = finite & (values < 0.0)
    above = finite & (values > 1.0)
    clipped = below | above
    clip_ranges_nm: list[tuple[float, float, int]] = []
    wavelength = grid.wavelength_nm
    for mask, sign in ((above, 1), (below, -1)):
        for a, b in _runs(mask):
            clip_ranges_nm.append((float(wavelength[a]), float(wavelength[b]), sign))
    clip_ranges_nm.sort()
    peak = float(excursion_all[clipped].max()) if clipped.any() else 0.0
    values = np.where(finite, np.clip(values, 0.0, 1.0), np.nan)

    edges = grid.bin_edges_nm
    ranges = _grid_ranges(edges, finite)
    span_lo, span_hi = coverage_span_nm(grid)
    measured_nm = sum(max(0.0, min(b, span_hi) - max(a, span_lo)) for a, b in ranges)
    fraction = float(measured_nm / (span_hi - span_lo))
    if fraction < options.min_measured_fraction * (1.0 - SNAP_RTOL):
        where = (
            "of the pack range"
            if (span_lo, span_hi) == (grid.start_nm, grid.stop_nm)
            else f"of the pack range inside [{span_lo:g}, {span_hi:g}] nm"
        )
        return Rejected(
            ReasonCode.INSUFFICIENT_COVERAGE,
            f"measured fraction {where} is {fraction:.3f}, below "
            f"min_measured_fraction={options.min_measured_fraction:g}",
        )
    for lo, hi in options.required_ranges_nm:
        if not any(a <= lo * (1.0 + SNAP_RTOL) and b >= hi * (1.0 - SNAP_RTOL) for a, b in ranges):
            return Rejected(
                ReasonCode.INSUFFICIENT_COVERAGE,
                f"required range [{lo:.6g}, {hi:.6g}] nm is not fully measured (measured "
                f"fraction {fraction:.3f}; measured ranges "
                f"{[(round(a, 6), round(b, 6)) for a, b in ranges][:6]})",
            )
    return PackRow(
        values=values,
        measured_ranges_nm=ranges,
        measured_fraction=fraction,
        clipped_samples=int(clipped.sum()),
        clip_max_excursion=peak,
        clip_ranges_nm=tuple(clip_ranges_nm),
    )
