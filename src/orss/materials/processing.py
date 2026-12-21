"""Per-spectrum processing: unit conversion, marking of samples that cannot be trusted, narrow
gap filling, and the checks on the pack-grid result.

The rules and their justification are in ``docs/physics/materials.md`` section 4. In order:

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
    "estimate_noise",
    "find_axis_holes",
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

#: A source step is an axis hole only if it exceeds this multiple of the local median step.
HOLE_RATIO: Final = 2.5
#: "Local" median step: the steps among this many before and this many after the step tested.
HOLE_NEIGHBOURS: Final = 5
#: Three or more consecutive exact zeros are a fill value, not a measurement.
ZERO_RUN_MIN: Final = 3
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
#: Resampled values can leave the clip tolerance only by rounding, at most this much.
RESAMPLE_ROUNDING: Final = 1e-12


class MissingReason(StrEnum):
    """Why a range of the source is treated as missing (rule R1)."""

    NOT_FINITE = "not_finite"
    AXIS_HOLE = "axis_hole"
    OUT_OF_RANGE = "out_of_range"
    ZERO_RUN = "zero_run"
    NOISY = "noisy"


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
        missing_ranges: ``(low_nm, high_nm, reason)`` of every range marked missing, clipped
            to the pack range. A sample range is first to last marked sample; an axis hole is
            the interval between the two source wavelengths that bracket it. Ranges later
            filled are included (see ``filled_ranges_nm``).
        filled_ranges_nm: ``(low, high)``, the bracketing valid wavelengths of each fill.
        fills_refused: runs of missing samples narrow enough to fill that the curvature guard
            or a lack of flank samples refused.
        marked_samples: reason -> number of source samples in the window marked for it
            (an axis hole counts its two bracketing steps as 0: it marks an interval, not
            samples; see ``missing_ranges``).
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
    missing_ranges: tuple[tuple[float, float, str], ...]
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
        clip_ranges: ``(first_nm, last_nm, sign)`` for each run of consecutive clipped grid
            values of one sign: +1 above 1, -1 below 0.
    """

    values: NDArray[np.float64]
    measured_ranges_nm: tuple[tuple[float, float], ...]
    measured_fraction: float
    clipped_samples: int
    clip_max_excursion: float
    clip_ranges: tuple[tuple[float, float, int], ...] = field(default=())


def axis_to_nm(
    wavelengths: NDArray[np.float64], values: NDArray[np.float32], unit: str, quantity: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert a stored axis to ascending nm and return it with float64 values.

    ``quantity`` must be a dimensionless point-sampled quantity (reflectance, transmittance,
    emissivity): its values are unchanged by a change of spectral variable, unlike a density
    (``docs/physics/spectral.md`` section 9). The caller has checked F8 (strictly monotonic).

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

    A step ``Δ_k = λ_{k+1} - λ_k`` is a hole when it exceeds ``max_gap_nm`` **and** exceeds
    ``HOLE_RATIO`` (2.5) times the local median step: the median of the (up to 10) steps among
    the 5 before and the 5 after step ``k``, step ``k`` itself left out. The second condition
    keeps a coarsely sampled instrument segment (every step 15 nm, say) from being a hole,
    while a 60 nm omission in a 15 nm axis is one (``docs/physics/materials.md`` section 4.4).

    Args:
        wavelength_nm: strictly increasing axis, nm.
        max_gap_nm: the gap limit, nm.

    Returns:
        Sorted step indices (an index into ``np.diff(wavelength_nm)``).
    """
    steps = np.diff(wavelength_nm)
    candidates = np.flatnonzero(steps > max_gap_nm * (1.0 + SNAP_RTOL))
    if candidates.size == 0:
        return candidates
    offsets = np.concatenate([np.arange(-HOLE_NEIGHBOURS, 0), np.arange(1, HOLE_NEIGHBOURS + 1)])
    index = candidates[:, None] + offsets[None, :]
    inside = (index >= 0) & (index < steps.size)
    neighbours = np.where(inside, steps[np.clip(index, 0, steps.size - 1)], np.nan)
    has_neighbours = inside.any(axis=1)
    local = np.full(candidates.size, np.inf)
    if has_neighbours.any():
        local[has_neighbours] = _row_medians(
            neighbours[has_neighbours], inside[has_neighbours].sum(axis=1)
        )
    holes: NDArray[np.intp] = candidates[has_neighbours & (steps[candidates] > HOLE_RATIO * local)]
    return holes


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
    noise. A window needs ``NOISE_MIN_RESIDUALS`` (12) such samples.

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
    finite = np.isfinite(values)
    x, y = wavelength_nm[finite], values[finite]
    ks = np.arange(
        int(np.floor(wavelength_nm[0] / NOISE_SEGMENT_NM)),
        int(np.floor(wavelength_nm[-1] / NOISE_SEGMENT_NM)) + 1,
        dtype=np.int64,
    )
    sigma = np.full(ks.size, np.nan)
    if x.size < 5:
        return ks, sigma
    steps = np.diff(x)
    widest = np.maximum.reduce([steps[:-3], steps[1:-2], steps[2:-1], steps[3:]])
    usable = widest <= max_step_nm * (1.0 + 1e-6)
    if not usable.any():
        return ks, sigma
    # Only the usable samples are fitted (a coarsely sampled spectrum costs nothing here).
    centre = x[2:-2][usable]
    neighbours_x = tuple(a[usable] for a in (x[:-4], x[1:-3], x[3:-1], x[4:]))
    neighbours_y = tuple(a[usable] for a in (y[:-4], y[1:-3], y[3:-1], y[4:]))
    residual = y[2:-2][usable]
    norm = np.ones_like(residual)
    for j in range(4):
        weight = np.ones_like(centre)
        for k in range(4):
            if k != j:
                weight *= (centre - neighbours_x[k]) / (neighbours_x[j] - neighbours_x[k])
        residual -= weight * neighbours_y[j]
        norm += weight * weight
    scaled = np.abs(residual) / np.sqrt(norm)
    margin = 0.5 * (NOISE_WINDOW_NM - NOISE_SEGMENT_NM)
    first = np.searchsorted(centre, ks * NOISE_SEGMENT_NM - margin, side="left")
    last = np.searchsorted(centre, (ks + 1) * NOISE_SEGMENT_NM + margin, side="right")
    counts = last - first
    enough = np.flatnonzero(counts >= NOISE_MIN_RESIDUALS)
    if enough.size:
        width = int(counts[enough].max())
        chunk = max(1, _MEDIAN_BLOCK_ELEMENTS // width)
        columns = np.arange(width)
        for begin in range(0, enough.size, chunk):
            w = enough[begin : begin + chunk]
            index = np.minimum(first[w][:, None] + columns[None, :], scaled.size - 1)
            block = np.where(columns[None, :] < counts[w][:, None], scaled[index], np.inf)
            sigma[w] = 1.4826 * _row_medians(block, counts[w])
    return ks, sigma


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
) -> Prepared | Rejected:
    """Rules R1, R2 and R6 for one spectrum on an ascending nm axis (module docstring).

    Args:
        wavelength_nm: strictly increasing, nm.
        values: same length; NaN for missing.
        grid: the pack grid.
        coverage_nm: if given, the first to last finite source sample must cover it
            (``Selection.coverage_nm``); None for no such requirement.
        options: thresholds.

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
    tolerance = options.clip_tolerance * (1.0 + SNAP_RTOL)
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

    if n_in >= 2 and bool(np.all(values_in == values_in[0])):
        return Rejected(
            ReasonCode.CONSTANT_VALUES,
            f"all {n_in} finite values in the pack range equal {values_in[0]:.6g}: not a spectrum",
        )

    zero = np.zeros(axis.size, dtype=bool)
    for start, stop in _runs(finite & (data == 0.0)):
        if stop - start + 1 >= ZERO_RUN_MIN:
            zero[start : stop + 1] = True
    segments, sigma = estimate_noise(axis, data, options.noise_max_step_nm)
    noisy_segments = segments[np.nan_to_num(sigma, nan=0.0) > options.noise_threshold]
    noisy = np.isin(np.floor(axis / NOISE_SEGMENT_NM).astype(np.int64), noisy_segments)
    pack_segments = (segments + 1) * NOISE_SEGMENT_NM > g0
    pack_segments &= segments * NOISE_SEGMENT_NM < g1
    estimated = sigma[pack_segments & np.isfinite(sigma)]
    holes = find_axis_holes(axis, options.max_gap_nm)

    invalid = ~finite | out_of_range | zero | noisy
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
    ):
        for start, stop in _runs(mask):
            marks.append((float(axis[start]), float(axis[stop]), str(reason)))
    for hole in holes.tolist():
        marks.append((float(axis[hole]), float(axis[hole + 1]), str(MissingReason.AXIS_HOLE)))
    missing_ranges = []
    for low, high, why in marks:
        clipped = _clip_range(low, high, g0, g1)
        if clipped is not None:
            missing_ranges.append((clipped[0], clipped[1], why))
    missing_ranges.sort()
    marked = {
        str(MissingReason.NOT_FINITE): int((~finite).sum()),
        str(MissingReason.OUT_OF_RANGE): int(out_of_range.sum()),
        str(MissingReason.ZERO_RUN): int(zero.sum()),
        str(MissingReason.NOISY): int(noisy.sum()),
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
        missing_ranges=tuple(missing_ranges),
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
    (``docs/physics/materials.md`` section 4.5), ``λ_j`` a pack wavelength and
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
    ``step_ratio`` field, see ``docs/physics/materials.md`` section 4.5).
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
    if (
        excursion_all.size
        and float(excursion_all.max()) > options.clip_tolerance + RESAMPLE_ROUNDING
    ):
        raise MaterialError(
            f"internal error: a resampled value left [-{options.clip_tolerance:g}, "
            f"1 + {options.clip_tolerance:g}] ({float(excursion_all.max()):.6g} outside)"
        )
    below = finite & (values < 0.0)
    above = finite & (values > 1.0)
    clipped = below | above
    clip_ranges: list[tuple[float, float, int]] = []
    wavelength = grid.wavelength_nm
    for mask, sign in ((above, 1), (below, -1)):
        for a, b in _runs(mask):
            clip_ranges.append((float(wavelength[a]), float(wavelength[b]), sign))
    clip_ranges.sort()
    peak = float(excursion_all[clipped].max()) if clipped.any() else 0.0
    values = np.where(finite, np.clip(values, 0.0, 1.0), np.nan)

    edges = grid.bin_edges_nm
    ranges = _grid_ranges(edges, finite)
    measured_nm = sum(b - a for a, b in ranges)
    fraction = float(measured_nm / (grid.stop_nm - grid.start_nm))
    if fraction < options.min_measured_fraction * (1.0 - SNAP_RTOL):
        return Rejected(
            ReasonCode.INSUFFICIENT_COVERAGE,
            f"measured fraction of the pack range is {fraction:.3f}, below "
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
        clip_ranges=tuple(clip_ranges),
    )
