"""Per-spectrum processing: unit conversion, coverage, scale and range checks, clipping, gap
filling, and the choice of resampling method.

The steps and their justification are in ``docs/physics/materials.md`` section 4. In order:

1. **Axis to nm, ascending** (:func:`axis_to_nm`): ``λ = 1000 λ_µm`` or ``λ = 10⁷ / wavenumber``
   with :mod:`orss.core`; values are point samples (fractions), so they are not rescaled;
   a descending axis is reversed together with its values.
2. **Coverage**: the *measured* range (first to last non-NaN sample) must reach the
   required coverage; leading or trailing NaN is missing coverage, never filled.
3. **Working window**: from the last measured sample at or below the grid start to the
   first at or above the grid stop. Every later check looks only at this window, the samples
   that influence the pack values.
4. **Scale**: median above ``scale_median_limit`` -> refused as percent or scaled integers.
5. **Range**: values within ``clip_tolerance`` of [0, 1] are clipped and recorded; further
   out -> excluded.
6. **Gaps**: interior NaN runs bracketed by measured samples at most ``max_gap_nm`` apart are
   filled by linear interpolation in wavelength; wider ones exclude the spectrum or are kept
   as NaN.
7. **Method**: ``rebin`` when the grid's smallest step is at least ``rebin_min_step_ratio``
   times the window's largest source step, else ``interpolate``.

Floating-point snapping: a window end within 1e-9 relative of the grid end (unit-conversion
rounding such as 0.35 µm -> 350.00000000000006 nm) is moved onto the grid end, so a spectrum
that ends exactly at the grid end is not lost to rounding. That moves a wavelength by at most
2.5e-6 nm at 2500 nm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from orss.core import Quantity, SpectralGrid, um_to_nm, wavenumber_cm1_to_nm
from orss.errors import InvalidGridError, InvalidPhysicalInputError, UnusableAxisError
from orss.materials.report import ReasonCode
from orss.materials.selection import ProcessingOptions

__all__ = ["Prepared", "Rejected", "axis_to_nm", "prepare"]

#: Relative tolerance for float rounding in coverage and gap-width comparisons.
SNAP_RTOL: Final = 1e-9

INTERPOLATE: Final = "interpolate"
REBIN: Final = "rebin"


@dataclass(frozen=True, slots=True)
class Rejected:
    """A spectrum that fails a processing check."""

    reason: ReasonCode
    detail: str


@dataclass(frozen=True, slots=True)
class Prepared:
    """A spectrum ready to be resampled onto the pack grid.

    Attributes:
        grid: the working window's wavelengths, nm.
        values: values on ``grid``, clipped and gap-filled; NaN only in kept wide gaps.
        method: ``"interpolate"`` or ``"rebin"``.
        step_ratio: pack grid's smallest step / window's largest source step.
        gaps_filled_nm: ``(start, stop)`` of each filled gap: the bracketing measured
            wavelengths, nm.
        gaps_kept_nm: the same for gaps wider than the limit, kept as NaN.
        clipped_samples: number of window samples clipped into [0, 1].
        clip_max_excursion: largest distance of a clipped value outside [0, 1].
        source_min_nm, source_max_nm: the full source axis extent, nm.
    """

    grid: SpectralGrid
    values: NDArray[np.float64]
    method: str
    step_ratio: float
    gaps_filled_nm: tuple[tuple[float, float], ...]
    gaps_kept_nm: tuple[tuple[float, float], ...]
    clipped_samples: int
    clip_max_excursion: float
    source_min_nm: float
    source_max_nm: float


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


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """``(first, last)`` index of each run of True."""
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


def prepare(
    wavelength_nm: NDArray[np.float64],
    values: NDArray[np.float64],
    *,
    grid: SpectralGrid,
    coverage_nm: tuple[float, float],
    options: ProcessingOptions,
    grid_min_step_nm: float,
) -> Prepared | Rejected:
    """Steps 2 to 7 of the module docstring for one spectrum on an ascending nm axis.

    Args:
        wavelength_nm: strictly increasing, nm.
        values: same length; NaN for missing.
        grid: the pack grid.
        coverage_nm: required measured range, containing the grid's span.
        options: thresholds.
        grid_min_step_nm: the pack grid's smallest step, nm.
    """
    g0, g1 = grid.start_nm, grid.stop_nm
    lo, hi = coverage_nm
    measured = np.isfinite(values)
    if not measured.any():
        return Rejected(ReasonCode.INSUFFICIENT_COVERAGE, "every value is missing (NaN)")
    first = int(np.argmax(measured))
    last = int(measured.size - 1 - np.argmax(measured[::-1]))
    span_lo, span_hi = float(wavelength_nm[first]), float(wavelength_nm[last])
    if span_lo > lo * (1.0 + SNAP_RTOL) or span_hi < hi * (1.0 - SNAP_RTOL):
        return Rejected(
            ReasonCode.INSUFFICIENT_COVERAGE,
            f"measured (non-NaN) range [{span_lo:.6g}, {span_hi:.6g}] nm does not cover the "
            f"required [{lo:.6g}, {hi:.6g}] nm (axis [{wavelength_nm[0]:.6g}, "
            f"{wavelength_nm[-1]:.6g}] nm); a pack never extrapolates",
        )
    below = np.flatnonzero(measured & (wavelength_nm <= g0 * (1.0 + SNAP_RTOL)))
    above = np.flatnonzero(measured & (wavelength_nm >= g1 * (1.0 - SNAP_RTOL)))
    a, b = int(below[-1]), int(above[0])
    axis = np.array(wavelength_nm[a : b + 1], dtype=np.float64)
    data = np.array(values[a : b + 1], dtype=np.float64)
    if axis.size < 2:
        return Rejected(ReasonCode.AXIS_UNUSABLE, "the grid span holds fewer than 2 samples")
    axis[0] = min(axis[0], g0)
    axis[-1] = max(axis[-1], g1)

    finite = data[np.isfinite(data)]
    median = float(np.median(finite))
    peak, trough = float(finite.max()), float(finite.min())
    if median > options.scale_median_limit:
        return Rejected(
            ReasonCode.SCALE_SUSPECT, _scale_message(median, peak, options.scale_median_limit)
        )
    excursion = max(peak - 1.0, -trough, 0.0)
    if excursion > options.clip_tolerance * (1.0 + SNAP_RTOL):
        return Rejected(
            ReasonCode.OUT_OF_RANGE,
            f"values span [{trough:.6g}, {peak:.6g}] in the grid span, {excursion:.4g} outside "
            f"[0, 1], beyond the clip tolerance {options.clip_tolerance:g}"
            + (
                "; reflectance factors (biconical, field geometries) can exceed 1 but cannot "
                "be used as an albedo"
                if peak > 1.0
                else ""
            ),
        )
    outside = np.isfinite(data) & ((data < 0.0) | (data > 1.0))
    clipped = int(outside.sum())
    data = np.where(outside, np.clip(data, 0.0, 1.0), data)

    filled: list[tuple[float, float]] = []
    kept: list[tuple[float, float]] = []
    limit = options.max_gap_nm * (1.0 + SNAP_RTOL)
    for start, stop in _runs(np.isnan(data)):
        left, right = start - 1, stop + 1  # interior by construction: the window ends are finite
        width = float(axis[right] - axis[left])
        gap = (float(axis[left]), float(axis[right]))
        if width <= limit:
            data[start : stop + 1] = np.interp(
                axis[start : stop + 1], axis[[left, right]], data[[left, right]]
            )
            filled.append(gap)
        else:
            kept.append(gap)
    if kept and not options.keep_wide_gaps:
        widest = max(kept, key=lambda g: g[1] - g[0])
        return Rejected(
            ReasonCode.GAP_TOO_WIDE,
            f"missing values between {widest[0]:.6g} and {widest[1]:.6g} nm "
            f"({widest[1] - widest[0]:.4g} nm) exceed max_gap_nm={options.max_gap_nm:g}; "
            f"{len(kept)} such gap(s)",
        )
    try:
        source = SpectralGrid(axis)
    except InvalidGridError as exc:
        return Rejected(ReasonCode.AXIS_UNUSABLE, f"the source axis cannot form a grid: {exc}")
    step_ratio = grid_min_step_nm / float(np.diff(axis).max())
    method = REBIN if step_ratio >= options.rebin_min_step_ratio else INTERPOLATE
    return Prepared(
        grid=source,
        values=data,
        method=method,
        step_ratio=step_ratio,
        gaps_filled_nm=tuple(filled),
        gaps_kept_nm=tuple(kept),
        clipped_samples=clipped,
        clip_max_excursion=excursion if clipped else 0.0,
        source_min_nm=float(wavelength_nm[0]),
        source_max_nm=float(wavelength_nm[-1]),
    )
