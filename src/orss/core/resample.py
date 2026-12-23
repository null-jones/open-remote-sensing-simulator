"""Moving spectra between wavelength grids: :func:`interpolate` and :func:`rebin`.

The two functions answer different questions and are not interchangeable:

* :func:`interpolate` asks "what is the value *at* this wavelength?" It treats the source
  samples as point values of a smooth function joined by straight lines. Use it for
  quantities that are smooth on the scale of the source spacing and that you want to
  evaluate somewhere else: library reflectance, emissivity, transmittance of a smooth
  filter, or putting any spectrum on a *finer* grid.
* :func:`rebin` asks "what is the *average* over this bin?" It treats each source sample
  as the mean over its bin (see :class:`~orss.core.SpectralGrid`) and returns, for each
  target bin, the bin-overlap-weighted mean. Use it to move a quantity to a *coarser* grid
  when fine structure (absorption lines, a solar spectrum, a line-by-line transmittance)
  must be averaged rather than sampled. It conserves the integral.

Both write NaN for target wavelengths they cannot reach without extrapolating, and both
follow the core NaN rule: an output is NaN if and only if a NaN input has positive weight
in it. ``docs/science/physics/spectral.md`` has the equations and a worked example.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from orss.core._arrays import DEFAULT_MAX_OUTPUT_BYTES, FloatArray, SparseWeights
from orss.core.grid import SpectralGrid, require_grid
from orss.core.spectrum import Spectrum
from orss.errors import GridMismatchError

__all__ = ["interpolate", "interpolate_array", "rebin", "rebin_array"]


def _check_grids(
    source: object, target: object, *, method: str
) -> tuple[SpectralGrid, SpectralGrid]:
    """Validate both grids and refuse a target that cannot receive any value.

    The rule follows each method's own definition of "in range":

    * ``interpolate`` gives a value at every target wavelength inside the closed source span,
      so spans that share even one point (a single end point) are not disjoint: that point is
      evaluated and the rest of the result is NaN. Only spans with a gap between them raise.
    * ``rebin`` needs target bins wholly inside the source span, so the two spans must
      overlap with positive width; spans that merely touch raise.
    """
    src = require_grid("the source grid", source)
    tgt = require_grid("the target grid", target)
    low = max(src.start_nm, tgt.start_nm)
    high = min(src.stop_nm, tgt.stop_nm)
    spans = (
        f"the target grid [{tgt.start_nm!r}, {tgt.stop_nm!r}] nm and the source grid "
        f"[{src.start_nm!r}, {src.stop_nm!r}] nm"
    )
    if method == "interpolate" and low > high:
        raise GridMismatchError(
            f"{spans} share no wavelength, so every result would be NaN; check the units "
            "(micrometres passed as nanometres?)"
        )
    if method == "rebin" and low >= high:
        raise GridMismatchError(
            f"{spans} do not overlap with positive width, so no target bin lies inside the "
            "source and every result would be NaN; check the units (micrometres passed as "
            "nanometres?)"
        )
    return src, tgt


def _interpolation_weights(source: SpectralGrid, target: SpectralGrid) -> SparseWeights:
    x = source.wavelength_nm
    t = target.wavelength_nm
    n, m = x.size, t.size
    inside = (t >= x[0]) & (t <= x[-1])
    targets = np.flatnonzero(inside)
    tt = t[targets]
    # Left neighbour k with x[k] <= t < x[k+1]; the last source point uses the last interval.
    left = np.clip(np.searchsorted(x, tt, side="right") - 1, 0, n - 2)
    frac = (tt - x[left]) / (x[left + 1] - x[left])
    rows = np.concatenate([targets, targets])
    cols = np.concatenate([left, left + 1])
    weights = np.concatenate([1.0 - frac, frac])
    return SparseWeights(rows, cols, weights, (m, n), inside)


def _rebin_weights(source: SpectralGrid, target: SpectralGrid) -> SparseWeights:
    e = source.bin_edges_nm  # n + 1 edges; e[0] = first sample, e[-1] = last sample
    big_e = target.bin_edges_nm  # m + 1 edges
    n, m = source.size, target.size
    lo_edge, hi_edge = big_e[:-1], big_e[1:]
    inside = (lo_edge >= e[0]) & (hi_edge <= e[-1])
    targets = np.flatnonzero(inside)
    a, b = lo_edge[targets], hi_edge[targets]
    # Source bins i overlapping [a, b]: e[i] < b and e[i+1] > a.
    first = np.clip(np.searchsorted(e, a, side="right") - 1, 0, n - 1)
    last = np.clip(np.searchsorted(e, b, side="left") - 1, 0, n - 1)
    counts = last - first + 1
    rows = np.repeat(targets, counts)
    offsets = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    cols = np.repeat(first, counts) + offsets
    row_a = np.repeat(a, counts)
    row_b = np.repeat(b, counts)
    # Every candidate satisfies e[i] < b and e[i+1] > a, so its overlap is strictly positive.
    overlap = np.minimum(row_b, e[cols + 1]) - np.maximum(row_a, e[cols])
    weights = overlap / (row_b - row_a)
    return SparseWeights(rows, cols, weights, (m, n), inside)


def interpolate(spectrum: Spectrum, target: SpectralGrid) -> Spectrum:
    """Linear interpolation in wavelength onto ``target``: point values of a smooth function.

    Equation, for a target wavelength ``λ`` with ``λ_k <= λ <= λ_{k+1}``::

        f(λ) = (1 - t) f_k + t f_{k+1},   t = (λ - λ_k) / (λ_{k+1} - λ_k)

    Exact (to rounding) for functions linear in wavelength; error ``<= h^2 max|f''| / 8``
    for spacing ``h``. Monotone and bounded by its two neighbours.

    Out of range: a target outside ``[λ_0, λ_{n-1}]`` of the source gives NaN, never an
    extrapolated value. The end points themselves are in range. A target grid whose span
    shares no wavelength with the source's span (a gap between them) raises: that is a units
    mistake, not a partial overlap. A target that touches the source at exactly one end point
    does not raise: that point gets its value and the rest of the result is NaN.

    NaN: the result is NaN if a neighbour with non-zero weight is NaN. A target that falls
    exactly on a source wavelength uses that sample alone, so a NaN neighbour does not
    affect it.

    Args:
        spectrum: source spectrum, values ``(..., n)``.
        target: grid to evaluate on, ``m`` wavelengths, nm.

    Returns:
        A spectrum on ``target`` with values ``(..., m)`` and the same quantity.

    Raises:
        InvalidGridError: ``target`` is not a SpectralGrid.
        GridMismatchError: the two spans share no wavelength.

    Reference: Press et al., *Numerical Recipes*, 3rd ed. (2007).
    """
    source, target = _check_grids(spectrum.grid, target, method="interpolate")
    result = _interpolation_weights(source, target).apply(spectrum.values)
    return Spectrum._trusted(target, result, spectrum.quantity)


def rebin(spectrum: Spectrum, target: SpectralGrid) -> Spectrum:
    """Integral-conserving bin average onto ``target``: for moving to a coarser grid.

    Each source sample ``f_i`` is taken as the mean over its bin ``[e_i, e_{i+1}]`` (bins
    from :attr:`SpectralGrid.bin_edges_nm`). Each target value is the mean of that
    piecewise-constant function over the target bin ``[E_j, E_{j+1}]``::

        F_j = sum_i f_i * |[e_i, e_{i+1}] ∩ [E_j, E_{j+1}]| / (E_{j+1} - E_j)

    Properties: a constant is returned unchanged; rebinning onto the source grid itself is
    the identity; ``sum_j F_j W_j`` equals the integral of the source histogram over the
    target's span, so when the two spans are equal the trapezoid integral
    (:func:`~orss.core.integrate`) is conserved exactly up to rounding, nested or not.
    Rebinning onto a *finer* grid gives a staircase; use :func:`interpolate` for that.
    Because the end bins are half bins, the first and last target values average over
    ``[λ_0, (λ_0 + λ_1)/2]`` and ``[(λ_{m-2} + λ_{m-1})/2, λ_{m-1}]`` of the target grid:
    on a sloped spectrum they are biased by about a quarter of a target step times the
    slope.

    Out of range: a target bin not wholly inside the source span ``[λ_0, λ_{n-1}]`` gives
    NaN (partial coverage would need extrapolation). A target grid whose span does not
    overlap the source's with positive width (disjoint, or touching at one point) raises.

    Use it for targets much coarser than the source, or nested in it. On two grids of
    similar spacing that do not nest it is not exact even for linear spectra (10 nm to
    13 nm on a 1 %/nm slope: 0.7 % error); a product of structured spectra (two
    transmittances, irradiance times transmittance) must be formed on the fine grid and
    then rebinned, because bin averaging does not commute with multiplication.

    NaN: the result is NaN if any source bin overlapping the target bin by a positive length
    is NaN; source bins that only touch it at an edge do not count.

    Args:
        spectrum: source spectrum, values ``(..., n)``.
        target: grid of bin centres, ``m`` wavelengths, nm.

    Returns:
        A spectrum on ``target`` with values ``(..., m)`` and the same quantity.

    Raises:
        InvalidGridError: ``target`` is not a SpectralGrid.
        GridMismatchError: the two spans do not overlap with positive width.

    Reference: A. C. Carnall, "SpectRes: a fast spectral resampling tool in Python",
    arXiv:1705.05165 (2017), which uses the same bin-overlap scheme.
    """
    source, target = _check_grids(spectrum.grid, target, method="rebin")
    result = _rebin_weights(source, target).apply(spectrum.values)
    return Spectrum._trusted(target, result, spectrum.quantity)


def interpolate_array(
    values: ArrayLike,
    source_grid: SpectralGrid,
    target_grid: SpectralGrid,
    *,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> FloatArray:
    """:func:`interpolate` for plain arrays such as image cubes, without building a Spectrum.

    Same equation, range, NaN and overlap rules. Processes the input in bounded chunks.

    Args:
        values: shape ``(..., n)`` with ``n = source_grid.size``; any real dtype, any memory
            order; NaN or masked elements are missing; infinities are refused.
        source_grid: the wavelengths of the last axis of ``values``.
        target_grid: the ``m`` wavelengths to evaluate at.
        max_output_bytes: refuse inputs whose output would be larger than this (default
            8 GiB), before allocating anything.

    Returns:
        float64 array of shape ``(..., m)``, whatever the input dtype (big- or little-endian
        float32 input is read exactly and the result is native float64).

    Raises:
        InvalidGridError, GridMismatchError, SpectrumShapeError, InvalidSpectrumError.
        OutputTooLargeError: the output would exceed ``max_output_bytes``; process the input
            in tiles.
    """
    source, target = _check_grids(source_grid, target_grid, method="interpolate")
    return _interpolation_weights(source, target).apply(values, max_output_bytes=max_output_bytes)


def rebin_array(
    values: ArrayLike,
    source_grid: SpectralGrid,
    target_grid: SpectralGrid,
    *,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> FloatArray:
    """:func:`rebin` for plain arrays such as image cubes, without building a Spectrum.

    Same equation, range, NaN and overlap rules. Processes the input in bounded chunks.

    Args:
        values: shape ``(..., n)`` with ``n = source_grid.size``; any real dtype, any memory
            order; NaN or masked elements are missing; infinities are refused.
        source_grid: the wavelengths of the last axis of ``values``.
        target_grid: the ``m`` bin centres to average onto.
        max_output_bytes: refuse inputs whose output would be larger than this (default
            8 GiB), before allocating anything.

    Returns:
        float64 array of shape ``(..., m)``, whatever the input dtype (big- or little-endian
        float32 input is read exactly and the result is native float64).

    Raises:
        InvalidGridError, GridMismatchError, SpectrumShapeError, InvalidSpectrumError.
        OutputTooLargeError: the output would exceed ``max_output_bytes``; process the input
            in tiles.
    """
    source, target = _check_grids(source_grid, target_grid, method="rebin")
    return _rebin_weights(source, target).apply(values, max_output_bytes=max_output_bytes)
