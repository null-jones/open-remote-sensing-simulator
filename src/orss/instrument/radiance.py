"""Band radiance and the radiometric equation (radiance to signal electrons).

The radiometric equation is split in two so that a later step (the spatial blur of WP-3.x) can
sit between them, and so that a user interface can show the sensitivity of each band:

* :func:`band_photon_radiance`: the **photon-weighted band integration**, per band the
  response-weighted mean of the *photon* radiance, ``sum_i q_i L_i lambda_i / (h c)``; the
  factor ``lambda/(h c)`` is folded into the weights once (:func:`photon_band_weights`), not
  applied to each block of the cube.
* :func:`band_responsivity_electrons`: the **per-band responsivity**
  ``t QE tau A Omega W_eff`` in electrons per unit band-mean photon radiance.

:func:`signal_electrons` is their product.

Both functions take an at-aperture spectral radiance array of shape ``(..., n)`` on a
:class:`~orss.core.SpectralGrid` and a :class:`~orss.core.BandSet` compiled on that grid.
The band set's constructor already refused grids that do not resolve the bands, so the
core's guard cannot be bypassed here: there is no code path that integrates a band on a grid
that failed it.

**Memory.** The cube is processed in blocks of whole leading-axis slices (rows). A block holds
at most ``max_chunk_bytes`` of float64 radiance (default 32 MiB, but never less than one row),
and the functions allocate, besides the output, at most about three such blocks (the float64
copy, one temporary for the checks and the product), so peak extra memory is
``~3 * max(max_chunk_bytes, one row)`` plus the output, whatever the cube's size.

**Thread safety.** All functions are pure (no shared state; the band set and grid are
immutable), so they may be called from several threads at once.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import constants

from orss.core import BandSet, SpectralGrid
from orss.errors import (
    BandCoverageError,
    GridMismatchError,
    InstrumentShapeError,
    InvalidSignalError,
)
from orss.instrument._validate import (
    as_real_array,
    check_output_bytes,
    integer,
    require_instance,
)
from orss.instrument.limits import DEFAULT_MAX_OUTPUT_BYTES
from orss.instrument.params import DetectorParameters

__all__ = [
    "DEFAULT_MAX_CHUNK_BYTES",
    "BandRadiance",
    "band_photon_radiance",
    "band_radiance",
    "band_responsivity_electrons",
    "photon_band_weights",
    "signal_electrons",
]

FloatArray = NDArray[np.float64]

DEFAULT_MAX_CHUNK_BYTES = 32 * 2**20

_HC_J_M = constants.h * constants.c  # J m (exact SI values)
_NM_TO_M = 1e-9

#: Smallest band coverage the radiometry accepts, whatever ``min_coverage`` the band set was
#: built with. The band integral needs the radiance of the whole band; a band cut by the grid
#: edge has a renormalised mean but an integral that would treat the radiance beyond the grid
#: as zero (12% low at coverage 0.88), so it is refused rather than approximated.
MIN_BAND_COVERAGE = 1.0 - 1e-3


@dataclass(frozen=True)
class BandRadiance:
    """Per-band radiance of a cube.

    Attributes:
        mean_radiance_w_m2_sr_nm: response-weighted mean ``∫ R L dλ / ∫ R dλ``,
            W m^-2 sr^-1 nm^-1, shape ``(..., n_bands)``.
        integrated_radiance_w_m2_sr: band-integrated radiance ``∫ R L dλ`` with ``R``
            peak-normalised (max 1), W m^-2 sr^-1, same shape.
    """

    mean_radiance_w_m2_sr_nm: FloatArray
    integrated_radiance_w_m2_sr: FloatArray


def _check_setup(grid: Any, band_set: Any) -> tuple[SpectralGrid, BandSet]:
    require_instance("grid", grid, SpectralGrid, "build one with SpectralGrid.regular")
    require_instance("band_set", band_set, BandSet, "see band_set_from_spec")
    if band_set.grid != grid:
        raise GridMismatchError(
            f"the band set was compiled on {band_set.grid!r} but the radiance is on {grid!r}; "
            "build the BandSet on the radiance cube's grid"
        )
    short = np.flatnonzero(np.asarray(band_set.coverage) < MIN_BAND_COVERAGE)
    if short.size:
        raise BandCoverageError(
            f"band(s) at index {short.tolist()} have coverage "
            f"{[round(float(band_set.coverage[i]), 4) for i in short]} of the grid "
            f"{grid.wavelength_nm[0]:g} to {grid.wavelength_nm[-1]:g} nm, below "
            f"{MIN_BAND_COVERAGE:g}: the radiance beyond the grid is unknown, so the band "
            "integral would be biased low. Extend the grid so that every band lies inside it"
        )
    return grid, band_set


def _check_inputs(
    cube: object, grid: object, band_set: object, max_chunk_bytes: object
) -> NDArray[Any]:
    checked_grid, _ = _check_setup(grid, band_set)
    array = as_real_array("radiance_w_m2_sr_nm", cube)
    if array.ndim < 1 or array.shape[-1] != checked_grid.size:
        raise InstrumentShapeError(
            f"radiance must have shape (..., {checked_grid.size}) to match the grid; got "
            f"{array.shape}"
        )
    integer("max_chunk_bytes", max_chunk_bytes, minimum=1)
    return array


def _check_band_output(
    name: str, array: NDArray[Any], n_bands: int, bytes_per_element: int, limit: object
) -> None:
    """Refuse, before allocating, an output of ``(pixels, n_bands)`` above ``limit`` bytes."""
    n_pixels = math.prod(array.shape[:-1]) if array.ndim > 1 else 1
    check_output_bytes(name, n_pixels * n_bands, bytes_per_element, limit)


def _blocks(array: NDArray[Any], max_chunk_bytes: int) -> Iterator[slice]:
    """Row slices (axis 0) of at most ``max_chunk_bytes`` float64 each, at least one row."""
    per_row = math.prod(array.shape[1:]) * 8
    step = max(1, max_chunk_bytes // per_row)
    for start in range(0, array.shape[0], step):
        yield slice(start, min(start + step, array.shape[0]))


def _real_block(block: NDArray[Any], masked_pixels: NDArray[np.bool_] | None = None) -> FloatArray:
    """A float64 block, refusing infinity and negative radiance (NaN stays: it marks missing).

    ``masked_pixels`` (shape of the block without its last axis; True where the caller has
    marked the pixel invalid in every band) exempts those pixels: their spectrum may hold
    negative or infinite values (atmospheric correction produces negative radiance) and is
    replaced by 0, since the result there is overwritten by the no-data value anyway. The input
    is never modified.
    """
    values: FloatArray = np.asarray(block, dtype=np.float64)
    bad = np.isinf(values) | (values < 0)
    if bad.any():
        bad_pixel = bad.any(axis=-1)
        if masked_pixels is None or (bad_pixel & ~masked_pixels).any():
            raise InvalidSignalError(
                "radiance_w_m2_sr_nm must be non-negative and finite (NaN marks a missing value): "
                "negative radiance has no photon count; check the units (W m^-2 sr^-1 nm^-1) "
                "and any atmospheric correction that produced it; a pixel with negative or "
                "infinite radiance is accepted only if valid marks it False in every band"
            )
        values = np.where(bad_pixel[..., np.newaxis], 0.0, values)
    return values


def _band_integral_nm(band_set: BandSet) -> FloatArray:
    """``∫ R dλ`` over the part of each band on the grid, nm: ``coverage * equivalent width``
    with ``R`` peak-normalised."""
    result: FloatArray = np.asarray(band_set.coverage * band_set.equivalent_width_nm)
    return result


def photon_band_weights(grid: SpectralGrid, band_set: BandSet) -> FloatArray:
    """Weights that turn an energy radiance spectrum into band-mean photon radiance.

    Equation: ``w[b, i] = q[b, i] * lambda_i / (h c)`` with ``q`` the core's band weights
    (non-negative, each band summing to 1) and ``lambda_i`` in metres, so that
    ``sum_i w[b, i] L_i`` is the response-weighted mean of the photon radiance of band ``b``.
    The conversion ``lambda/(h c)`` is folded into the weights once, instead of being applied
    to every spectrum of the cube.

    Args:
        grid: the wavelength grid, nm.
        band_set: bands compiled on ``grid``.

    Returns:
        Shape ``(n_bands, n)``, photons per joule (``lambda/(h c)`` has units photons J^-1).

    Raises:
        InvalidInstrumentParameterError: ``grid`` or ``band_set`` of the wrong type.
        GridMismatchError, BandCoverageError: as for :func:`band_radiance`.

    Thread safety: pure.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007).
    """
    checked_grid, checked_bands = _check_setup(grid, band_set)
    per_joule = np.asarray(checked_grid.wavelength_nm, dtype=np.float64) * (_NM_TO_M / _HC_J_M)
    weights: FloatArray = np.asarray(checked_bands.weights, dtype=np.float64) * per_joule
    return weights


def band_responsivity_electrons(band_set: BandSet, params: DetectorParameters) -> FloatArray:
    """Per-band responsivity: electrons per unit band-mean photon radiance.

    Equation::

        K_b = t * QE * tau * A * Omega * W_eff_b

    in electrons per (photons s^-1 m^-2 sr^-1 nm^-1), with ``t`` the integration time (s),
    ``QE`` the quantum efficiency (electrons per photon), ``tau`` the
    optics transmission, ``A`` entrance-pupil area (m^2), ``Omega`` pixel solid angle (sr),
    ``W_eff_b = coverage * equivalent width`` the band's integral of its peak-normalised
    response (nm). The mean electrons of a pixel are ``K_b`` times the band-mean photon
    radiance (:func:`band_photon_radiance`).

    Returns:
        Shape ``(n_bands,)``, float64.

    Raises:
        InvalidInstrumentParameterError: ``band_set`` or ``params`` of the wrong type.

    Validity: as :func:`signal_electrons` (flat QE and transmission across each band).

    Thread safety: pure.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007);
    J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 3.
    """
    require_instance("band_set", band_set, BandSet, "see band_set_from_spec")
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    scale = (
        params.etendue_time_m2_sr_s
        * params.quantum_efficiency
        * params.optics_transmission
        * _band_integral_nm(band_set)
    )
    result: FloatArray = np.asarray(scale, dtype=np.float64)
    return result


def _integrate_block(
    block: FloatArray, weights_t: FloatArray, pattern_t: NDArray[np.float32]
) -> FloatArray:
    """``block @ weights_t`` (``weights_t`` is ``(n, n_bands)``) with the core's NaN rule: a
    band is NaN where an input with positive weight is NaN (``pattern_t`` is the float32
    indicator of positive weights, also ``(n, n_bands)``). ``block`` is float64, no infinity."""
    leading = block.shape[:-1]
    flat = block.reshape(-1, block.shape[-1])
    missing = np.isnan(flat)
    # Overflow is detected from the result below. Whether the BLAS behind ``@`` also raises a
    # floating-point warning differs by library (OpenBLAS on Linux does, Accelerate on macOS
    # does not), so the warning is silenced here and the same error is raised everywhere.
    with np.errstate(over="ignore", invalid="ignore"):
        if missing.any():
            hit = (missing.astype(np.float32) @ pattern_t) > 0
            result = np.where(missing, 0.0, flat) @ weights_t
            result[hit] = np.nan
        else:
            result = flat @ weights_t
    if np.isinf(result).any():
        raise InvalidSignalError(
            "the photon radiance overflows float64; check the radiance units (W m^-2 sr^-1 nm^-1)"
        )
    out: FloatArray = result.reshape((*leading, weights_t.shape[1]))
    return out


def _photon_mean_blocks(
    array: NDArray[Any], weights: FloatArray, max_chunk_bytes: int
) -> FloatArray:
    work = array[np.newaxis] if array.ndim == 1 else array
    weights_t = np.ascontiguousarray(weights.T)
    pattern_t = (weights_t > 0).astype(np.float32)
    result = np.empty((*work.shape[:-1], weights.shape[0]), dtype=np.float64)
    for rows in _blocks(work, max_chunk_bytes):
        result[rows] = _integrate_block(_real_block(work[rows]), weights_t, pattern_t)
    return result[0] if array.ndim == 1 else result


def band_photon_radiance(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    *,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> FloatArray:
    """Photon-weighted band integration: band-mean photon radiance of a radiance cube.

    Equation::

        P_b = sum_i q[b, i] * L_i * lambda_i / (h c)     [photons s^-1 m^-2 sr^-1 nm^-1]

    one dot product with :func:`photon_band_weights` (``lambda/(h c)`` folded in once). NaN
    where an input with positive weight is NaN (the core's rule), so a missing wavelength
    marks only the bands that depend on it.

    Args:
        radiance_w_m2_sr_nm: ``L``, W m^-2 sr^-1 nm^-1, ``(..., n)``, non-negative; NaN marks
            missing values.
        grid, band_set, max_chunk_bytes, max_output_bytes: as for :func:`band_radiance`.

    Returns:
        Shape ``(..., n_bands)``, float64, photons s^-1 m^-2 sr^-1 nm^-1.

    Raises:
        As :func:`band_radiance`; infinite or negative radiance is ``InvalidSignalError``;
        ``InstrumentOutputTooLargeError`` above ``max_output_bytes`` (8 bytes per output
        element).

    Thread safety: pure.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007).
    """
    array = _check_inputs(radiance_w_m2_sr_nm, grid, band_set, max_chunk_bytes)
    _check_band_output("the band photon radiance", array, band_set.n_bands, 8, max_output_bytes)
    weights = photon_band_weights(grid, band_set)
    return _photon_mean_blocks(array, weights, max_chunk_bytes)


def band_radiance(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    *,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> BandRadiance:
    """Response-weighted mean and band-integrated radiance of a radiance cube.

    Equations, with ``R(λ)`` the band's response normalised to a peak of 1::

        L_mean = ∫ R L dλ / ∫ R dλ                  [W m^-2 sr^-1 nm^-1]
        L_int  = ∫ R L dλ = L_mean * W_eff          [W m^-2 sr^-1]
        W_eff  = ∫ R dλ over the grid's span = coverage * equivalent width   [nm]

    ``L_mean`` is :meth:`~orss.core.BandSet.apply` (the core's nodal or projected quadrature,
    weights non-negative and summing to 1, NaN where an input with positive weight is NaN).

    Args:
        radiance_w_m2_sr_nm: at-aperture spectral radiance, W m^-2 sr^-1 nm^-1, shape
            ``(..., n)``; typically ``(rows, columns, n)``. Any real dtype, non-negative.
        grid: the wavelength grid of the last axis; must equal ``band_set.grid``.
        band_set: the sensor's bands compiled on ``grid``.
        max_chunk_bytes: block size bound, see the module docstring.
        max_output_bytes: refuse an output above this many bytes (two float64 arrays, 16 bytes
            per output element), before allocating anything; default 8 GiB.

    Returns:
        :class:`BandRadiance`, arrays of shape ``(..., n_bands)``, float64.

    Raises:
        GridMismatchError: ``band_set`` was compiled on another grid.
        BandCoverageError: a band has coverage below 0.999 (cut by the grid edge).
        InstrumentShapeError: the last axis is not ``grid.size``, or an axis is empty.
        InvalidInstrumentParameterError: ``grid``, ``band_set`` or ``max_chunk_bytes`` of the
            wrong type or value.
        InvalidSignalError: not a real array (strings, complex, masked, ragged), or infinite or
            negative values.
        InstrumentOutputTooLargeError: the output would exceed ``max_output_bytes``.

    Validity: bands resolved by the grid (guaranteed by the BandSet), radiance smooth enough
    that the grid resolves it (the quadrature is exact for L·R linear between grid points).

    Thread safety: pure.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007);
    ``docs/science/physics/spectral.md`` section 5.
    """
    array = _check_inputs(radiance_w_m2_sr_nm, grid, band_set, max_chunk_bytes)
    _check_band_output("the band radiance", array, band_set.n_bands, 16, max_output_bytes)
    work = array[np.newaxis] if array.ndim == 1 else array
    mean = np.empty((*work.shape[:-1], band_set.n_bands), dtype=np.float64)
    for rows in _blocks(work, max_chunk_bytes):
        mean[rows] = band_set.apply(_real_block(work[rows]))
    if array.ndim == 1:
        mean = mean[0]
    return BandRadiance(
        mean_radiance_w_m2_sr_nm=mean,
        integrated_radiance_w_m2_sr=mean * _band_integral_nm(band_set),
    )


def signal_electrons(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    params: DetectorParameters,
    *,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> FloatArray:
    """Mean signal electrons per pixel and band from at-aperture radiance (no noise).

    Equation (derivation and assumptions in ``docs/science/physics/instrument.md``)::

        N_e = t * QE * tau * A * Omega * ∫ R(λ) L(λ) λ / (h c) dλ

    with ``t`` the integration time (s), ``QE`` the quantum efficiency (electrons per
    photon), ``tau`` the optics transmission, ``A`` the entrance-pupil area (m^2), ``Omega``
    the pixel solid angle (sr), ``L`` the spectral radiance (W m^-2 sr^-1 nm^-1), ``λ`` in
    metres, ``h c`` in J m, and ``dλ`` in nm. ``R`` is the band response **normalised to a
    peak of 1** (dimensionless): the quantum efficiency ``QE`` is then the band's peak value
    and ``∫ R dλ`` is the equivalent width in nm. ``R`` normalised to unit area would absorb a
    factor ``W_eff`` into ``R``'s units and the equation would give the wrong number.
    Implemented as the product of two public pieces::

        N_e = K_b * P_b
        K_b = t QE tau A Omega W_eff_b          band_responsivity_electrons
        P_b = sum_i q_i L_i lambda_i / (h c)    band_photon_radiance

    with ``q_i`` the core's band weights (non-negative, summing to 1) and ``W_eff = coverage *
    equivalent width`` in nm.

    Args:
        radiance_w_m2_sr_nm: at-aperture spectral radiance, W m^-2 sr^-1 nm^-1, ``(..., n)``,
            non-negative. NaN marks missing values and propagates to the bands that depend on
            them.
        grid: wavelength grid of the last axis; must equal ``band_set.grid``.
        band_set: bands compiled on ``grid`` (the core's resolution guard has already run).
        params: detector and optics values, see :class:`DetectorParameters`.
        max_chunk_bytes: block size bound, see the module docstring.
        max_output_bytes: refuse an output above this many bytes (the band photon radiance and
            the electrons, 16 bytes per output element), before allocating anything; default
            8 GiB.

    Returns:
        Electrons per pixel per exposure, float64, shape ``(..., n_bands)``. Not clipped at
        the full well: saturation is a detector effect applied in :mod:`orss.instrument.noise`.

    Raises:
        As :func:`band_radiance` (including ``InstrumentOutputTooLargeError``), and
        ``InvalidInstrumentParameterError`` for ``params`` of the wrong type.

    Validity: on-axis; small-angle field of view; no cos^4 fall-off, vignetting or stray light;
    radiance uniform over the pixel's field of view; QE and transmission flat across each band;
    no spectral dependence of the detector beyond ``R``; no polarisation sensitivity.

    Thread safety: pure.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007);
    J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 3.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    array = _check_inputs(radiance_w_m2_sr_nm, grid, band_set, max_chunk_bytes)
    _check_band_output("the signal electrons", array, band_set.n_bands, 16, max_output_bytes)
    photon_mean = band_photon_radiance(
        array, grid, band_set, max_chunk_bytes=max_chunk_bytes, max_output_bytes=max_output_bytes
    )
    result: FloatArray = photon_mean * band_responsivity_electrons(band_set, params)
    return result
