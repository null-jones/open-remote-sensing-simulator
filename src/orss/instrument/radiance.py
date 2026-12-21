"""Band radiance and the radiometric equation (radiance to signal electrons).

Both functions take an at-aperture spectral radiance array of shape ``(..., n)`` on a
:class:`~orss.core.SpectralGrid` and a :class:`~orss.core.BandSet` compiled on that grid.
The band set's constructor already refused grids that do not resolve the bands, so the
core's guard cannot be bypassed here: there is no code path that integrates a band on a grid
that failed it.

**Memory.** The cube is processed in blocks of whole leading-axis slices (rows). A block holds
at most ``max_chunk_bytes`` of float64 radiance (default 32 MiB, but never less than one row),
and the functions allocate, besides the output, at most about three such blocks (the float64
copy, the photon radiance, and the core's own working copy), so peak extra memory is
``~3 * max(max_chunk_bytes, one row)`` plus the output, whatever the cube's size.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.core import BandSet, SpectralGrid, radiance_to_photon_radiance
from orss.errors import (
    BandCoverageError,
    GridMismatchError,
    InstrumentShapeError,
    InvalidInstrumentParameterError,
)
from orss.instrument.params import DetectorParameters

__all__ = ["BandRadiance", "band_radiance", "signal_electrons"]

FloatArray = NDArray[np.float64]

DEFAULT_MAX_CHUNK_BYTES = 32 * 2**20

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


def _check_inputs(
    cube: ArrayLike, grid: SpectralGrid, band_set: BandSet, max_chunk_bytes: int
) -> NDArray[Any]:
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
    array: NDArray[Any] = np.asanyarray(cube)
    if array.ndim < 1 or array.shape[-1] != grid.size:
        raise InstrumentShapeError(
            f"radiance must have shape (..., {grid.size}) to match the grid; got {array.shape}"
        )
    if isinstance(max_chunk_bytes, bool) or not isinstance(max_chunk_bytes, int):
        raise InvalidInstrumentParameterError(
            f"max_chunk_bytes must be an integer number of bytes, got {max_chunk_bytes!r}"
        )
    if max_chunk_bytes < 1:
        raise InvalidInstrumentParameterError(
            f"max_chunk_bytes must be at least 1, got {max_chunk_bytes!r}"
        )
    return array


def _blocks(array: NDArray[Any], max_chunk_bytes: int) -> Iterator[slice]:
    """Row slices (axis 0) of at most ``max_chunk_bytes`` float64 each, at least one row."""
    per_row = math.prod(array.shape[1:]) * 8
    step = max(1, max_chunk_bytes // per_row)
    for start in range(0, array.shape[0], step):
        yield slice(start, min(start + step, array.shape[0]))


def _photon_mean(
    array: NDArray[Any], grid: SpectralGrid, band_set: BandSet, max_chunk_bytes: int
) -> FloatArray:
    """Per band, the weighted mean of photon radiance, chunked, photons s^-1 m^-2 sr^-1 nm^-1."""
    work = array[np.newaxis] if array.ndim == 1 else array
    photon_mean = np.empty((*work.shape[:-1], band_set.n_bands), dtype=np.float64)
    for rows in _blocks(work, max_chunk_bytes):
        block = np.asarray(work[rows], dtype=np.float64)
        photon = radiance_to_photon_radiance(radiance=block, wavelength_nm=grid.wavelength_nm)
        photon_mean[rows] = band_set.apply(photon)
    return photon_mean[0] if array.ndim == 1 else photon_mean


def _band_integral_nm(band_set: BandSet) -> FloatArray:
    """``∫ R dλ`` over the part of each band on the grid, nm: ``coverage * equivalent width``
    with ``R`` peak-normalised."""
    result: FloatArray = np.asarray(band_set.coverage * band_set.equivalent_width_nm)
    return result


def band_radiance(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    *,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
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
            ``(..., n)``; typically ``(rows, columns, n)``. Any real dtype.
        grid: the wavelength grid of the last axis; must equal ``band_set.grid``.
        band_set: the sensor's bands compiled on ``grid``.
        max_chunk_bytes: block size bound, see the module docstring.

    Returns:
        :class:`BandRadiance`, arrays of shape ``(..., n_bands)``, float64.

    Raises:
        GridMismatchError: ``band_set`` was compiled on another grid.
        BandCoverageError: a band has coverage below 0.999 (cut by the grid edge).
        InstrumentShapeError: the last axis is not ``grid.size``.
        InvalidInstrumentParameterError: invalid ``max_chunk_bytes``.
        InvalidSpectrumError: infinite values (from the core).

    Validity: bands resolved by the grid (guaranteed by the BandSet), radiance smooth enough
    that the grid resolves it (the quadrature is exact for L·R linear between grid points).

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007);
    ``docs/physics/spectral.md`` section 5.
    """
    array = _check_inputs(radiance_w_m2_sr_nm, grid, band_set, max_chunk_bytes)
    work = array[np.newaxis] if array.ndim == 1 else array
    mean = np.empty((*work.shape[:-1], band_set.n_bands), dtype=np.float64)
    for rows in _blocks(work, max_chunk_bytes):
        mean[rows] = band_set.apply(np.asarray(work[rows], dtype=np.float64))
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
) -> FloatArray:
    """Mean signal electrons per pixel and band from at-aperture radiance (no noise).

    Equation (derivation and assumptions in ``docs/physics/instrument.md``)::

        N_e = t * QE * tau * A * Omega * ∫ R(λ) L(λ) λ / (h c) dλ

    with ``t`` the integration time (s), ``QE`` the quantum efficiency (electrons per
    photon), ``tau`` the optics transmission, ``A`` the entrance-pupil area (m^2), ``Omega``
    the pixel solid angle (sr), ``L`` the spectral radiance (W m^-2 sr^-1 nm^-1), ``λ`` in
    metres, ``h c`` in J m, and ``dλ`` in nm. ``R`` is the band response **normalised to a
    peak of 1** (dimensionless): the quantum efficiency ``QE`` is then the band's peak value
    and ``∫ R dλ`` is the equivalent width in nm. ``R`` normalised to unit area would absorb a
    factor ``W_eff`` into ``R``'s units and the equation would give the wrong number.
    Implemented as::

        N_e = t QE tau A Omega * W_eff * Σ_i q_i L_i λ_i / (h c)

    with ``q_i`` the core's band weights (non-negative, summing to 1), ``W_eff = coverage *
    equivalent width`` in nm, and the photon conversion from
    :func:`~orss.core.radiance_to_photon_radiance`.

    Args:
        radiance_w_m2_sr_nm: at-aperture spectral radiance, W m^-2 sr^-1 nm^-1, ``(..., n)``.
            NaN marks missing values and propagates to the bands that depend on them.
        grid: wavelength grid of the last axis; must equal ``band_set.grid``.
        band_set: bands compiled on ``grid`` (the core's resolution guard has already run).
        params: detector and optics values, see :class:`DetectorParameters`.
        max_chunk_bytes: block size bound, see the module docstring.

    Returns:
        Electrons per pixel per exposure, float64, shape ``(..., n_bands)``. Not clipped at
        the full well: saturation is a detector effect applied in :mod:`orss.instrument.noise`.

    Raises:
        GridMismatchError, BandCoverageError, InstrumentShapeError,
        InvalidInstrumentParameterError: as for :func:`band_radiance`.

    Validity: on-axis; small-angle field of view; no cos^4 fall-off, vignetting or stray light;
    radiance uniform over the pixel's field of view; QE and transmission flat across each band;
    no spectral dependence of the detector beyond ``R``; no polarisation sensitivity.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007);
    J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 3.
    """
    array = _check_inputs(radiance_w_m2_sr_nm, grid, band_set, max_chunk_bytes)
    photon_mean = _photon_mean(array, grid, band_set, max_chunk_bytes)
    scale = (
        params.etendue_time_m2_sr_s
        * params.quantum_efficiency
        * params.optics_transmission
        * _band_integral_nm(band_set)
    )
    result: FloatArray = photon_mean * scale
    return result
