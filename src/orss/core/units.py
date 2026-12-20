"""Spectral-axis conversions at the boundary: micrometres and wavenumbers to nanometres.

Inside ORSS every wavelength is in nm. Data arriving in µm or cm^-1 is converted once, on
the way in, with these functions. Two different things change under a change of spectral
variable, and they are kept apart:

* **Coordinates** (the wavelength axis itself): :func:`um_to_nm`,
  :func:`wavenumber_cm1_to_nm` and their inverses. A wavenumber axis that increases maps to
  a wavelength axis that *decreases*, so its order must be reversed.
* **Values**. A *point-sampled* quantity (reflectance, transmittance, emissivity, a
  relative response) is a number at a wavelength and is unchanged. A *spectral density*
  (radiance or irradiance per unit spectral variable) must be multiplied by the Jacobian
  ``|dnu/dλ|`` so that ``∫ X_nu dnu = ∫ X_λ dλ`` over the same interval:
  :func:`density_per_um_to_per_nm`, :func:`density_per_cm1_to_per_nm`.

:func:`spectrum_from_um` and :func:`spectrum_from_wavenumber_cm1` do both steps and pick
the value rule from the spectrum's :class:`~orss.core.Quantity`. These functions change
only the spectral denominator: converting W cm^-2 to W m^-2 is the caller's job.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from orss.core._arrays import FloatArray, as_float_array, positive_finite, spectral_values
from orss.core.grid import SpectralGrid
from orss.core.spectrum import Quantity, Spectrum, as_quantity
from orss.errors import InvalidGridError

__all__ = [
    "density_per_cm1_to_per_nm",
    "density_per_um_to_per_nm",
    "nm_to_um",
    "nm_to_wavenumber_cm1",
    "spectrum_from_um",
    "spectrum_from_wavenumber_cm1",
    "um_to_nm",
    "wavenumber_cm1_to_nm",
]

_NM_PER_UM = 1e3  # definition
_NM_PER_CM = 1e7  # definition: λ[nm] = 1e7 / nu[cm^-1]


def um_to_nm(wavelength_um: ArrayLike) -> FloatArray:
    """Wavelength in micrometres to nanometres: ``λ_nm = 1000 λ_µm``.

    Raises:
        InvalidPhysicalInputError: non-finite or non-positive input.
    """
    return positive_finite(wavelength_um, "wavelength_um") * _NM_PER_UM


def nm_to_um(wavelength_nm: ArrayLike) -> FloatArray:
    """Wavelength in nanometres to micrometres: ``λ_µm = λ_nm / 1000``.

    Raises:
        InvalidPhysicalInputError: non-finite or non-positive input.
    """
    return positive_finite(wavelength_nm, "wavelength_nm") / _NM_PER_UM


def wavenumber_cm1_to_nm(wavenumber_cm1: ArrayLike) -> FloatArray:
    """Wavenumber in cm^-1 to vacuum wavelength in nm: ``λ_nm = 1e7 / nu_cm^-1``.

    Element-wise; the order is *not* changed, so increasing wavenumbers give decreasing
    wavelengths.

    Raises:
        InvalidPhysicalInputError: non-finite or non-positive input.
    """
    return _NM_PER_CM / positive_finite(wavenumber_cm1, "wavenumber_cm1")


def nm_to_wavenumber_cm1(wavelength_nm: ArrayLike) -> FloatArray:
    """Vacuum wavelength in nm to wavenumber in cm^-1: ``nu_cm^-1 = 1e7 / λ_nm``.

    Raises:
        InvalidPhysicalInputError: non-finite or non-positive input.
    """
    return _NM_PER_CM / positive_finite(wavelength_nm, "wavelength_nm")


def density_per_um_to_per_nm(values_per_um: ArrayLike) -> FloatArray:
    """A spectral density per µm to per nm: ``X_nm = X_µm / 1000``.

    Example: 1 W m^-2 sr^-1 µm^-1 = 0.001 W m^-2 sr^-1 nm^-1. Do not apply this to
    point-sampled quantities such as reflectance.

    Args:
        values_per_um: any shape; NaN propagates.

    Returns:
        Values per nm, same shape.
    """
    return as_float_array(values_per_um, name="values_per_um") / _NM_PER_UM


def density_per_cm1_to_per_nm(values_per_cm1: ArrayLike, wavenumber_cm1: ArrayLike) -> FloatArray:
    """A spectral density per cm^-1 to per nm, at the same spectral points.

    Equation, with ``nu = 1e7 / λ`` (nu in cm^-1, λ in nm)::

        X_λ = X_nu |dnu/dλ| = X_nu * 1e7 / λ^2 = X_nu * nu^2 / 1e7     [per nm]

    so that ``∫ X_nu dnu = ∫ X_λ dλ`` over corresponding intervals. Element-wise: the order is
    not changed (see :func:`spectrum_from_wavenumber_cm1` to also reorder).

    Args:
        values_per_cm1: spectral density per cm^-1, shape broadcasting against
            ``wavenumber_cm1``; NaN propagates.
        wavenumber_cm1: the wavenumber of each value, cm^-1, finite, > 0.

    Returns:
        Spectral density per nm.

    Raises:
        InvalidPhysicalInputError: non-finite or non-positive wavenumber.

    Reference: Bohren & Clothiaux, *Fundamentals of Atmospheric Radiation* (2006), sec. 1.3.
    """
    nu = positive_finite(wavenumber_cm1, "wavenumber_cm1")
    values = as_float_array(values_per_cm1, name="values_per_cm1")
    return np.asarray(values * (nu * nu / _NM_PER_CM), dtype=np.float64)


def spectrum_from_um(
    wavelength_um: ArrayLike, values: ArrayLike, quantity: Quantity | str
) -> Spectrum:
    """Build a :class:`Spectrum` from data on a micrometre axis.

    Wavelengths are multiplied by 1000. Values are divided by 1000 if ``quantity`` is a
    spectral density (radiance, irradiance; given per µm), else used unchanged.

    Args:
        wavelength_um: strictly increasing wavelengths, µm.
        values: shape ``(..., n)``; densities per µm.
        quantity: what the values are.

    Raises:
        InvalidPhysicalInputError, InvalidGridError, SpectrumShapeError, InvalidSpectrumError.
    """
    q = as_quantity(quantity)
    grid = SpectralGrid(um_to_nm(wavelength_um))
    data = spectral_values(values, grid.size, name="values")
    if q.is_spectral_density:
        data = density_per_um_to_per_nm(data)
    return Spectrum(grid, data, q)


def spectrum_from_wavenumber_cm1(
    wavenumber_cm1: ArrayLike, values: ArrayLike, quantity: Quantity | str
) -> Spectrum:
    """Build a :class:`Spectrum` from data on a wavenumber axis.

    Wavenumbers become wavelengths ``λ = 1e7 / nu`` nm. If they were increasing, the axis and
    the values' last axis are reversed so that wavelength increases. Values of a spectral
    density (radiance, irradiance; given per cm^-1) are multiplied by ``nu^2 / 1e7``
    (:func:`density_per_cm1_to_per_nm`); point-sampled values are used unchanged.

    Args:
        wavenumber_cm1: strictly monotonic wavenumbers, cm^-1, finite, > 0.
        values: shape ``(..., n)``, aligned with ``wavenumber_cm1``.
        quantity: what the values are.

    Raises:
        InvalidPhysicalInputError, InvalidGridError (not strictly monotonic),
        SpectrumShapeError, InvalidSpectrumError.
    """
    q = as_quantity(quantity)
    nu = positive_finite(wavenumber_cm1, "wavenumber_cm1")
    wavelength_nm = _NM_PER_CM / nu
    if wavelength_nm.ndim != 1 or wavelength_nm.size < 2:
        raise InvalidGridError(
            f"wavenumber_cm1 must be 1-D with at least 2 values, got shape {wavelength_nm.shape}"
        )
    data = spectral_values(values, wavelength_nm.size, name="values")
    if q.is_spectral_density:
        data = density_per_cm1_to_per_nm(data, nu)
    if wavelength_nm[0] > wavelength_nm[-1]:
        wavelength_nm = wavelength_nm[::-1]
        data = data[..., ::-1]
    return Spectrum(SpectralGrid(wavelength_nm), data, q)
