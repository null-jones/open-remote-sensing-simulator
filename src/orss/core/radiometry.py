"""Radiometric helpers: Planck's law and energy-to-photon conversion.

Physical constants are CODATA values from :mod:`scipy.constants` (exact in the 2019 SI for
``h``, ``c`` and ``k``); nothing is typed in by hand. Wavelengths are in nm at the
interface and converted to metres inside each function.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import constants

from orss.core._arrays import FloatArray, as_float_array, positive_finite

__all__ = [
    "photon_radiance_to_radiance",
    "planck_spectral_radiance",
    "radiance_to_photon_radiance",
]

_M_PER_NM = 1e-9  # definition of the nanometre
_PLANCK_H = constants.h  # J s
_SPEED_OF_LIGHT = constants.c  # m s^-1
_BOLTZMANN_K = constants.k  # J K^-1
# Beyond this exponent expm1 would overflow float64; switch to the log form.
_MAX_DIRECT_EXPONENT = 700.0


def planck_spectral_radiance(wavelength_nm: ArrayLike, temperature_k: ArrayLike) -> FloatArray:
    """Blackbody spectral radiance per nanometre (Planck's law).

    Equation, with ``λ`` in metres::

        B(λ, T) = 2 h c^2 / λ^5 / (exp(h c / (λ k T)) - 1)      [W m^-2 sr^-1 m^-1]

    returned per nm, i.e. multiplied by 1e-9 m/nm. Evaluated with ``expm1`` (accurate in
    the Rayleigh-Jeans limit) and in log form where the exponent exceeds 700 (Wien limit)
    or where ``λ^5`` leaves the float64 range, so it raises no floating-point warnings for
    any positive finite input. The result underflows to 0 deep in the Wien tail and
    overflows to ``inf`` only where B itself exceeds 1.8e308 (e.g. T > 1e290 K).

    Args:
        wavelength_nm: wavelength, nm, finite, > 0.
        temperature_k: temperature, K, finite, > 0. Broadcasts against ``wavelength_nm``
            (e.g. temperatures of shape ``(k, 1)`` and wavelengths ``(n,)`` give ``(k, n)``).

    Returns:
        Spectral radiance, W m^-2 sr^-1 nm^-1, float64, broadcast shape.

    Raises:
        InvalidPhysicalInputError: non-finite or non-positive wavelength or temperature.

    Validity: thermal equilibrium emitter; any wavelength and temperature (the 400-2500 nm
    optical range and 200-6000 K are the cases ORSS uses).

    Reference: M. Planck (1901), Ann. Phys. 309, 553; constants: CODATA 2018 (Tiesinga et
    al., Rev. Mod. Phys. 93, 025010, 2021).
    """
    lam_m = positive_finite(wavelength_nm, "wavelength_nm") * _M_PER_NM
    temp_k = positive_finite(temperature_k, "temperature_k")
    lam_m, temp_k = np.broadcast_arrays(lam_m, temp_k)
    two_hc2 = 2.0 * _PLANCK_H * _SPEED_OF_LIGHT**2
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        # x = h c / (λ k T), formed in log space so that it cannot overflow for extreme input.
        log_x = np.log(_PLANCK_H * _SPEED_OF_LIGHT / _BOLTZMANN_K) - np.log(lam_m) - np.log(temp_k)
        x = np.exp(log_x)
        direct = two_hc2 / lam_m**5 / np.expm1(np.minimum(x, _MAX_DIRECT_EXPONENT))
        # Log form for the extremes: log(e^x - 1) is x in the Wien limit (x > 700, error
        # < e^-700) and log x when x underflows to 0 (Rayleigh-Jeans limit).
        log_expm1 = np.where(
            x > _MAX_DIRECT_EXPONENT, x, np.where(x > 0.0, np.log(np.expm1(x)), log_x)
        )
        log_form = np.exp(np.log(two_hc2) - 5.0 * np.log(lam_m) - log_expm1)
    use_direct = (x <= _MAX_DIRECT_EXPONENT) & (x > 0.0) & np.isfinite(direct)
    per_m: FloatArray = np.where(use_direct, direct, log_form)
    return np.asarray(per_m * _M_PER_NM, dtype=np.float64)


def radiance_to_photon_radiance(radiance: ArrayLike, wavelength_nm: ArrayLike) -> FloatArray:
    """Energy spectral radiance to photon spectral radiance.

    Equation: one photon carries ``E = h c / λ``, so::

        L_photon = L_energy * λ / (h c)       (λ in metres)

    The same factor converts spectral irradiance (W m^-2 nm^-1) to photon irradiance
    (photons s^-1 m^-2 nm^-1).

    Args:
        radiance: W m^-2 sr^-1 nm^-1, any shape broadcasting against ``wavelength_nm``
            (``(..., n)`` with ``(n,)``). NaN propagates.
        wavelength_nm: nm, finite, > 0.

    Returns:
        Photon radiance, photons s^-1 m^-2 sr^-1 nm^-1.

    Raises:
        InvalidPhysicalInputError: non-finite or non-positive wavelength.

    Reference: Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007), ch. 2.
    """
    lam_m = positive_finite(wavelength_nm, "wavelength_nm") * _M_PER_NM
    values = as_float_array(radiance, name="radiance")
    return np.asarray(values * lam_m / (_PLANCK_H * _SPEED_OF_LIGHT), dtype=np.float64)


def photon_radiance_to_radiance(photon_radiance: ArrayLike, wavelength_nm: ArrayLike) -> FloatArray:
    """Photon spectral radiance to energy spectral radiance: ``L = L_photon h c / λ``.

    Inverse of :func:`radiance_to_photon_radiance`.

    Args:
        photon_radiance: photons s^-1 m^-2 sr^-1 nm^-1, broadcasting against
            ``wavelength_nm``. NaN propagates.
        wavelength_nm: nm, finite, > 0.

    Returns:
        Radiance, W m^-2 sr^-1 nm^-1.

    Raises:
        InvalidPhysicalInputError: non-finite or non-positive wavelength.
    """
    lam_m = positive_finite(wavelength_nm, "wavelength_nm") * _M_PER_NM
    values = as_float_array(photon_radiance, name="photon_radiance")
    return np.asarray(values * (_PLANCK_H * _SPEED_OF_LIGHT) / lam_m, dtype=np.float64)
