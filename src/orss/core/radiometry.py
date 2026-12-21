"""Radiometric helpers: Planck's law and energy-to-photon conversion.

Physical constants come from :mod:`scipy.constants` (CODATA 2022 in the installed SciPy;
``h``, ``c`` and ``k`` are exact in the 2019 SI, so every CODATA edition since 2018 gives the
same values); nothing is typed in by hand. These helpers take plain arrays, not
:class:`~orss.core.Spectrum` objects (there is no photon-radiance quantity). Wavelengths
are in nm at the interface and converted to metres inside each function.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import ArrayLike
from scipy import constants

from orss.core._arrays import FloatArray, as_float_array, finite_result, positive_finite
from orss.core.spectrum import Spectrum
from orss.errors import InvalidPhysicalInputError, InvalidSpectrumError, SpectrumShapeError

__all__ = [
    "photon_radiance_to_radiance",
    "planck_spectral_radiance",
    "radiance_to_photon_radiance",
]

_M_PER_NM = 1e-9  # definition of the nanometre
# Accepted wavelength range, nm: from 1e-6 nm (1 fm, far into gamma rays) to 1e12 nm (1 km,
# long radio waves). Far wider than any use here (200 nm to 100 um), yet narrow enough that
# lambda^5, h c / lambda and the unit conversions stay normal float64 numbers, so no path
# overflows, underflows to 0 or divides by zero.
MIN_WAVELENGTH_NM = 1e-6
MAX_WAVELENGTH_NM = 1e12
_PLANCK_H = constants.h  # J s
_SPEED_OF_LIGHT = constants.c  # m s^-1
_BOLTZMANN_K = constants.k  # J K^-1
# Beyond this exponent expm1 would overflow float64; switch to the log form.
_MAX_DIRECT_EXPONENT = 700.0
# Below this exponent x is not a normal float64 (it would carry few significant bits).
_MIN_DIRECT_EXPONENT = float(np.finfo(np.float64).tiny)


def _wavelength_m(wavelength_nm: ArrayLike) -> FloatArray:
    """Wavelengths in metres, after requiring finite values within the accepted range."""
    nm = positive_finite(wavelength_nm, "wavelength_nm")
    if (nm < MIN_WAVELENGTH_NM).any() or (nm > MAX_WAVELENGTH_NM).any():
        raise InvalidPhysicalInputError(
            f"wavelength_nm must lie within {MIN_WAVELENGTH_NM:g} to {MAX_WAVELENGTH_NM:g} nm "
            "(1 fm to 1 km); check the units (the argument is in nanometres)"
        )
    return nm * _M_PER_NM


def planck_spectral_radiance(wavelength_nm: ArrayLike, temperature_k: ArrayLike) -> FloatArray:
    """Blackbody spectral radiance per nanometre (Planck's law).

    Equation, with ``λ`` in metres::

        B(λ, T) = 2 h c^2 / λ^5 / (exp(h c / (λ k T)) - 1)      [W m^-2 sr^-1 m^-1]

    returned per nm, i.e. multiplied by 1e-9 m/nm. Evaluated with ``expm1`` (accurate in
    the Rayleigh-Jeans limit) and in log form where the exponent exceeds 700 (Wien limit)
    or where ``λ^5`` leaves the float64 range, so it raises no floating-point warnings for
    any positive finite input. The result underflows to 0 deep in the Wien tail; where B
    itself would exceed 1.8e308 (e.g. T > 1e290 K) it raises instead of returning inf.

    Args:
        wavelength_nm: wavelength, nm, finite, within 1e-6 to 1e12 nm.
        temperature_k: temperature, K, finite, > 0. Broadcasts against ``wavelength_nm``
            (e.g. temperatures of shape ``(k, 1)`` and wavelengths ``(n,)`` give ``(k, n)``).

    Returns:
        Spectral radiance, W m^-2 sr^-1 nm^-1, float64, broadcast shape.

    Raises:
        InvalidPhysicalInputError: non-finite, non-positive or masked wavelength or
            temperature, a wavelength outside 1e-6 to 1e12 nm, or a result beyond the
            float64 range.
        SpectrumShapeError: shapes that do not broadcast.

    Validity: thermal equilibrium emitter; any temperature and any wavelength in the accepted
    range (the 400-2500 nm optical range and 200-6000 K are the cases ORSS uses).

    Reference: M. Planck (1901), Ann. Phys. 309, 553; constants: CODATA (Tiesinga et al.,
    Rev. Mod. Phys. 93, 025010, 2021, for the 2018 values; the 2022 adjustment leaves h, c
    and k unchanged).
    """
    lam_m = _wavelength_m(wavelength_nm)
    temp_k = positive_finite(temperature_k, "temperature_k")
    lam_m, temp_k = _broadcast(lam_m, temp_k, "wavelength_nm", "temperature_k")
    two_hc2 = 2.0 * _PLANCK_H * _SPEED_OF_LIGHT**2
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        # x = h c / (λ k T), formed in log space so that it cannot overflow for extreme input.
        log_x = np.log(_PLANCK_H * _SPEED_OF_LIGHT / _BOLTZMANN_K) - np.log(lam_m) - np.log(temp_k)
        x = np.exp(log_x)
        direct = (
            two_hc2 / lam_m**5 / np.expm1(np.clip(x, _MIN_DIRECT_EXPONENT, _MAX_DIRECT_EXPONENT))
        )
        # Log form for the extremes: log(e^x - 1) is x in the Wien limit (x > 700, error
        # < e^-700) and log x + x/2 when x is below the normal float64 range (there x itself
        # has lost precision as a subnormal, while log x is exact to rounding).
        log_expm1 = np.where(
            x > _MAX_DIRECT_EXPONENT,
            x,
            np.where(x >= _MIN_DIRECT_EXPONENT, np.log(np.expm1(x)), log_x + 0.5 * x),
        )
        log_form = np.exp(np.log(two_hc2) - 5.0 * np.log(lam_m) - log_expm1)
    use_direct = (x <= _MAX_DIRECT_EXPONENT) & (x >= _MIN_DIRECT_EXPONENT) & np.isfinite(direct)
    per_m: FloatArray = np.where(use_direct, direct, log_form)
    return finite_result(
        np.asarray(per_m * _M_PER_NM, dtype=np.float64),
        "Planck radiance at these wavelengths and temperatures",
        InvalidPhysicalInputError,
    )


def _broadcast(
    first: FloatArray, second: FloatArray, first_name: str, second_name: str
) -> tuple[FloatArray, FloatArray]:
    try:
        a, b = np.broadcast_arrays(first, second)
    except ValueError as exc:
        raise SpectrumShapeError(
            f"{first_name} with shape {first.shape} and {second_name} with shape "
            f"{second.shape} do not broadcast together"
        ) from exc
    return a, b


def _photon_inputs(values: object, wavelength_nm: object, name: str) -> tuple[FloatArray, ...]:
    for argument, label in ((values, name), (wavelength_nm, "wavelength_nm")):
        if isinstance(argument, Spectrum):
            raise InvalidSpectrumError(
                f"{label} must be an array, not a Spectrum (there is no photon quantity); pass "
                "spectrum.values and spectrum.wavelength_nm"
            )
    lam_m = _wavelength_m(cast(ArrayLike, wavelength_nm))
    data = as_float_array(cast(ArrayLike, values), name=name, masked_as_nan=True)
    if np.isinf(data).any():
        raise InvalidSpectrumError(f"{name} contains infinities; only finite values and NaN")
    data, lam_m = _broadcast(data, lam_m, name, "wavelength_nm")
    return data, lam_m


def radiance_to_photon_radiance(*, radiance: ArrayLike, wavelength_nm: ArrayLike) -> FloatArray:
    """Energy spectral radiance to photon spectral radiance (keyword arguments only).

    Equation: one photon carries ``E = h c / λ``, so::

        L_photon = L_energy * λ / (h c)       (λ in metres)

    The same factor converts spectral irradiance (W m^-2 nm^-1) to photon irradiance
    (photons s^-1 m^-2 nm^-1).

    Args:
        radiance: W m^-2 sr^-1 nm^-1, an array broadcasting against ``wavelength_nm``
            (``(..., n)`` with ``(n,)``). NaN and masked elements propagate as NaN. Not a
            Spectrum: pass ``spectrum.values``.
        wavelength_nm: nm, finite, within 1e-6 to 1e12 nm.

    Returns:
        Photon radiance, photons s^-1 m^-2 sr^-1 nm^-1.

    Raises:
        InvalidPhysicalInputError: non-finite, non-positive or out-of-range wavelength.
        InvalidSpectrumError: a Spectrum argument, infinite values, or overflow.
        SpectrumShapeError: shapes that do not broadcast.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007).
    """
    data, lam_m = _photon_inputs(radiance, wavelength_nm, "radiance")
    with np.errstate(all="ignore"):  # inputs are finite or NaN; overflow is checked below
        result = np.asarray(data * lam_m / (_PLANCK_H * _SPEED_OF_LIGHT), dtype=np.float64)
    return finite_result(result, "photon radiance", InvalidSpectrumError)


def photon_radiance_to_radiance(
    *, photon_radiance: ArrayLike, wavelength_nm: ArrayLike
) -> FloatArray:
    """Photon spectral radiance to energy spectral radiance: ``L = L_photon h c / λ``.

    Inverse of :func:`radiance_to_photon_radiance`; keyword arguments only.

    Args:
        photon_radiance: photons s^-1 m^-2 sr^-1 nm^-1, an array broadcasting against
            ``wavelength_nm``. NaN and masked elements propagate as NaN.
        wavelength_nm: nm, finite, within 1e-6 to 1e12 nm.

    Returns:
        Radiance, W m^-2 sr^-1 nm^-1.

    Raises:
        InvalidPhysicalInputError, InvalidSpectrumError, SpectrumShapeError: as for
        :func:`radiance_to_photon_radiance`.
    """
    data, lam_m = _photon_inputs(photon_radiance, wavelength_nm, "photon_radiance")
    with np.errstate(all="ignore"):  # inputs are finite or NaN; overflow is checked below
        result = np.asarray(data * (_PLANCK_H * _SPEED_OF_LIGHT) / lam_m, dtype=np.float64)
    return finite_result(result, "radiance", InvalidSpectrumError)
