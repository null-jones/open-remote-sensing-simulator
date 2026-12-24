"""Aerosol optical depth measured at several wavelengths, as a sun photometer reports it.

Between the measured wavelengths ``ln tau`` is linear in ``ln lambda``: an Angstrom law from
each measurement to the next, which gives every measurement back exactly. Outside the measured
range the law continues from the nearest end with one exponent, the least-squares slope of
``ln tau`` against ``ln lambda`` over all the measurements. The exponent of the last pair alone
is not used there: between two close wavelengths a small error of one optical depth moves it a
great deal, and the extrapolation reaches far (from 1020 nm to 2200 nm, say).

This is a choice of ORSS, not a measurement: past the last wavelength the optical depth is not
known, and a coarse aerosol (dust, sea salt) can fall less steeply there than the fit says.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["angstrom_fit", "measured_optical_depth", "spectral_value"]

FloatArray = NDArray[np.float64]


def _logs(measured: Sequence[tuple[float, float]]) -> tuple[FloatArray, FloatArray]:
    values = np.array(measured, dtype=np.float64)
    return np.log(values[:, 0]), np.log(values[:, 1])


def angstrom_fit(measured: Sequence[tuple[float, float]]) -> float:
    """The Angstrom exponent ``alpha`` of the least-squares line ``ln tau = c - alpha ln lambda``
    through ``measured``, at least two ``(wavelength_nm, optical_depth)`` pairs with distinct
    wavelengths and positive depths. Dimensionless.

    Reference: Angstrom (1929), Geogr. Ann. 11, 156 (the law; not read).
    """
    x, y = _logs(measured)
    centred = x - x.mean()
    return float(-(centred @ (y - y.mean())) / (centred @ centred))


def measured_optical_depth(
    wavelength_nm: ArrayLike, measured: Sequence[tuple[float, float]]
) -> FloatArray:
    """Aerosol optical depth at ``wavelength_nm`` (nm, > 0) from measurements.

    Equations: for ``l_i <= lambda <= l_(i+1)``,
    ``ln tau = ln tau_i + (ln tau_(i+1) - ln tau_i) ln(lambda / l_i) / ln(l_(i+1) / l_i)``;
    below ``l_1`` and above ``l_n``, ``tau = tau_end (lambda / l_end)^-alpha`` with ``alpha``
    of :func:`angstrom_fit`. Dimensionless.

    Args:
        wavelength_nm: wavelengths, nm.
        measured: at least two ``(wavelength_nm, optical_depth)`` pairs, wavelengths strictly
            increasing, depths positive.
    """
    x, y = _logs(measured)
    target = np.log(np.asarray(wavelength_nm, dtype=np.float64))
    alpha = angstrom_fit(measured)
    inside = np.interp(target, x, y)
    below = y[0] - alpha * (target - x[0])
    above = y[-1] - alpha * (target - x[-1])
    result: FloatArray = np.exp(
        np.where(target < x[0], below, np.where(target > x[-1], above, inside))
    )
    return result


def spectral_value(wavelength_nm: ArrayLike, points: Sequence[tuple[float, float]]) -> FloatArray:
    """A property given at several wavelengths (single-scattering albedo, asymmetry
    parameter), at ``wavelength_nm`` (nm): linear in wavelength between the points, and the
    value of the nearest one outside them. ``points`` are ``(wavelength_nm, value)`` with
    wavelengths strictly increasing. The units are those of the values (both are
    dimensionless).
    """
    values = np.array(points, dtype=np.float64)
    result: FloatArray = np.interp(
        np.asarray(wavelength_nm, dtype=np.float64), values[:, 0], values[:, 1]
    )
    return result
