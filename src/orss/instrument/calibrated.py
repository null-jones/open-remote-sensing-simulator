"""Digital numbers back to radiance: what a calibrated camera reports."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.core import BandSet, SpectralGrid
from orss.errors import InstrumentShapeError
from orss.instrument._validate import as_real_array, require_instance
from orss.instrument.params import DetectorParameters
from orss.instrument.radiance import band_responsivity_electrons, photon_band_weights

__all__ = ["Calibration", "calibration", "radiance_from_dn"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Calibration:
    """``radiance = gain * DN + offset`` per band, both ``(n_bands,)``.

    ``gain_w_m2_sr_nm`` is also the radiance step of one DN: rounding to whole DN leaves an
    error of at most half of it (RMS ``gain / sqrt(12)``).
    """

    gain_w_m2_sr_nm: FloatArray
    offset_w_m2_sr_nm: FloatArray


def calibration(grid: SpectralGrid, band_set: BandSet, params: DetectorParameters) -> Calibration:
    """The per-band linear calibration of the detector chain.

    Equation (the inverse of :func:`~orss.instrument.simulate_dn` without noise, clipping or
    fixed pattern)::

        L = ((DN - bias_dn) * g - I_dark t) / (K_b * eta_b)

    with ``g`` the gain (electrons per DN), ``I_dark t`` the mean dark electrons, ``K_b`` the
    band's responsivity (:func:`~orss.instrument.band_responsivity_electrons`) and ``eta_b =
    sum_i q_bi lambda_i / (h c)`` the photons per joule of a spectrum that is flat across the
    band. ``L`` is in W m^-2 sr^-1 nm^-1.

    Validity: a real spectrum is not flat, so the result differs from the band-mean radiance
    by the covariance of wavelength and radiance over the band relative to the product of
    their means: below 0.5 % for bands of 40 nm or less above 400 nm and a relative spectral
    slope up to 0.01 per nm. Saturated readings give a lower bound only. Noise is not removed,
    so a dark pixel may come out below zero.

    Args:
        grid: wavelength grid, nm.
        band_set: the sensor's bands compiled on ``grid``.
        params: the detector's values.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007).
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    photons_per_joule = photon_band_weights(grid, band_set).sum(axis=1)
    per_electron = 1.0 / (band_responsivity_electrons(band_set, params) * photons_per_joule)
    gain = params.gain_electrons_per_dn
    assert gain is not None  # noqa: S101 - resolved on creation
    assert params.bias_dn is not None  # noqa: S101 - resolved on creation
    return Calibration(
        np.asarray(gain * per_electron),
        np.asarray(-(params.bias_dn * gain + params.dark_electrons) * per_electron),
    )


def radiance_from_dn(dn: ArrayLike, found: Calibration) -> FloatArray:
    """Radiance, W m^-2 sr^-1 nm^-1, of digital numbers ``(..., n_bands)``: ``gain * DN +
    offset`` of :func:`calibration`, whose validity range applies."""
    values = as_real_array("dn", dn)
    bands = found.gain_w_m2_sr_nm.size
    if values.ndim < 1 or values.shape[-1] != bands:
        raise InstrumentShapeError(f"dn must have shape (..., {bands}), got {values.shape}")
    return np.asarray(values * found.gain_w_m2_sr_nm + found.offset_w_m2_sr_nm, dtype=np.float64)
