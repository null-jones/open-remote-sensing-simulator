"""Analytic signal-to-noise ratio and noise-equivalent radiance difference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.core import BandSet, SpectralGrid
from orss.errors import InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument.noise import MAX_PRNU_RELATIVE_STD
from orss.instrument.params import DetectorParameters
from orss.instrument.radiance import DEFAULT_MAX_CHUNK_BYTES, signal_electrons

__all__ = ["SnrResult", "analytic_snr", "snr_for_radiance"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SnrResult:
    """Analytic noise budget per band (arrays share one shape; variances in electrons^2).

    Attributes:
        signal_electrons: mean signal ``S``, electrons.
        shot_variance_e2: ``S``.
        dark_variance_e2: ``D`` (dark rate * t).
        read_variance_e2: ``sigma_read^2``.
        quantisation_variance_e2: ``gain^2 / 12``.
        prnu_variance_e2: ``(s_prnu S)^2`` (0 without PRNU).
        dsnu_variance_e2: ``s_dsnu^2`` (0 without DSNU).
        total_variance_e2: sum of the six terms.
        noise_electrons: ``sqrt(total_variance_e2)``.
        snr: ``S / noise_electrons``.
        saturated: True where ``S + D`` reaches the full well; the unclipped noise budget is
            then not valid and ``snr`` is NaN there.
    """

    signal_electrons: FloatArray
    shot_variance_e2: FloatArray
    dark_variance_e2: FloatArray
    read_variance_e2: FloatArray
    quantisation_variance_e2: FloatArray
    prnu_variance_e2: FloatArray
    dsnu_variance_e2: FloatArray
    total_variance_e2: FloatArray
    noise_electrons: FloatArray
    snr: FloatArray
    saturated: NDArray[np.bool_]

    def noise_equivalent_radiance(self, band_mean_radiance_w_m2_sr_nm: ArrayLike) -> FloatArray:
        """Noise-equivalent radiance difference NEΔL, W m^-2 sr^-1 nm^-1.

        Equation: ``NEΔL = sigma_total / (dS/dL) = L_mean / SNR``, where the signal is proportional
        to the band-mean radiance ``L_mean`` of the scene spectrum (the spectral shape is held
        fixed and only its level changes), so ``dS/dL = S / L_mean``.

        Args:
            band_mean_radiance_w_m2_sr_nm: the band-mean radiance ``L_mean`` that produced
                ``signal_electrons`` (from :func:`orss.instrument.band_radiance`), broadcasting
                to the result's shape.

        Raises:
            InvalidSignalError: a radiance that is negative or not finite.
        """
        radiance: FloatArray = np.asarray(band_mean_radiance_w_m2_sr_nm, dtype=np.float64)
        if not np.isfinite(radiance).all() or (radiance < 0).any():
            raise InvalidSignalError("band mean radiance must be finite and non-negative")
        with np.errstate(divide="ignore", invalid="ignore"):
            result: FloatArray = radiance / self.snr
        return result


def analytic_snr(
    signal_electrons_per_pixel: ArrayLike,
    params: DetectorParameters,
    *,
    prnu_relative_std: float = 0.0,
    dsnu_electrons_std: float = 0.0,
) -> SnrResult:
    """Signal-to-noise ratio of one pixel's reading from the noise budget.

    Equations (electrons; the signal ``S`` and dark ``D`` are Poisson, the rest independent)::

        var = S + D + sigma_read^2 + gain^2 / 12 + (s_prnu S)^2 + s_dsnu^2
        SNR = S / sqrt(var)

    ``S`` shot noise, ``D = dark rate * t`` dark shot noise, ``sigma_read`` read noise,
    ``gain^2/12`` the variance of uniform rounding error of width ``gain`` (Δ²/12 with Δ the
    DN step in electrons; round-to-nearest), ``s_prnu`` the PRNU relative standard deviation
    and ``s_dsnu`` the DSNU standard deviation (electrons). With the fixed-pattern terms
    the noise is the pixel-to-pixel standard deviation in one frame; without them (the
    defaults) it is the temporal noise of one pixel.

    Args:
        signal_electrons_per_pixel: mean signal ``S``, electrons, finite and >= 0, any shape
            (normally per band).
        params: detector values.
        prnu_relative_std: ``s_prnu``, 0 to 0.1. Not in the sensor document yet; default 0.
        dsnu_electrons_std: ``s_dsnu``, electrons >= 0. Not in the sensor document yet;
            default 0.

    Returns:
        :class:`SnrResult`.

    Raises:
        InvalidSignalError: negative or non-finite signal.
        InvalidInstrumentParameterError: invalid fixed-pattern parameters.

    Validity: signal and dark well below the full well (``saturated`` flags the rest); read
    noise not clipped at DN 0 (signal at least about 3 sigma_total above zero); a gain no
    larger than about twice the total electron noise so that the rounding error is uniform and
    uncorrelated with the signal (Sheppard's correction, exact for Gaussian noise).

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 3; W. F. Sheppard
    (1898), Proc. London Math. Soc. 29, 353 (quantisation variance).
    """
    s_prnu = float(prnu_relative_std)
    s_dsnu = float(dsnu_electrons_std)
    if not 0.0 <= s_prnu <= MAX_PRNU_RELATIVE_STD:
        raise InvalidInstrumentParameterError(
            f"prnu_relative_std must be within 0 to {MAX_PRNU_RELATIVE_STD:g}, "
            f"got {prnu_relative_std!r}"
        )
    if not np.isfinite(s_dsnu) or s_dsnu < 0:
        raise InvalidInstrumentParameterError(
            f"dsnu_electrons_std must be finite and at least 0, got {dsnu_electrons_std!r}"
        )
    signal: FloatArray = np.asarray(signal_electrons_per_pixel, dtype=np.float64)
    if not np.isfinite(signal).all() or (signal < 0).any():
        raise InvalidSignalError("signal electrons must be finite and non-negative")
    shot = signal.copy()
    dark = np.full_like(signal, params.dark_electrons)
    read = np.full_like(signal, params.read_noise_electrons**2)
    quant = np.full_like(signal, params.gain_e_per_dn**2 / 12.0)
    prnu = (s_prnu * signal) ** 2
    dsnu = np.full_like(signal, s_dsnu**2)
    total = shot + dark + read + quant + prnu + dsnu
    noise = np.sqrt(total)
    saturated = signal + params.dark_electrons >= params.full_well_electrons
    snr = np.where(saturated, np.nan, signal / noise)
    return SnrResult(
        signal_electrons=signal,
        shot_variance_e2=shot,
        dark_variance_e2=dark,
        read_variance_e2=read,
        quantisation_variance_e2=quant,
        prnu_variance_e2=prnu,
        dsnu_variance_e2=dsnu,
        total_variance_e2=total,
        noise_electrons=noise,
        snr=snr,
        saturated=saturated,
    )


def snr_for_radiance(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    params: DetectorParameters,
    *,
    prnu_relative_std: float = 0.0,
    dsnu_electrons_std: float = 0.0,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> SnrResult:
    """SNR per band for a given at-aperture radiance spectrum (or cube).

    Computes the mean signal with :func:`orss.instrument.signal_electrons` and passes it to
    :func:`analytic_snr`. ``noise_equivalent_radiance`` of the result needs the band-mean
    radiance from :func:`orss.instrument.band_radiance`.

    Raises:
        As :func:`signal_electrons` and :func:`analytic_snr`.
    """
    signal = signal_electrons(
        radiance_w_m2_sr_nm, grid, band_set, params, max_chunk_bytes=max_chunk_bytes
    )
    return analytic_snr(
        signal, params, prnu_relative_std=prnu_relative_std, dsnu_electrons_std=dsnu_electrons_std
    )
