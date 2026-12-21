"""Analytic signal-to-noise ratio and noise-equivalent radiance difference.

**Thread safety.** All functions are pure (no shared state), so they may be called from several
threads at once; :class:`SnrResult` is a frozen dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.core import BandSet, SpectralGrid
from orss.errors import InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument._validate import as_real_array, check_output_bytes, require_instance
from orss.instrument.limits import DEFAULT_MAX_OUTPUT_BYTES
from orss.instrument.params import DetectorParameters
from orss.instrument.radiance import DEFAULT_MAX_CHUNK_BYTES, signal_electrons

__all__ = [
    "MIN_NOISE_DN",
    "SATURATION_MARGIN_SIGMA",
    "SnrResult",
    "analytic_snr",
    "snr_for_radiance",
]

FloatArray = NDArray[np.float64]

#: Bytes per element of an :class:`SnrResult` plus the temporaries of the budget: 14 float64
#: arrays (112) and 2 boolean arrays (2) in the result, rounded up to 136 for the temporaries.
_BUDGET_BYTES_PER_ELEMENT = 136


#: Saturation margin in standard deviations: a pixel is flagged when its mean plus this many
#: standard deviations reaches the top of the range, because a Gaussian with its mean below the
#: limit still has a tail beyond it that the clip removes (0.13% at 3 sigma).
SATURATION_MARGIN_SIGMA = 3.0

#: Smallest total noise before quantisation, in DN, for the Gaussian-plus-uniform-rounding
#: noise model to hold. EMVA Standard 1288 Release 4.0 Linear, Annex C.4: the quantisation
#: variance 1/12 DN^2 is exact only for noise of at least 0.5 DN.
MIN_NOISE_DN = 0.5


@dataclass(frozen=True)
class SnrResult:
    """Analytic noise budget per band (arrays share one shape; variances in electrons^2).

    Two signal-to-noise ratios are reported, named after EMVA Standard 1288 Release 4.0
    Linear: the **temporal SNR** (``snr_temporal``) counts only noise that changes from frame
    to frame, and the **total SNR** (``snr_total``) also counts the fixed-pattern (spatial)
    noise, which is the pixel-to-pixel scatter inside one frame. ``snr``,
    ``total_variance_e2`` and ``noise_electrons`` are the one the caller asked for with
    ``include_fixed_pattern`` (default: temporal).

    Attributes:
        signal_electrons: mean signal ``S``, electrons.
        shot_variance_e2: ``S`` (temporal).
        dark_variance_e2: ``D``, dark rate * t (temporal).
        read_variance_e2: ``sigma_read^2`` (temporal).
        quantisation_variance_e2: ``gain^2 / 12`` (temporal).
        prnu_variance_e2: ``(s_prnu S)^2`` (spatial; always computed from the detector
            values, 0 without PRNU).
        drnu_variance_e2: ``(s_drnu D)^2`` (spatial).
        offset_variance_e2: ``s_offset^2`` (spatial).
        total_variance_e2: temporal terms, plus the three spatial terms when
            ``include_fixed_pattern`` is set.
        temporal_variance_e2: the four temporal terms only.
        noise_electrons: ``sqrt(total_variance_e2)``.
        snr: ``S / noise_electrons``; NaN where ``saturated``.
        snr_temporal: ``S / sqrt(temporal variance)``; NaN where ``saturated``.
        snr_total: ``S / sqrt(temporal + spatial variance)``; NaN where ``saturated``.
        include_fixed_pattern: whether ``snr`` and ``total_variance_e2`` include the spatial
            terms.
        saturated: True where ``S + D + 3 noise`` reaches ``min(full_well, gain * (max_dn -
            bias_dn + 0.5))``, the largest charge the well and the converter can represent;
            the unclipped noise budget is then not valid and the SNRs are NaN there.
        approximations_valid: False where the Gaussian-noise-plus-uniform-rounding model of the
            budget fails: where the noise before quantisation is below 0.5 DN (EMVA C.4:
            ``sqrt(total - gain^2/12) < 0.5 gain``), or where the reading is within three noise
            standard deviations of the DN 0 clip (``bias_dn * gain + S + D - gain / 2 < 3
            sigma``). The budget's variance and mean are then biased, by about 11% in variance
            for a 0.41 DN Gaussian centred on an integer DN, and the Monte Carlo statistics of
            :func:`orss.instrument.detect` do not match it.
    """

    signal_electrons: FloatArray
    shot_variance_e2: FloatArray
    dark_variance_e2: FloatArray
    read_variance_e2: FloatArray
    quantisation_variance_e2: FloatArray
    prnu_variance_e2: FloatArray
    drnu_variance_e2: FloatArray
    offset_variance_e2: FloatArray
    total_variance_e2: FloatArray
    temporal_variance_e2: FloatArray
    noise_electrons: FloatArray
    snr: FloatArray
    snr_temporal: FloatArray
    snr_total: FloatArray
    include_fixed_pattern: bool
    saturated: NDArray[np.bool_]
    approximations_valid: NDArray[np.bool_]

    def noise_equivalent_radiance(self, band_mean_radiance_w_m2_sr_nm: ArrayLike) -> FloatArray:
        """Noise-equivalent radiance difference NEΔL, W m^-2 sr^-1 nm^-1.

        Equation: ``NEΔL = sigma_total / (dS/dL) = L_mean / SNR``, where the signal is proportional
        to the band-mean radiance ``L_mean`` of the scene spectrum (the spectral shape is held
        fixed and only its level changes), so ``dS/dL = S / L_mean``.

        Args:
            band_mean_radiance_w_m2_sr_nm: the band-mean radiance ``L_mean`` that produced
                ``signal_electrons`` (from :func:`orss.instrument.band_radiance`), broadcasting
                to the result's shape.

        Returns:
            NEΔL, W m^-2 sr^-1 nm^-1, shape of the broadcast of the arguments. **Where the
            mean signal is 0 (``snr`` = 0) it is infinity** (no radiance difference can be
            detected from a signal that does not change with radiance), and **where the band is
            saturated (``snr`` NaN) it is NaN**: the budget is not valid there.

        Raises:
            InvalidSignalError: a radiance that is negative, not finite or not real.

        Validity: the signal is taken proportional to the band-mean radiance (no offset), and
        the noise as that of the budget (:func:`analytic_snr`); the spectral shape of the scene
        is held fixed.

        Reference: EMVA Standard 1288, Release 4.0 Linear (2021), section 6; J. R. Schott,
        *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007), chapter on sensor
        performance (NEΔL).

        Thread safety: pure.
        """
        radiance: FloatArray = np.asarray(
            as_real_array("band_mean_radiance_w_m2_sr_nm", band_mean_radiance_w_m2_sr_nm),
            dtype=np.float64,
        )
        if not np.isfinite(radiance).all() or (radiance < 0).any():
            raise InvalidSignalError("band mean radiance must be finite and non-negative")
        with np.errstate(divide="ignore", invalid="ignore"):
            result: FloatArray = radiance / self.snr
        return result


def analytic_snr(
    signal_electrons_per_pixel: ArrayLike,
    params: DetectorParameters,
    *,
    include_fixed_pattern: bool = False,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> SnrResult:
    """Signal-to-noise ratio of one pixel's reading from the noise budget.

    Equations (electrons; the signal ``S`` and dark ``D`` are Poisson, the rest independent;
    the structure follows EMVA Standard 1288 Release 4.0 Linear, sections 3.1 and 6)::

        var_temporal = S + D + sigma_read^2 + gain^2 / 12
        var_spatial  = (s_prnu S)^2 + (s_drnu D)^2 + s_offset^2
        SNR_temporal = S / sqrt(var_temporal)
        SNR_total    = S / sqrt(var_temporal + var_spatial)

    ``S`` is the mean signal above the bias (``bias_dn`` is an offset and carries no signal);
    ``D = dark rate * t`` is the mean thermal dark signal, the only dark term that is Poisson;
    ``sigma_read`` read noise; ``gain^2/12`` the variance of uniform rounding error of width
    ``gain`` (Sheppard 1898); ``s_prnu`` the PRNU relative standard deviation; ``s_drnu`` the
    relative standard deviation of the dark-rate factor (the dark-rate variance across pixels
    is ``(s_drnu D)^2``, on top of the Poisson ``D``); ``s_offset`` the offset non-uniformity
    in electrons. These match exactly the draws of :func:`orss.instrument.detect`: PRNU
    multiplies the signal before its Poisson draw (pixel variance ``S + (s S)^2``), the DRNU
    factor multiplies the dark mean before its draw (``D + (s D)^2``), and the offset is added
    after read noise.

    Args:
        signal_electrons_per_pixel: mean signal ``S``, electrons, finite and >= 0, any shape
            (normally per band).
        params: detector values, including the fixed-pattern standard deviations and the bias.
        include_fixed_pattern: ``False`` (default) gives the temporal SNR, the noise of one
            pixel over many frames (``result.snr`` is the temporal SNR); ``True`` gives the
            total SNR, the pixel-to-pixel scatter inside one frame. Both are always present
            in the result as ``snr_temporal`` and ``snr_total``.
        max_output_bytes: refuse an input whose result would exceed this many bytes (14
            float64 arrays and 2 boolean arrays, about 114 bytes per element, plus temporaries:
            counted as 136), before allocating anything; default 8 GiB.

    Returns:
        :class:`SnrResult`, including the ``saturated`` and ``approximations_valid`` flags.

    Raises:
        InvalidSignalError: negative, non-finite or non-real signal; a signal so large that
            the variance overflows float64; a total noise variance of exactly 0 (only possible
            with a gain so small that gain^2/12 underflows, which the detector parameters
            refuse), where the SNR is undefined.
        InstrumentOutputTooLargeError: the result would exceed ``max_output_bytes``.
        InvalidInstrumentParameterError: ``params`` of the wrong type.

    Thread safety: pure.

    Validity: see ``SnrResult.saturated`` and ``SnrResult.approximations_valid``. In
    addition the Poisson terms are treated as Gaussian, which needs ``S + D`` of at least
    about 10 electrons; the quantisation term needs noise of at least 0.5 DN (EMVA C.4).

    Reference: EMVA Standard 1288 Release 4.0 Linear (2021), sections 2.7, 3.1, 6 and Annex
    C.4; J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 3; W. F. Sheppard
    (1898), Proc. London Math. Soc. 29, 353 (quantisation variance).
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    if not isinstance(include_fixed_pattern, bool | np.bool_):
        raise InvalidInstrumentParameterError(
            f"include_fixed_pattern must be True or False, got {include_fixed_pattern!r}"
        )
    raw = as_real_array("signal_electrons_per_pixel", signal_electrons_per_pixel)
    check_output_bytes("the noise budget", raw.size, _BUDGET_BYTES_PER_ELEMENT, max_output_bytes)
    signal: FloatArray = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(signal).all() or (signal < 0).any():
        raise InvalidSignalError("signal electrons must be finite and non-negative")
    gain = params.gain_electrons_per_dn
    with np.errstate(all="ignore"):
        return _budget(signal, params, gain, include_fixed_pattern)


def _budget(
    signal: FloatArray, params: DetectorParameters, gain: float, include_fixed_pattern: bool
) -> SnrResult:
    """The noise budget; overflow is reported once, after the arrays are built."""
    # NumPy scalars: a Python float raises OverflowError on ``x ** 2`` instead of giving inf.
    f64 = np.float64
    gain = f64(gain)
    dark_mean = f64(params.dark_electrons)
    shot = signal.copy()
    dark = np.full_like(signal, dark_mean)
    read = np.full_like(signal, f64(params.read_noise_electrons) ** 2)
    quant = np.full_like(signal, gain**2 / 12.0)
    prnu = (f64(params.prnu_relative_std) * signal) ** 2
    drnu = np.full_like(signal, (f64(params.drnu_relative_std) * dark_mean) ** 2)
    offset = np.full_like(signal, f64(params.offset_nonuniformity_electrons) ** 2)
    temporal = shot + dark + read + quant
    spatial = prnu + drnu + offset
    total = temporal + spatial if include_fixed_pattern else temporal
    noise = np.sqrt(total)
    # Saturation: the largest charge the well holds and the converter can represent.
    limit = min(params.full_well_electrons, gain * (params.max_dn - params.bias_dn + 0.5))
    saturated = signal + dark_mean + SATURATION_MARGIN_SIGMA * noise >= limit
    # Validity of the Gaussian + uniform-rounding approximations.
    noise_before_quantisation = np.sqrt(total - quant)
    enough_noise = noise_before_quantisation >= MIN_NOISE_DN * gain
    clear_of_zero = (
        params.bias_dn * gain + signal + dark_mean - 0.5 * gain
        >= SATURATION_MARGIN_SIGMA * noise_before_quantisation
    )

    if not (np.isfinite(total).all() and np.isfinite(temporal + spatial).all()):
        raise InvalidSignalError(
            "the noise variance overflows float64 (signal_electrons_per_pixel above about "
            f"1e150 electrons, or a detector gain of {gain:g} electrons per DN): check the "
            "signal's units and the detector values"
        )

    if (total <= 0).any() or (temporal <= 0).any():
        raise InvalidSignalError(
            "the total noise variance is 0 (read noise, dark, quantisation and shot noise all "
            f"vanish at a gain of {gain:g} electrons per DN), so the SNR is undefined; give the "
            "detector a gain of at least 1e-6 electrons per DN"
        )

    def ratio(variance: FloatArray) -> FloatArray:
        return np.where(saturated, np.nan, signal / np.sqrt(variance))

    return SnrResult(
        signal_electrons=signal,
        shot_variance_e2=shot,
        dark_variance_e2=dark,
        read_variance_e2=read,
        quantisation_variance_e2=quant,
        prnu_variance_e2=prnu,
        drnu_variance_e2=drnu,
        offset_variance_e2=offset,
        total_variance_e2=total,
        temporal_variance_e2=temporal,
        noise_electrons=noise,
        snr=ratio(total),
        snr_temporal=ratio(temporal),
        snr_total=ratio(temporal + spatial),
        include_fixed_pattern=include_fixed_pattern,
        saturated=saturated,
        approximations_valid=enough_noise & clear_of_zero,
    )


def snr_for_radiance(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    params: DetectorParameters,
    *,
    include_fixed_pattern: bool = False,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> SnrResult:
    """SNR per band for a given at-aperture radiance spectrum (or cube).

    Computes the mean signal with :func:`orss.instrument.signal_electrons` and passes it to
    :func:`analytic_snr`. ``noise_equivalent_radiance`` of the result needs the band-mean
    radiance from :func:`orss.instrument.band_radiance`.

    Equations, units, validity and references: those of :func:`signal_electrons` (radiance in
    W m^-2 sr^-1 nm^-1 to electrons) and :func:`analytic_snr` (electrons to SNR, dimensionless).

    Raises:
        As :func:`signal_electrons` and :func:`analytic_snr`.

    Thread safety: pure.
    """
    signal = signal_electrons(
        radiance_w_m2_sr_nm,
        grid,
        band_set,
        params,
        max_chunk_bytes=max_chunk_bytes,
        max_output_bytes=max_output_bytes,
    )
    return analytic_snr(
        signal,
        params,
        include_fixed_pattern=include_fixed_pattern,
        max_output_bytes=max_output_bytes,
    )
