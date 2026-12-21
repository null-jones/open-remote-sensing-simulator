"""Default detector values that more than one module computes (standard library only).

The sensor-document models (:mod:`orss.instrument.spec`) must import without NumPy, SciPy or
the spectral core, so the rules that both they and :class:`~orss.instrument.DetectorParameters`
apply live here, in one place, using :mod:`math` only.
"""

from __future__ import annotations

import math

__all__ = [
    "BIAS_MARGIN_SIGMA",
    "MAX_GAIN_ELECTRONS_PER_DN",
    "MIN_BIAS_DN",
    "MIN_GAIN_ELECTRONS_PER_DN",
    "default_bias_dn",
]

#: Smallest and largest conversion gain accepted, electrons per DN (the sensor document's
#: limits). Below the minimum the noise variance ``gain^2 / 12`` underflows float64 and
#: ``full_well / gain`` overflows.
MIN_GAIN_ELECTRONS_PER_DN = 1e-6
MAX_GAIN_ELECTRONS_PER_DN = 1.0e9

#: Number of dark-noise standard deviations between the bias and the DN 0 clip.
BIAS_MARGIN_SIGMA = 3.0

#: Smallest default bias, DN.
MIN_BIAS_DN = 2.0


def default_bias_dn(
    *,
    bit_depth: int,
    gain_electrons_per_dn: float,
    read_noise_electrons: float,
    dark_electrons: float,
    offset_nonuniformity_electrons: float = 0.0,
    drnu_relative_std: float = 0.0,
) -> float:
    """The bias level, in DN, used when none is given.

    Equation::

        sigma_dark = sqrt(sigma_read^2 + D + s_o^2 + (s_d D)^2)        [electrons]
        bias_dn    = min( max( ceil(0.5 + 3 sigma_dark / gain), 2 ), 2**bits - 2 )

    ``sigma_read`` is the read noise (electrons), ``D`` the mean dark electrons per exposure
    (Poisson, variance ``D``), ``s_o`` the offset non-uniformity (electrons) and ``s_d`` the
    dark-current non-uniformity (relative), so ``sigma_dark`` is the standard deviation of a
    dark pixel's reading over the array and over time before quantisation; ``gain`` is in
    electrons per DN. A dark pixel reads 0 when ``E / gain + bias < 0.5`` (rounding), so a
    bias of ``0.5 + 3 sigma_dark / gain`` leaves the zero clip three standard deviations away:
    at most 0.13 % of pixels for Gaussian noise, and fewer for the right-skewed dark counts.
    The rule gives an integer DN, at least 2, and below the largest code (``2**bits - 1``);
    for a 1-bit detector it is 0.

    Basis: EMVA Standard 1288 Release 4.0 Linear (2021), sections 2.7 and 6.5, which require
    the mean dark reading to be high enough that the clip at 0 does not bias the dark
    statistics (fewer than about 0.5 % of pixels at 0). A fixed 2 DN clipped 18 % of dark
    pixels at 14 bits and 41 % at 16 bits (the noise in DN grows as the gain falls).

    Args:
        bit_depth: bits per DN, 1 to 32.
        gain_electrons_per_dn: conversion gain, electrons per DN, > 0.
        read_noise_electrons: ``sigma_read``, electrons, >= 0.
        dark_electrons: ``D``, electrons, >= 0.
        offset_nonuniformity_electrons: ``s_o``, electrons, >= 0.
        drnu_relative_std: ``s_d``, dimensionless, >= 0.

    Returns:
        The bias, DN, a whole number as a float.

    Validity: Gaussian-like dark noise (``D`` of a few electrons or more); an offset or dark
    pattern much heavier-tailed than the stated standard deviations needs an explicit bias.
    """
    max_dn = 2**bit_depth - 1
    variance = (
        read_noise_electrons**2
        + dark_electrons
        + offset_nonuniformity_electrons**2
        + (drnu_relative_std * dark_electrons) ** 2
    )
    sigma_dn = math.sqrt(variance) / gain_electrons_per_dn
    wanted = math.ceil(0.5 + BIAS_MARGIN_SIGMA * sigma_dn) if math.isfinite(sigma_dn) else max_dn
    return float(min(max(wanted, int(MIN_BIAS_DN)), max_dn - 1))
