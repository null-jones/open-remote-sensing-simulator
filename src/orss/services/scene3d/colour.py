"""The natural colour of a reflectance spectrum: what the material looks like in daylight.

For a reflectance ``r(lambda)`` lit by an illuminant ``S(lambda)`` the tristimulus values are

    X = k sum r S xbar,  Y = k sum r S ybar,  Z = k sum r S zbar

over 380 to 780 nm in 1 nm steps, with ``xbar, ybar, zbar`` the CIE 1931 2 degree colour
matching functions. These are taken from the multi-lobe Gaussian fit of Wyman, Sloan and
Shirley, "Simple Analytic Approximations to the CIE XYZ Color Matching Functions", JCGT 2(2),
2013 (equation 4); its worst error is about 1 % of the peak of ``ybar`` or ``xbar``. ``S`` is a
Planck radiator at 6504 K, the correlated colour temperature of daylight D65 (the tabulated D65
spectrum is not used, so that nothing has to be downloaded). The result is converted to linear
sRGB (IEC 61966-2-1) and divided by that of a perfect white, so that reflectance 1 is white
(1, 1, 1) and any grey is exactly grey. That von Kries step removes the difference between the
Planck spectrum's white and D65's; what remains of the illuminant approximation is a small
effect on strongly coloured surfaces. Colours outside the sRGB gamut are clipped.
"""

from collections.abc import Sequence
from functools import cache

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "ILLUMINANT_K",
    "REQUIRED_NM",
    "colour_matching",
    "illuminant",
    "linear_to_srgb",
    "reflectance_to_linear_rgb",
    "srgb_to_linear",
]

FloatArray = NDArray[np.float64]

ILLUMINANT_K = 6504.0
REQUIRED_NM = (400.0, 700.0)
"""A spectrum must cover this range to have a colour: nothing is extrapolated."""
_FIRST_NM, _LAST_NM = 380.0, 780.0

_XYZ_TO_SRGB = np.array(
    [
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ]
)


def _lobe(x: FloatArray, peak: float, left: float, right: float) -> FloatArray:
    sigma = np.where(x < peak, left, right)
    return np.asarray(np.exp(-0.5 * ((x - peak) / sigma) ** 2), dtype=np.float64)


def colour_matching(wavelength_nm: Sequence[float] | FloatArray) -> FloatArray:
    """``(3, n)``: CIE 1931 2 degree ``xbar, ybar, zbar`` at wavelengths in nm (Wyman et al.
    2013, multi-lobe fit)."""
    x = np.asarray(wavelength_nm, dtype=np.float64)
    xbar = (
        1.056 * _lobe(x, 599.8, 37.9, 31.0)
        + 0.362 * _lobe(x, 442.0, 16.0, 26.7)
        - 0.065 * _lobe(x, 501.1, 20.4, 26.2)
    )
    ybar = 0.821 * _lobe(x, 568.8, 46.9, 40.5) + 0.286 * _lobe(x, 530.9, 16.3, 31.1)
    zbar = 1.217 * _lobe(x, 437.0, 11.8, 36.0) + 0.681 * _lobe(x, 459.0, 26.0, 13.8)
    return np.stack([xbar, ybar, zbar])


def illuminant(wavelength_nm: Sequence[float] | FloatArray) -> FloatArray:
    """Relative spectral radiance of a Planck radiator at :data:`ILLUMINANT_K` (arbitrary
    scale): ``lambda^-5 / (exp(c2 / (lambda T)) - 1)`` with c2 = 1.4388e7 nm K."""
    x = np.asarray(wavelength_nm, dtype=np.float64)
    return np.asarray((x / 560.0) ** -5 / np.expm1(1.438777e7 / (x * ILLUMINANT_K)))


@cache
def _grid() -> tuple[FloatArray, FloatArray]:
    wavelength = np.arange(_FIRST_NM, _LAST_NM + 0.5)
    weighted = colour_matching(wavelength) * illuminant(wavelength)
    return wavelength, weighted


def reflectance_to_linear_rgb(
    wavelength_nm: Sequence[float] | FloatArray, values: Sequence[float] | FloatArray
) -> FloatArray | None:
    """Linear sRGB ``(3,)`` in 0 to 1 of a reflectance spectrum (fractions), linearly
    interpolated between its points; ``None`` if it has no finite values across
    :data:`REQUIRED_NM`.

    Wavelengths in 380 to 780 nm outside the spectrum are left out of the sums, of the sample
    and of the white alike: a spectrum known from 400 to 700 nm has the colour of that range.
    """
    x = np.asarray(wavelength_nm, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 2 or x[0] > REQUIRED_NM[0] or x[-1] < REQUIRED_NM[1]:
        return None
    grid, weighted = _grid()
    inside = (grid >= x[0]) & (grid <= x[-1])
    sample = np.interp(grid[inside], x, y)
    xyz = weighted[:, inside] @ sample
    white = weighted[:, inside].sum(axis=1)
    rgb = (_XYZ_TO_SRGB @ xyz) / (_XYZ_TO_SRGB @ white)
    return np.asarray(np.clip(rgb, 0.0, 1.0), dtype=np.float64)


def linear_to_srgb(linear: FloatArray) -> FloatArray:
    """The sRGB transfer curve (IEC 61966-2-1), 0 to 1 in and out."""
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.asarray(
        np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-12) ** (1 / 2.4) - 0.055)
    )


def srgb_to_linear(srgb: FloatArray) -> FloatArray:
    """The inverse of :func:`linear_to_srgb`, 0 to 1 in and out."""
    c = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.asarray(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))
