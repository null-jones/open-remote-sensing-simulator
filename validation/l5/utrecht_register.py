"""The shared names of step B, the registration of the two pictures and the class masks
(WP-2.16d). Pictures are ``(rows, columns, 10)`` of reflectance, the bands in the order of
:data:`BANDS`; NaN is no data. The choices are in ``stored/utrecht_measures.md``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, optimize

#: the ten bands compared
BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
PIXEL_M = 10.0
#: pixels left out on every side: the registration's 3 pixels and one more
EDGE_PX = 4
#: largest shift of the registration on each axis, pixels
MAX_SHIFT_PX = 3.0
#: a shift above this is flagged (the design stops the study), m
SHIFT_FLAG_M = 15.0
CLASSES = ("grass", "trees", "asphalt", "roofs", "water")
PLANTS = ("grass", "trees")
BUILT = ("asphalt", "roofs")
PURE_SHARE = 0.9
MIN_PURE = 50
CONTRAST_BANDS = ("B04", "B08", "B11")
SPECTRUM_BANDS = ("B04", "B08")
#: the most of the pixels that may lack data for B1, B4, B5 and B6
MAX_MISSING = 0.1
#: wavelengths of the fitted slope, m
SHORT_M, LONG_M = 40.0, 800.0
SPECTRUM_BINS = 12
NULL_SHIFT_PX = 20  # 200 m
EDGE_BANDS = ("B04", "B08")
MIN_EDGES = 5
SEED = 20250612
STREAM = 2164  # of this comparison, in SeedSequence

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
#: a straight edge: two points ``(column, row)`` in pixels, pixel (0, 0) covering 0 to 1
Edge = tuple[tuple[float, float], tuple[float, float]]


def band(name: str) -> int:
    return BANDS.index(name)


def inner(array: NDArray[Any]) -> NDArray[Any]:
    """Without the outer :data:`EDGE_PX` pixels."""
    return array[EDGE_PX:-EDGE_PX, EDGE_PX:-EDGE_PX]


def rng_for(*words: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, STREAM, *words]))


def spread(values: Sequence[float] | FloatArray) -> float:
    """The standard deviation of the finite replicates (NaN if fewer than two)."""
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return float(a.std(ddof=1)) if a.size > 1 else math.nan


def verdict(passed: bool) -> str:
    return "pass" if passed else "fail"


# ------------------------------------------------------------------------ registration


def shift_picture(picture: FloatArray, east_px: float, south_px: float) -> FloatArray:
    """``out[r, c] = in[r - south_px, c - east_px]`` of ``(rows, columns, ...)`` by a phase ramp
    on the mirrored picture. An all-pass filter: it shifts below a pixel without blurring."""
    pad = 16
    widths = [(pad, pad), (pad, pad)] + [(0, 0)] * (picture.ndim - 2)
    wide = np.pad(picture, widths, mode="reflect")
    rows, cols = wide.shape[:2]
    phase = np.add.outer(np.fft.fftfreq(rows) * south_px, np.fft.fftfreq(cols) * east_px)
    ramp = np.exp(-2j * np.pi * phase).reshape(rows, cols, *([1] * (picture.ndim - 2)))
    moved = np.fft.ifft2(np.fft.fft2(wide, axes=(0, 1)) * ramp, axes=(0, 1)).real
    out: FloatArray = moved[pad:-pad, pad:-pad]
    return out


def correlation(a: FloatArray, b: FloatArray) -> float:
    """Pearson's r over the pixels finite in both."""
    good = np.isfinite(a) & np.isfinite(b)
    x, y = a[good] - a[good].mean(), b[good] - b[good].mean()
    scale = math.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y) / scale if scale > 0 else math.nan


def find_shift(synthetic: FloatArray, real: FloatArray) -> tuple[float, float]:
    """``(east, south)`` in pixels that the synthetic picture must move to lie on the real one:
    the largest mean correlation of B04 and B08 over the inner pixels, within 3 pixels."""
    layers = [band(b) for b in ("B04", "B08")]
    moving = synthetic[..., layers]
    fixed = inner(real[..., layers])

    def cost(shift: FloatArray | tuple[int, int]) -> float:
        moved = inner(shift_picture(moving, shift[0], shift[1]))
        return -float(np.mean([correlation(moved[..., k], fixed[..., k]) for k in (0, 1)]))

    steps = range(-int(MAX_SHIFT_PX), int(MAX_SHIFT_PX) + 1)
    best = min(((x, y) for y in steps for x in steps), key=cost)
    found = optimize.minimize(
        cost,
        np.array(best, float),
        method="Nelder-Mead",
        bounds=[(-MAX_SHIFT_PX, MAX_SHIFT_PX)] * 2,
        options={
            "xatol": 1e-4,
            "fatol": 1e-10,
            "initial_simplex": np.array(best, float)
            + np.array([[0, 0], [0.5, 0], [0, 0.5]]) * np.where(np.array(best) > 0, -1, 1),
        },
    )
    return float(found.x[0]), float(found.x[1])


def shift_uncertainty(synthetic: FloatArray, real: FloatArray) -> tuple[float, float]:
    """Standard error of :func:`find_shift` from its spread over 3 x 3 parts of the picture."""
    found = []
    for rows in np.array_split(np.arange(real.shape[0]), 3):
        for cols in np.array_split(np.arange(real.shape[1]), 3):
            part = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
            found.append(find_shift(synthetic[part], real[part]))
    error = np.std(np.array(found), axis=0, ddof=1) / 3.0
    return float(error[0]), float(error[1])


# ------------------------------------------------------------------------------ classes


def pure_pixels(share: FloatArray) -> BoolArray:
    """Pixels whose share of a class is at least 90 %, and whose eight neighbours' is too."""
    pure = share >= PURE_SHARE
    out: BoolArray = ndimage.binary_erosion(pure, np.ones((3, 3), bool), border_value=0)
    return out


def shift_shares(
    shares: Mapping[str, FloatArray], east_px: float, south_px: float
) -> dict[str, FloatArray]:
    """The classes moved with the synthetic picture, linear between pixels (no ringing)."""
    return {
        name: ndimage.shift(share, (south_px, east_px), order=1, mode="nearest")
        for name, share in shares.items()
    }
