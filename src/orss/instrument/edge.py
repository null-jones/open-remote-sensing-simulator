"""The MTF of an image, measured on a straight slanted edge (the method of ISO 12233)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import InstrumentShapeError, InvalidSignalError
from orss.instrument._validate import as_real_array, finite_non_negative, integer

__all__ = ["EdgeMtf", "measure_edge_mtf"]

FloatArray = NDArray[np.float64]

_MIN_LINES = 8
#: rounds of finding the edge in every line and fitting a straight line through the points
_FITS = 4
_MIN_SIDE_PX = 6


@dataclass(frozen=True, eq=False)
class EdgeMtf:
    """What :func:`measure_edge_mtf` found.

    Attributes:
        angle_deg: the edge's angle from the nearer image axis, degrees.
        near_vertical: True if the edge runs down the image (measured across columns).
        distance_px: distances from the edge along its normal, pixels.
        edge_spread: the image's value at those distances, in its own unit.
        fit_rms_px: rms distance of the lines' edges from the straight line, pixels. Above
            about 0.1 the edge is curved, noisy or not alone, and the MTF is not to be trusted.
    """

    angle_deg: float
    near_vertical: bool
    distance_px: FloatArray
    edge_spread: FloatArray
    oversample: int
    fit_rms_px: float

    def mtf(self, frequency_cyc_px: ArrayLike) -> FloatArray:
        """MTF along the edge's normal at frequencies in cycles per pixel (Nyquist: 0.5), 1 at 0.

        The line spread function is the difference of the edge spread function, weighted by a
        Hamming window centred on its peak (which lowers the noise); the responses of the
        sample bins and of the difference are divided out.
        """
        frequency = np.asarray(frequency_cyc_px, np.float64)
        line = np.diff(self.edge_spread)
        index = np.arange(line.size)
        weight = np.abs(line)
        near = np.abs(index - int(np.argmax(weight))) <= 3 * self.oversample
        peak = float((index[near] * weight[near]).sum() / weight[near].sum())
        reach = max(peak, line.size - 1 - peak)
        line = line * (0.54 + 0.46 * np.cos(math.pi * (index - peak) / reach))
        phase = np.exp(-2j * math.pi * np.multiply.outer(frequency, index / self.oversample))
        bins = np.sinc(frequency / self.oversample) ** 2
        out: FloatArray = np.abs(phase @ line) / abs(line.sum()) / bins
        return out


def measure_edge_mtf(
    image: ArrayLike, *, oversample: int = 4, half_width_px: float = 12.0
) -> EdgeMtf:
    """Find the straight edge in an image and sample its edge spread function finely.

    The edge is located in every line across it, a straight line is fitted through those
    points, and all pixels are binned by their distance from that line, ``1 / oversample``
    pixel wide.

    Args:
        image: ``(rows, cols)``, one edge between two uniform areas, crossing the whole image.
            Any linear unit; either polarity; vertical-like or horizontal-like.
        oversample: bins per pixel, 2 to 16.
        half_width_px: distance from the edge used on each side; lowered to what fits.

    Returns:
        :class:`EdgeMtf`.

    Raises:
        InstrumentShapeError: not a 2-D image of at least 8 x 8.
        InvalidSignalError: non-finite values, no edge, an edge that leaves the image's sides,
            or one so close to an image axis (or 45 degrees) that some bins stay empty; tilt it
            2 to 30 degrees from an axis.

    Validity: the edge is straight and the areas beside it uniform. The result is of the whole
    image chain, pixel included, along the normal of the edge. Noise of 1 % of the contrast
    over 100 lines leaves an uncertainty of about 0.02 in the MTF at Nyquist.

    Reference: ISO 12233:2017, annex on the slanted-edge method; Burns, "Slanted-edge MTF for
    digital camera and scanner analysis", Proc. IS&T PICS (2000).
    """
    data = as_real_array("image", image)
    bins_per_px = integer("oversample", oversample)
    width = finite_non_negative("half_width_px", half_width_px)
    if data.ndim != 2 or min(data.shape) < _MIN_LINES:
        raise InstrumentShapeError(f"image must be (rows, cols), at least 8 x 8, got {data.shape}")
    if not 2 <= bins_per_px <= 16:
        raise InvalidSignalError(f"oversample must be 2 to 16, got {oversample!r}")
    data = np.asarray(data, np.float64)
    if not np.isfinite(data).all():
        raise InvalidSignalError("image must be finite everywhere")
    # which way the edge runs: across which axis do the line means of the steps differ most
    near_vertical = bool(
        abs(np.diff(data, axis=1).sum(axis=1)).sum() >= abs(np.diff(data, axis=0).sum(axis=0)).sum()
    )
    lines = data if near_vertical else data.T
    offset, slope, residual = _fit_edge(lines)
    angle = math.atan(slope)
    rows, cols = lines.shape
    y = np.arange(rows) + 0.5
    x = np.arange(cols) + 0.5
    centre = offset + slope * y
    distance = (x[None, :] - centre[:, None]) * math.cos(angle)
    fits = float(min(centre.min(), cols - centre.max()) * math.cos(angle))
    width = math.floor(min(width, fits) * bins_per_px) / bins_per_px
    if fits < _MIN_SIDE_PX or width < 3:
        raise InvalidSignalError(
            f"the edge needs at least {_MIN_SIDE_PX} pixels of image on both sides of it in "
            "every line (and half_width_px of at least 3)"
        )
    count = round(2 * width * bins_per_px)
    keep = (distance >= -width) & (distance < width)
    at = np.floor((distance[keep] + width) * bins_per_px).astype(int)
    number = np.bincount(at, minlength=count)[:count]
    if number.min() == 0:
        raise InvalidSignalError(
            f"the edge is at {math.degrees(angle):.2f} degrees from an image axis and cannot "
            "be sampled finely enough there (too close to the axis, or a tangent that is a "
            "simple fraction, as at 18.4, 26.6 or 45 degrees); use another angle from 2 to 30 "
            "degrees, a longer edge or a smaller oversample"
        )
    total = np.bincount(at, weights=lines[keep], minlength=count)[:count]
    # the mean distance in a bin differs from its middle: interpolate back onto the middles
    where = np.bincount(at, weights=distance[keep], minlength=count)[:count] / number
    middle = (np.arange(count) + 0.5) / bins_per_px - width
    spread = np.interp(middle, where, total / number)
    return EdgeMtf(
        abs(math.degrees(angle)),
        near_vertical,
        middle,
        spread,
        bins_per_px,
        residual * math.cos(angle),
    )


def _fit_edge(lines: FloatArray) -> tuple[float, float, float]:
    """``x = offset + slope * y`` through the edge of each row, and the rms distance along the
    rows of all the lines' edges from it."""
    rows, cols = lines.shape
    step = np.diff(lines, axis=1)
    total = step.sum()
    spread = float(np.ptp(lines))
    if not spread > 0 or abs(total) / rows < 0.25 * spread:
        raise InvalidSignalError("no edge found: the two sides of the image do not differ")
    step = step * np.sign(total)
    at = np.arange(cols - 1) + 1.0
    y = np.arange(rows) + 0.5
    # start from the steepest place of each line, smoothed so that noise does not pick it
    smooth = step.copy()
    smooth[:, 1:-1] = (step[:, :-2] + 2 * step[:, 1:-1] + step[:, 2:]) / 4
    guess = at[np.argmax(smooth, axis=1)]
    offset, slope = 0.0, 0.0
    for round_ in range(_FITS):
        if round_:
            guess = offset + slope * y
        weight = np.clip(1.0 - ((at[None, :] - guess[:, None]) / 7.0) ** 2, 0.0, None)
        moment = step * weight
        mass = moment.sum(axis=1)
        good = mass > 0.25 * abs(total) / rows
        if good.sum() < _MIN_LINES:
            raise InvalidSignalError("no straight edge found that crosses the image")
        found = (moment @ at)[good] / mass[good]
        design = np.stack([np.ones(good.sum()), y[good]], axis=1)
        fit = np.linalg.lstsq(design, found, rcond=None)[0]
        # a line far from the fit is not the edge (a blemish, or noise)
        miss = np.abs(design @ fit - found)
        keep = miss <= max(3.0 * float(np.median(miss)), 0.5)
        fit = np.linalg.lstsq(design[keep], found[keep], rcond=None)[0]
        offset, slope = float(fit[0]), float(fit[1])
    residual = float(np.sqrt(np.mean((design @ fit - found) ** 2)))
    return offset, slope, residual
