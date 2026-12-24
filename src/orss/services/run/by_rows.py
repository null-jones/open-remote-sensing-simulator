"""The picture and the noise summary of an image too large to hold: a few rows at a time.

Both give what :func:`orss.services.run.colour.white_level` and
:func:`orss.services.run.accuracy.noise_summary` give of the whole image, holding only counts
and the few values near the ones looked for. Each takes a function that reads the image again
from the start, because the order statistics need more than one pass.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.services.run.colour import LOWEST_WHITE, to_pixels

__all__ = [
    "Values",
    "noise_summary_by_rows",
    "order_statistics",
    "percentile",
    "picture_by_rows",
    "white_level_of",
]

#: One pass over some values: any number of 1-D arrays of finite float64.
Values = Callable[[], Iterable[NDArray[np.float64]]]

_BINS = 4096
#: Values collected and sorted at once: 8 MB.
_HELD = 1_000_000


def _extent(values: Values) -> tuple[int, float, float]:
    count, low, high = 0, math.inf, -math.inf
    for part in values():
        if part.size:
            count += part.size
            low, high = min(low, float(part.min())), max(high, float(part.max()))
    return count, low, high


def _select(values: Values, rank: int, count: int, low: float, high: float) -> float:
    """The value at ``rank`` (from 0) of the ``count`` values in ``[low, high]``."""
    while count > _HELD and low < high:
        edges = np.linspace(low, high, _BINS + 1)
        number = np.zeros(_BINS, np.int64)
        least, most = np.full(_BINS, np.inf), np.full(_BINS, -np.inf)
        for part in values():
            inside = part[(part >= low) & (part <= high)]
            where = np.clip(np.searchsorted(edges, inside, side="right") - 1, 0, _BINS - 1)
            number += np.bincount(where, minlength=_BINS)
            np.minimum.at(least, where, inside)
            np.maximum.at(most, where, inside)
        before = np.cumsum(number) - number
        chosen = int(np.searchsorted(before, rank, side="right")) - 1
        rank -= int(before[chosen])
        count, low, high = int(number[chosen]), float(least[chosen]), float(most[chosen])
    if low == high:
        return low
    held = np.concatenate([p[(p >= low) & (p <= high)] for p in values()])
    return float(np.partition(held, rank)[rank])


def order_statistics(values: Values, ranks: Sequence[int]) -> tuple[int, list[float]]:
    """How many values there are, and the ones at ``ranks`` of them sorted (from 0; a negative
    rank counts from the end). No values: ``(0, [])``."""
    count, low, high = _extent(values)
    if count == 0:
        return 0, []
    return count, [_select(values, r % count, count, low, high) for r in ranks]


def percentile(values: Values, percent: float) -> float | None:
    """``numpy.percentile(all the values, percent)``, its default (linear) rule; None without
    values."""
    count, _, _ = _extent(values)
    if count == 0:
        return None
    virtual = (count - 1) * (percent / 100.0)
    below = math.floor(virtual)
    share = virtual - below
    _, (a, b) = order_statistics(values, [below, min(below + 1, count - 1)])
    # numpy's _lerp, so that the last bit is its own
    return b - (b - a) * (1.0 - share) if share >= 0.5 else a + (b - a) * share


def white_level_of(values: Values, lowest: float) -> float:
    """:func:`orss.services.run.colour.white_level` of values read a part at a time."""
    found = percentile(values, 99.0)
    return 1.0 if found is None else max(found, lowest)


def noise_summary_by_rows(
    layers: Sequence[Callable[[slice], NDArray[Any]]],
    category: NDArray[np.uint8],
    names: Sequence[str],
    rows_at_once: int,
) -> dict[str, dict[str, Any]]:
    """:func:`~orss.services.run.accuracy.noise_summary` of layers read by rows.

    Args:
        layers: one reader per noise wavelength: the rows of a slice, ``(rows, cols)``.
        category: ``(rows, cols)``: bit ``i`` set where the pixel belongs to ``names[i]``.
        names: the names of the groups of pixels.
    """
    rows = category.shape[0]

    def reader(layer: Callable[[slice], NDArray[Any]], bit: int) -> Values:
        def parts() -> Iterable[NDArray[np.float64]]:
            for start in range(0, rows, rows_at_once):
                here = slice(start, min(rows, start + rows_at_once))
                chosen = (category[here] & (1 << bit)) != 0
                found = np.asarray(layer(here), dtype=np.float64)[chosen]
                yield found[np.isfinite(found)]

        return parts

    summary: dict[str, dict[str, Any]] = {}
    for bit, name in enumerate(names):
        median: list[float | None] = []
        rms: list[float | None] = []
        pixels = []
        for layer in layers:
            values = reader(layer, bit)
            count, squares = 0, []
            for part in values():
                count += part.size
                squares.append(float(np.sum(part**2)))
            pixels.append(count)
            if count:
                _, middle = order_statistics(values, [(count - 1) // 2, count // 2])
                median.append((middle[0] + middle[1]) / 2.0)
                rms.append(math.sqrt(math.fsum(squares) / count))
            else:
                median.append(None)
                rms.append(None)
        summary[name] = {"pixels": min(pixels, default=0), "median": median, "rms": rms}
    return summary


def picture_by_rows(
    reflectance: Callable[[slice], NDArray[np.float64]],
    shape: tuple[int, int],
    left_out: NDArray[np.bool_] | None,
    rows_at_once: int,
) -> tuple[float, NDArray[np.uint8]]:
    """The white level and the 8-bit picture of apparent reflectance read by rows.

    Args:
        reflectance: the rows of a slice, ``(rows, cols, 3)``.
        shape: ``(rows, cols)`` of the image.
        left_out: pixels that do not set the white level (glints), or None.

    Returns:
        ``(white, pixels)``: what :func:`~orss.services.run.colour.white_level` and
        :func:`~orss.services.run.colour.to_pixels` give of the whole image.
    """
    rows, columns = shape
    strips = [slice(r, min(rows, r + rows_at_once)) for r in range(0, rows, rows_at_once)]

    def values() -> Iterable[NDArray[np.float64]]:
        for strip in strips:
            image = reflectance(strip)
            if left_out is not None:
                image = image[~left_out[strip]]
            yield image[np.isfinite(image)]

    white = white_level_of(values, LOWEST_WHITE)
    pixels = np.empty((rows, columns, 3), np.uint8)
    for strip in strips:
        pixels[strip] = to_pixels(reflectance(strip), white)
    return white, pixels
