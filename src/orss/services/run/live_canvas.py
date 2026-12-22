"""How the live preview's picture is put together: coarse levels, the canvas and its colours."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.services.geometry.camera import Camera
from orss.services.run.colour import MISSING, to_pixels, white_level
from orss.services.run.picture import MAX_SIDE_PX, cells, reduced_size
from orss.services.run.renderer import Window

__all__ = ["Canvas", "Level", "colours"]

FloatArray = NDArray[np.float64]

#: Pixels whose colours the white level is taken from, at most about.
WHITE_PIXELS = 100_000
_LUT_SIZE = 1 << 16
#: the quicklook's gamma as a table over 0 to the white level: a picture is made often
_LUT: NDArray[np.uint8] = to_pixels(
    np.repeat(np.linspace(0.0, 1.0, _LUT_SIZE)[:, None, None], 3, axis=2), 1.0
)[:, 0, 0]


def colours(reflectance: NDArray[np.float32], white: float) -> NDArray[np.uint8]:
    """:func:`~orss.services.run.colour.to_pixels` by table: within one level of it above the
    darkest values, at a fifth of the cost."""
    with np.errstate(invalid="ignore"):
        at = reflectance * np.float32((_LUT_SIZE - 1) / white) + np.float32(0.5)
        at = np.clip(np.nan_to_num(at), 0.0, _LUT_SIZE - 1).astype(np.uint16)
    pixels: NDArray[np.uint8] = _LUT[at]
    pixels[~np.isfinite(reflectance).all(axis=-1)] = MISSING
    return pixels


@dataclass
class Level:
    """Coarse pictures at one size: reflectance summed with its sample counts."""

    rows: int
    columns: int
    total: FloatArray
    samples: FloatArray

    @classmethod
    def empty(cls, camera: Camera) -> Level:
        shape = (camera.rows, camera.columns)
        return cls(*shape, np.zeros((*shape, 3)), np.zeros(shape))


class Canvas:
    """The picture: finished full-resolution pixels averaged down over a coarse background."""

    def __init__(self, image: tuple[int, int]) -> None:
        self.rows, self.columns = reduced_size(*image, MAX_SIDE_PX)
        shape = (self.rows, self.columns)
        # the picture's cell of each image row and column
        self.of_row = cells(image[0], self.rows)
        self.of_column = cells(image[1], self.columns)
        self.total = np.zeros((*shape, 3), dtype=np.float32)
        self.done = np.zeros(shape, dtype=np.float32)
        self.full = np.outer(
            np.bincount(self.of_row, minlength=self.rows),
            np.bincount(self.of_column, minlength=self.columns),
        ).astype(np.float32)
        self.missing = np.zeros(shape, dtype=np.float32)
        self.background = np.zeros((*shape, 3), dtype=np.float32)
        # one image pixel per picture pixel, for the white level
        self.point = np.full((*shape, 3), np.nan, dtype=np.float32)
        self.has_point = np.zeros(shape, dtype=bool)
        self.point_row = np.searchsorted(self.of_row, np.arange(self.rows))
        self.point_column = np.searchsorted(self.of_column, np.arange(self.columns))

    def coarse(self, level: Level, window: Window) -> None:
        """Show what ``level`` now holds in ``window``."""
        of_row = cells(self.rows, level.rows)
        of_column = cells(self.columns, level.columns)
        ys = np.flatnonzero((of_row >= window.row) & (of_row < window.row + window.rows))
        xs = np.flatnonzero(
            (of_column >= window.column) & (of_column < window.column + window.columns)
        )
        if ys.size and xs.size:
            from_ = np.ix_(of_row[ys], of_column[xs])
            with np.errstate(invalid="ignore"):
                self.background[np.ix_(ys, xs)] = (
                    level.total[from_] / level.samples[from_][..., None]
                )

    def finished(self, window: Window, reflectance: NDArray[np.float32]) -> None:
        ys = self.of_row[window.row : window.row + window.rows]
        xs = self.of_column[window.column : window.column + window.columns]
        first_y = np.flatnonzero(np.diff(ys, prepend=-1))
        first_x = np.flatnonzero(np.diff(xs, prepend=-1))
        at = np.ix_(ys[first_y], xs[first_x])
        good = np.isfinite(reflectance).all(axis=-1)

        def summed(values: NDArray[Any]) -> NDArray[np.float32]:
            rows = np.add.reduceat(values.astype(np.float32), first_y, axis=0)
            return np.asarray(np.add.reduceat(rows, first_x, axis=1), dtype=np.float32)

        self.total[at] += summed(np.where(good[..., None], reflectance, 0.0))
        self.missing[at] += summed(~good)
        self.done[at] += summed(np.ones(good.shape))
        rows = (self.point_row >= window.row) & (self.point_row < window.row + window.rows)
        columns = (self.point_column >= window.column) & (
            self.point_column < window.column + window.columns
        )
        y, x = np.flatnonzero(rows), np.flatnonzero(columns)
        if y.size and x.size:
            here = np.ix_(y, x)
            source = np.ix_(self.point_row[y] - window.row, self.point_column[x] - window.column)
            self.point[here] = reflectance[source]
            self.has_point[here] = True

    def picture(self) -> tuple[NDArray[np.uint8], float]:
        sample = np.where(self.has_point[..., None], self.point, self.background)
        step = max(1, math.isqrt(self.rows * self.columns // WHITE_PIXELS))
        white = white_level(sample[::step, ::step])
        left = (self.full - self.done)[..., None]
        coarse = np.where(left > 0, self.background, 0.0)
        good = self.full - self.missing
        with np.errstate(invalid="ignore", divide="ignore"):
            value = (self.total + left * coarse) / good[..., None]
        value[self.missing > 0.5 * self.full] = np.nan
        return colours(value, white), white
