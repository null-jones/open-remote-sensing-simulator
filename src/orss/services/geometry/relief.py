"""The terrain of a plan: shaded relief, contour lines with heights, and the same in words.

Heights are elevations in the file's vertical datum, metres. The relief is lit from the
north-west, 45 degrees up, as maps are, whatever the sun of the run.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import distance_transform_edt

from orss.geo import TerrainSurface

__all__ = ["Relief", "read_relief"]

FloatArray = NDArray[np.float64]

#: points a side of the map at which the ground is read
_SAMPLES = 400
#: contour lines aimed at between the lowest and the highest ground of the map
_LINES = 10
#: below this difference of heights the ground is called level, metres
_LEVEL_M = 0.5
_CONTOUR = (138, 90, 48)
_INDEX = (96, 56, 20)
_NO_GROUND = (150, 150, 150)
#: the direction to the light: from the north-west, 45 degrees up
_LIGHT = np.array([-0.5, 0.5, np.sqrt(0.5)])


def _step(value: float) -> float:
    """The largest of 1, 2 or 5 times a power of ten that is at most ``value``."""
    base = 10.0 ** np.floor(np.log10(value))
    return float(max(m for m in (1, 2, 5, 10) if m * base <= value * 1.0000001) * base)


@dataclass(frozen=True)
class Relief:
    """The heights under a square map, ``[row, column]`` with row 0 north, NaN where there is
    no ground. ``centre_m`` and ``span_m`` are the map's middle and side in scene metres."""

    height_m: FloatArray
    centre_m: tuple[float, float]
    span_m: float

    @property
    def lowest_m(self) -> float:
        return float(np.nanmin(self.height_m))

    @property
    def highest_m(self) -> float:
        return float(np.nanmax(self.height_m))

    @property
    def interval_m(self) -> float | None:
        """The height between contour lines; None where the ground is level."""
        rise = self.highest_m - self.lowest_m
        if not rise >= _LEVEL_M:
            return None
        return max(_step(rise / _LINES), 0.1)

    def filled(self) -> FloatArray:
        """The heights with the nearest known one where there is no ground, so that the edge
        of the ground draws no cliff and no contour lines."""
        nearest = distance_transform_edt(
            ~np.isfinite(self.height_m), return_distances=False, return_indices=True
        )
        return np.asarray(self.height_m[tuple(nearest)])

    def point(self, row: int, column: int) -> tuple[float, float]:
        """``(east, north)`` of a sample, scene metres."""
        cell = self.span_m / self.height_m.shape[0]
        return (
            self.centre_m[0] - self.span_m / 2 + (column + 0.5) * cell,
            self.centre_m[1] + self.span_m / 2 - (row + 0.5) * cell,
        )

    def shaded(self, canvas: Image.Image, size: int) -> None:
        """Shade the ``size`` x ``size`` map at the top left of ``canvas`` and grey what has no
        ground."""
        cell = self.span_m / self.height_m.shape[0]
        known = np.isfinite(self.height_m)
        height = self.filled()
        down, east = np.gradient(height, cell)
        # twice as steep, so that gentle ground still reads; row numbers grow to the south
        normal = np.dstack([-2 * east, 2 * down, np.ones_like(height)])
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        factor = np.clip(1.0 + 0.7 * (normal @ _LIGHT - _LIGHT[2]), 0.5, 1.25)

        def grown(values: FloatArray) -> FloatArray:
            image = Image.fromarray(values.astype(np.float32))
            return np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), np.float64)

        pixels = np.array(canvas.crop((0, 0, size, size)), np.float64)
        pixels = np.clip(pixels * grown(factor)[..., None], 0, 255)
        pixels[grown(known.astype(np.float64)) < 0.5] = _NO_GROUND
        canvas.paste(Image.fromarray(np.rint(pixels).astype(np.uint8)), (0, 0))

    def contours(self, canvas: Image.Image, size: int) -> list[tuple[float, float, str]]:
        """Draw the contour lines on the map at the top left of ``canvas`` and return places
        ``(x, y, words)`` in map pixels where their heights can be written."""
        interval = self.interval_m
        if interval is None:
            return []
        image = Image.fromarray(self.filled().astype(np.float32))
        height = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), np.float64)
        known = Image.fromarray(np.isfinite(self.height_m).astype(np.uint8) * 255)
        inside = np.asarray(known.resize((size, size), Image.Resampling.NEAREST)) > 0
        band = np.floor(height / interval).astype(np.int64)
        line = np.zeros((size, size), dtype=bool)
        level = np.zeros((size, size), dtype=np.int64)
        for axis in (0, 1):
            here = [slice(None), slice(None)]
            there = [slice(None), slice(None)]
            here[axis], there[axis] = slice(None, -1), slice(1, None)
            a, b = tuple(here), tuple(there)
            crossed = (band[a] != band[b]) & inside[a] & inside[b]
            line[a] |= crossed
            level[a] = np.where(crossed, np.maximum(band[a], band[b]), level[a])
        index = line & (level % 5 == 0)
        thick = index.copy()
        thick[1:] |= index[:-1]
        thick[:, 1:] |= index[:, :-1]
        for where, colour in ((line, _CONTOUR), (thick, _INDEX)):
            canvas.paste(colour, (0, 0), Image.fromarray(where.astype(np.uint8) * 255))

        # index lines are labelled; every line where there are few
        chosen = index if len(np.unique(level[index])) >= 3 else line
        places: list[tuple[float, float, str]] = []
        for value in np.unique(level[chosen]).tolist():
            rows, cols = np.nonzero(chosen & (level == value))
            # the point of the line nearest a spot that moves round, so that labels spread
            turn = 2.4 * len(places)
            at_x = size * (0.5 + 0.28 * np.cos(turn))
            at_y = size * (0.5 + 0.28 * np.sin(turn))
            best = int(np.argmin(np.hypot(cols - at_x, rows - at_y)))
            places.append((float(cols[best]), float(rows[best]), f"{value * interval:g} m"))
        return places

    def words(self, datum: str | None) -> str:
        """The terrain of the map in words, for the legend's text, screen readers and agents."""
        of = datum or "an unknown datum"
        interval = self.interval_m
        if interval is None:
            return f"Terrain: level ground at {self.lowest_m:.1f} m above {of}."
        found = []
        for name, row_column in (
            ("highest", np.nanargmax(self.height_m)),
            ("lowest", np.nanargmin(self.height_m)),
        ):
            row, column = np.unravel_index(int(row_column), self.height_m.shape)
            east, north = self.point(int(row), int(column))
            value = self.height_m[row, column]
            found.append(f"{name} {value:.1f} m at east {east:.0f}, north {north:.0f}")
        missing = "" if np.isfinite(self.height_m).all() else " Grey: no ground there."
        return (
            f"Terrain on the plan, heights above {of}: {'; '.join(found)}. Contour lines every "
            f"{interval:g} m, relief shaded as lit from the north-west.{missing}"
        )


def read_relief(
    terrain: TerrainSurface, centre_m: tuple[float, float], span_m: float
) -> Relief | None:
    """The heights of ``terrain`` under the map of side ``span_m`` round ``centre_m``; None if
    the map holds no ground."""
    at = (np.arange(_SAMPLES) + 0.5) * (span_m / _SAMPLES) - span_m / 2
    x, y = np.meshgrid(centre_m[0] + at, centre_m[1] - at)
    z = np.asarray(terrain.height(x, y, outside_nan=True), np.float64)
    if not np.isfinite(z).any():
        return None
    return Relief(z + terrain.reference_m, centre_m, span_m)
