"""The heights of an elevation grid on square cells of the scene's frame.

What cover that follows terrain is worked out from (docs/science/physics/terrain-cover.md).
It is taken from the posts of the file, not from the mesh: it does not depend on the camera,
on the pixel or on graded areas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from orss.errors import ElevationFileError
from orss.geo._values import FloatArray
from orss.geo.elevation import ElevationGrid
from orss.geo.frames import LocalFrame, utm_projection

__all__ = ["MAX_FOLLOW_CELLS", "HeightGrid", "regular_heights"]

MAX_FOLLOW_CELLS = 4_000_000
"""Most posts of the grid; a larger file is averaged over blocks of posts first."""

_CHUNK = 1 << 18


@dataclass(frozen=True, eq=False)
class HeightGrid:
    """Elevations on a regular grid of square cells, x east and y north.

    Attributes:
        x0_m: x of column 0, metres in the scene's frame.
        y0_m: y of row 0, the southernmost, metres.
        cell_m: spacing of the columns and of the rows, metres.
        elevation_m: ``(rows, cols)``, metres above the file's vertical datum, NaN where the
            file has no value.
        rank_box_m: ``(x_min, y_min, x_max, y_max)`` of the ground whose values are ranked,
            metres; ``None`` is the whole grid.
    """

    x0_m: float
    y0_m: float
    cell_m: float
    elevation_m: FloatArray
    rank_box_m: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        self.elevation_m.setflags(write=False)


def _block_means(values: FloatArray, k: int) -> FloatArray:
    """Means of ``k`` by ``k`` blocks of the posts, ignoring missing ones; the last block of a
    row or column is the posts that are left."""
    if k == 1:
        return values
    have = np.isfinite(values)
    total = np.where(have, values, 0.0)
    count = have.astype(np.float64)
    for axis in (0, 1):
        starts = np.arange(0, total.shape[axis], k)
        total = np.add.reduceat(total, starts, axis=axis)
        count = np.add.reduceat(count, starts, axis=axis)
    with np.errstate(invalid="ignore"):
        return np.asarray(total / count, np.float64)


def regular_heights(
    grid: ElevationGrid, frame: LocalFrame, max_cells: int = MAX_FOLLOW_CELLS
) -> HeightGrid:
    """``grid`` resampled bilinearly onto square cells aligned with the frame's axes.

    The cell is the geometric mean of the posts' spacings at the middle of the grid. The grid
    holds the frame's box round all posts; cells more than half a post outside the file are
    NaN (missing). Where that would be more than ``max_cells`` cells, the cells are made larger,
    and blocks of posts are averaged first where a cell holds two or more of them each way.

    Args:
        grid: from :func:`~orss.geo.read_elevation`.
        frame: the scene's frame.
        max_cells: most cells of the result, at least 4.
    """
    values = np.asarray(grid.elevation_m, dtype=np.float64)
    rows, cols = values.shape
    if rows < 2 or cols < 2:
        raise ElevationFileError(
            "file",
            f"has {rows} rows and {cols} columns: cover that follows terrain needs at least 2 "
            "of each",
        )
    x_file, y_file = grid.x, grid.y

    def local(x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
        if grid.crs.zone is None:
            return frame.to_local(y, x)
        projection = utm_projection(grid.crs.zone, south=grid.crs.south)
        return frame.to_local(*projection.inverse(x, y))

    edge_x = np.concatenate([x_file, x_file, np.full(rows, x_file[0]), np.full(rows, x_file[-1])])
    edge_y = np.concatenate([np.full(cols, y_file[0]), np.full(cols, y_file[-1]), y_file, y_file])
    east, north = local(edge_x, edge_y)
    low_x, high_x = float(east.min()), float(east.max())
    low_y, high_y = float(north.min()), float(north.max())

    mid_row, mid_col = (rows - 1) // 2, (cols - 1) // 2
    at_x = x_file[[mid_col, mid_col + 1, mid_col]]
    at_y = y_file[[mid_row, mid_row, mid_row + 1]]
    e, n = local(at_x, at_y)
    post_x = math.hypot(e[1] - e[0], n[1] - n[0])
    post_y = math.hypot(e[2] - e[0], n[2] - n[0])
    cell = math.sqrt(post_x * post_y)

    def count(d: float) -> tuple[int, int]:
        return (
            math.floor((high_y - low_y) / d + 0.5) + 1,
            math.floor((high_x - low_x) / d + 0.5) + 1,
        )

    d = cell
    while math.prod(count(d)) > max_cells:
        d *= 1.001 * math.sqrt(math.prod(count(d)) / max_cells)
    out_rows, out_cols = count(d)
    # average whole blocks of posts first where cells are twice the posts' spacing or more
    k = max(1, int(d / cell))
    averaged = _block_means(values, k)
    y0 = low_y
    out = np.empty((out_rows, out_cols))
    per = max(1, _CHUNK // out_cols)
    for start in range(0, out_rows, per):
        part = slice(start, min(start + per, out_rows))
        x, y = np.meshgrid(
            low_x + d * np.arange(out_cols), y0 + d * np.arange(part.start, part.stop)
        )
        latitude, longitude = frame.from_local(x, y)
        if grid.crs.zone is None:
            middle = 0.5 * (x_file[0] + x_file[-1])
            fx = longitude + 360.0 * np.round((middle - longitude) / 360.0)
            fy = latitude
        else:
            projection = utm_projection(grid.crs.zone, south=grid.crs.south)
            fx, fy = projection.forward(latitude, longitude)
        col = (fx - x_file[0]) / grid.x_step
        row = (y_file[0] - fy) / grid.y_step
        outside = (col < -0.5) | (col > cols - 0.5) | (row < -0.5) | (row > rows - 0.5)
        # in posts of the averaged grid, whose value stands at the middle of its block
        col = np.clip((col - (k - 1) / 2) / k, 0, averaged.shape[1] - 1)
        row = np.clip((row - (k - 1) / 2) / k, 0, averaged.shape[0] - 1)
        c = np.minimum(col.astype(np.int64), max(averaged.shape[1] - 2, 0))
        r = np.minimum(row.astype(np.int64), max(averaged.shape[0] - 2, 0))
        tx, ty = col - c, row - r
        c1 = np.minimum(c + 1, averaged.shape[1] - 1)
        r1 = np.minimum(r + 1, averaged.shape[0] - 1)

        def mix(a: FloatArray, b: FloatArray, t: FloatArray) -> FloatArray:
            # a missing post matters only where it has a weight
            return np.where(t <= 0, a, np.where(t >= 1, b, a + t * (b - a)))

        top = mix(averaged[r, c], averaged[r, c1], tx)
        bottom = mix(averaged[r1, c], averaged[r1, c1], tx)
        out[part] = np.where(outside, np.nan, mix(top, bottom, ty))
    return HeightGrid(low_x, y0, d, out)
