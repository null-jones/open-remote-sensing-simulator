"""The ground of a terrain scene as the 3D view draws it.

The drawn mesh is the simulation's own (:class:`~orss.geo.TerrainSurface`), cut to what the
view shows and, if that is more than :data:`MAX_GROUND_TRIANGLES`, reduced to every ``step``-th
vertex of the mesh. Vertices are kept where they are, so the drawn ground meets the simulated
one exactly there, and between them it differs by at most the stated largest height error. What
is placed on the ground is placed by the simulation's mesh, never by this one.

Both meshes are linear on triangles with the same diagonal (north-west to south-east), so their
difference is linear on every piece of the two meshes laid over each other and its largest value
is at a vertex of that: a vertex of the fine mesh, or a crossing of a coarse diagonal with a fine
line. All of them are evaluated, in the mesh's row and column coordinates (the horizontal
positions of a row or column of posts differ from a straight line by millimetres).
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orss.geo import TerrainSurface

__all__ = ["MAX_GROUND_TRIANGLES", "DrawnGround", "draw_ground"]

FloatArray = NDArray[np.float64]

MAX_GROUND_TRIANGLES = 500_000
"""Most triangles of the drawn ground (16 MB of GLB at about 32 bytes a triangle)."""
_BLOCK_CELLS = 250_000
"""A quarter of the heights evaluated at once for the error."""


@dataclass(frozen=True)
class DrawnGround:
    """A part of a terrain surface, reduced for drawing."""

    vertices_m: FloatArray
    """``(rows, cols, 3)``, scene metres, row 0 north."""
    faces: NDArray[np.int64]
    """``(n, 3)`` indices into ``vertices_m.reshape(-1, 3)``, anticlockwise from above."""
    normals: FloatArray
    """``(rows * cols, 3)`` unit normals, smoothed over the neighbours."""
    step: int
    """Every how many vertices of the mesh one is kept."""
    height_error_m: float
    """Largest vertical distance to the simulation's mesh."""

    def edge_m(self) -> FloatArray:
        """The outline, anticlockwise seen from above, ``(n, 3)``; each corner once."""
        v = self.vertices_m
        return np.concatenate([v[-1, :-1], v[::-1, -1][:-1], v[0, :0:-1], v[:-1, 0]])


def _window(
    surface: TerrainSurface, rect: tuple[float, float, float, float]
) -> tuple[slice, slice]:
    """The rows and columns of vertices that cover ``rect``, or all of them if none lies in it."""
    west, south, east, north = rect
    x, y = surface.vertices_m[..., 0], surface.vertices_m[..., 1]
    inside = (x >= west) & (x <= east) & (y >= south) & (y <= north)
    rows, cols = x.shape
    if inside.any():
        found_rows, found_cols = (
            np.flatnonzero(inside.any(axis=1)),
            np.flatnonzero(inside.any(axis=0)),
        )
        row = (max(int(found_rows[0]) - 1, 0), min(int(found_rows[-1]) + 2, rows))
        col = (max(int(found_cols[0]) - 1, 0), min(int(found_cols[-1]) + 2, cols))
    else:  # a rectangle smaller than a cell: the cells round its middle
        away = np.hypot(x - (west + east) / 2, y - (south + north) / 2)
        r, c = divmod(int(np.argmin(away)), cols)
        row, col = (max(r - 1, 0), min(r + 2, rows)), (max(c - 1, 0), min(c + 2, cols))
    return slice(*row), slice(*col)


def _fit(window: slice, size: int, step: int) -> slice:
    """``window`` widened so that its cells are a multiple of ``step``, as far as the mesh
    reaches."""
    start, stop = window.start, window.stop
    short = -(stop - start - 1) % step
    after = min(short, size - stop)
    before = min(short - after, start)
    return slice(start - before, stop + after)


def _kept(cells: int, step: int) -> NDArray[np.int64]:
    return np.unique(np.append(np.arange(0, cells + 1, step), cells))


def draw_ground(
    surface: TerrainSurface,
    rect: tuple[float, float, float, float],
    max_triangles: int = MAX_GROUND_TRIANGLES,
) -> DrawnGround:
    """The part of ``surface`` that covers ``rect`` ``(west, south, east, north)``, reduced until
    it has at most ``max_triangles``."""
    rows, cols = surface.vertices_m.shape[:2]
    row, col = _window(surface, rect)
    step = 1
    while True:
        fitted = _fit(row, rows, step), _fit(col, cols, step)
        heights, widths = (s.stop - s.start - 1 for s in fitted)
        if 2 * math.ceil(heights / step) * math.ceil(widths / step) <= max_triangles:
            break
        step += 1
    part = surface.vertices_m[fitted[0], fitted[1]]
    keep_rows, keep_cols = _kept(part.shape[0] - 1, step), _kept(part.shape[1] - 1, step)
    coarse = part[np.ix_(keep_rows, keep_cols)]
    index = np.arange(coarse.shape[0] * coarse.shape[1]).reshape(coarse.shape[:2])
    nw, ne, sw, se = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    faces = np.stack([nw, sw, se, nw, se, ne], axis=-1).reshape(-1, 3)
    normals = np.cross(np.gradient(coarse, axis=0), np.gradient(coarse, axis=1))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    error = 0.0 if step == 1 else _height_error(part[..., 2], keep_rows, keep_cols)
    return DrawnGround(coarse, faces, normals.reshape(-1, 3), step, error)


def _at(z: FloatArray, row: FloatArray, col: FloatArray) -> FloatArray:
    """Height of the fine mesh at fractional ``(row, col)``."""
    i = np.minimum(row.astype(np.int64), z.shape[0] - 2)
    j = np.minimum(col.astype(np.int64), z.shape[1] - 2)
    v, u = row - i, col - j
    nw, ne, sw, se = z[i, j], z[i, j + 1], z[i + 1, j], z[i + 1, j + 1]
    south_west = nw + v * (sw - nw) + u * (se - sw)
    north_east = nw + u * (ne - nw) + v * (se - ne)
    return np.asarray(np.where(v >= u, south_west, north_east), np.float64)


def _height_error(
    z: FloatArray, keep_rows: NDArray[np.int64], keep_cols: NDArray[np.int64]
) -> float:
    """Largest difference between the fine mesh of heights ``z`` and the coarse one that keeps
    these rows and columns."""
    worst = 0.0
    tall, wide = np.diff(keep_rows), np.diff(keep_cols)
    for b in np.unique(tall):
        for a in np.unique(wide):
            first_rows = keep_rows[:-1][tall == b]
            first_cols = keep_cols[:-1][wide == a]
            # fine vertices of one cell, and where the coarse diagonal crosses fine lines
            v, u = (g.ravel() for g in np.mgrid[0 : b + 1, 0 : a + 1])
            v, u = v / b, u / a
            crossings = [np.arange(n + 1) / n for n in (a, b, abs(a - b)) if n]
            t = np.unique(np.concatenate(crossings))
            v, u = np.concatenate([v, t]), np.concatenate([u, t])
            across = max(_BLOCK_CELLS * 4 // (len(v) * len(first_cols)), 1)
            for at in range(0, len(first_rows), across):
                i = first_rows[at : at + across][:, None, None]
                j = first_cols[None, :, None]
                nw, ne = z[i, j], z[i, j + a]
                sw, se = z[i + b, j], z[i + b, j + a]
                coarse = np.where(
                    v >= u,
                    nw + v * (sw - nw) + u * (se - sw),
                    nw + u * (ne - nw) + v * (se - ne),
                )
                fine = _at(z, i + v * b, j + u * a)
                worst = max(worst, float(np.abs(fine - coarse).max()))
    return worst
