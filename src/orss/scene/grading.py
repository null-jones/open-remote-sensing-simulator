"""Earthworks: ground levelled for what is built on it (``ground.graded``).

A car park, a road or a yard does not lie on a hillside as it is: it is graded to a gentle plane,
cut into the slope above and filled out below. This moves posts of the terrain mesh and adds no
geometry, so everything that reads the ground (the tracer, object placement, the camera, the
height layers) sees the same earthworks.

For each area, in the order given, with ``n(x, y)`` the ground before it and ``p(x, y)`` the
graded plane:

* ``p`` is the least-squares plane of ``n`` over the outline, its gradient shortened to
  ``max_slope_percent / 100`` and its height set to keep the mean of ``n`` there, so that about
  as much is cut as is filled;
* within one mesh diagonal of the outline or inside it, the ground is ``p`` (every triangle
  inside the outline is then exactly on the plane);
* a distance ``d`` farther out it is ``n`` held within ``p +- e(d) batter_percent / 100``, a
  bank that ends where it meets the natural ground. ``e`` rounds the shoulder: ``d^2 / (2 L)``
  up to ``L`` = 1.5 m and ``d - L / 2`` beyond. Where the bank meets the ground (the toe of a
  fill, the top of a cut) the two are blended over the same length. Corners come out as cones;
* only ground joined to the area is moved: a bank ends where it first meets the natural
  ground, and a hillside farther out that rises past the envelope is left as it is;
* so that the toe is not a drawn line, ``d`` is shortened by up to a fifth by noise of 5 to
  12 m, from the scene's seed: the bank is nowhere steeper than about 1.3 times
  ``batter_percent``.

Distances are horizontal, in metres. The outline is kept to the mesh's resolution.
"""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from orss.errors import TerrainError
from orss.geo import TerrainSurface
from orss.scene.footprints import Rings, contains
from orss.scene.polygon import make_polygon
from orss.scene.spec.models import GradedArea
from orss.scene.surface.noise import derive_seed, fractal_noise

__all__ = ["grade_terrain", "graded_extent"]

FloatArray = NDArray[np.float64]

_SAMPLES = 41  # a side of the grid the plane is fitted over
_MOVED_M = 1e-3  # a change at the edge of the mesh that means the bank runs off it
_ROUND_M = 1.5  # length over which the shoulder and the toe are rounded
_UNEVEN = 0.2  # share of the distance from the shoulder that noise takes away, at most
_UNEVEN_SCALES_M = (12.0, 5.0)
_UNEVEN_STREAM = 0x70E  # of the scene's seed


def graded_extent(areas: tuple[GradedArea, ...]) -> tuple[float, float, float, float] | None:
    """``(x_min, y_min, x_max, y_max)`` round the outlines, metres; ``None`` without any."""
    if not areas:
        return None
    points = np.array([p for area in areas for p in area.outer_m], np.float64)
    (x0, y0), (x1, y1) = points.min(axis=0).tolist(), points.max(axis=0).tolist()
    return x0, y0, x1, y1


def _distance(points: FloatArray, rings: Rings) -> FloatArray:
    """The horizontal distance of each point to the nearest edge of the rings."""
    best = np.full(len(points), np.inf)
    for a, b in zip(rings.points, rings.ends, strict=True):
        edge = b - a
        share = np.clip((points - a) @ edge / (edge @ edge), 0.0, 1.0)
        best = np.minimum(best, np.hypot(*(points - a - share[:, None] * edge).T))
    return best


def _plane(surface: TerrainSurface, rings: Rings, steepest: float) -> tuple[FloatArray, FloatArray]:
    """``(centre, (level, gradient east, gradient north))`` of the graded plane."""
    low, high = rings.points.min(axis=0), rings.points.max(axis=0)
    # the middles of a grid's cells, so that the samples are spread as the area is
    share = (np.arange(_SAMPLES) + 0.5) / _SAMPLES
    x, y = np.meshgrid(*(low[i] + share * (high[i] - low[i]) for i in (0, 1)))
    grid = np.column_stack([x.ravel(), y.ravel()])
    points = grid[contains(rings, grid)]
    if len(points) < 3:  # a sliver that no cell's middle falls in
        points = rings.points
    z = np.asarray(surface.height(points[:, 0], points[:, 1]), np.float64)
    centre = points.mean(axis=0)
    design = np.column_stack([np.ones(len(points)), points - centre])
    _, east, north = np.linalg.lstsq(design, z, rcond=None)[0]
    gradient = np.array([east, north])
    size = float(np.hypot(*gradient))
    if size > steepest:
        gradient *= steepest / size
    return centre, np.array([z.mean(), *gradient])


def _smooth_min(a: FloatArray, b: FloatArray, width: FloatArray) -> FloatArray:
    """``min(a, b)``, rounded where the two are within ``width`` of each other."""
    share = np.clip(width - np.abs(a - b), 0.0, None) / np.where(width > 0, width, 1.0)
    out: FloatArray = np.minimum(a, b) - share**2 * width / 4
    return out


def _bank(natural: FloatArray, design: FloatArray, away: FloatArray, batter: float) -> FloatArray:
    """``natural`` held between the banks that leave ``design``, ``away`` metres beyond the
    shoulder, with rounded shoulder and toe."""
    run = np.where(away < _ROUND_M, away**2 / (2 * _ROUND_M), away - _ROUND_M / 2)
    half = batter * run
    # never wider than the bank is high there, so that ground on the graded plane stays on it
    width = np.minimum(batter * _ROUND_M, half)
    low = _smooth_min(natural, design + half, width)
    return -_smooth_min(-low, half - design, width)


def grade_terrain(
    surface: TerrainSurface, areas: tuple[GradedArea, ...], seed: int = 0
) -> TerrainSurface:
    """``surface`` with the areas levelled (see the module docstring).

    Raises:
        TerrainError: an outline or its bank reaches past the elevation file's ground.
    """
    if not areas:
        return surface
    mesh = surface.vertices_m.copy(order="C")
    rows, cols = mesh.shape[:2]
    spacing_x = abs(float(mesh[0, -1, 0] - mesh[0, 0, 0])) / (cols - 1)
    spacing_y = abs(float(mesh[0, 0, 1] - mesh[-1, 0, 1])) / (rows - 1)
    shoulder = float(np.hypot(spacing_x, spacing_y))
    graded = surface
    for number, area in enumerate(areas):
        where = f"ground.graded.{number}"
        polygon = make_polygon(area.outer_m)
        rings = Rings.of(polygon.ring(0))
        batter = area.batter_percent / 100
        outline = rings.points
        if np.isnan(graded.height(outline[:, 0], outline[:, 1], outside_nan=True)).any():
            raise TerrainError(where, "reaches past the terrain the elevation file covers")
        centre, (level, *gradient) = _plane(graded, rings, area.max_slope_percent / 100)
        # nothing farther than this can be moved: the bank has met the ground by then
        relief = float(np.ptp(mesh[..., 2]))
        reach = shoulder + (relief / batter + _ROUND_M) / (1 - _UNEVEN)
        low, high = outline.min(axis=0) - reach, outline.max(axis=0) + reach
        x, y = mesh[..., 0], mesh[..., 1]
        column = np.flatnonzero((x.max(axis=0) >= low[0]) & (x.min(axis=0) <= high[0]))
        row = np.flatnonzero((y.max(axis=1) >= low[1]) & (y.min(axis=1) <= high[1]))
        window = mesh[row[0] : row[-1] + 1, column[0] : column[-1] + 1]
        points = window[..., :2].reshape(-1, 2)
        natural = window[..., 2].ravel()
        design = level + (points - centre) @ np.asarray(gradient)
        away = np.where(contains(rings, points), 0.0, _distance(points, rings))
        away = np.maximum(away - shoulder, 0.0)
        noise = fractal_noise(points, derive_seed(seed, _UNEVEN_STREAM + number), _UNEVEN_SCALES_M)
        away *= 1 - _UNEVEN * np.clip(0.5 + noise, 0.0, 1.0)
        new = _bank(natural, design, away, batter)
        shape = window.shape[:2]
        moved = (np.abs(new - natural) > _MOVED_M).reshape(shape)
        pad = (away == 0.0).reshape(shape)
        labels, _ = ndimage.label(moved | pad, structure=np.ones((3, 3)))
        joined = np.isin(labels, np.unique(labels[pad]))
        moved &= joined
        new = np.where(joined.ravel(), new, natural)
        edges = [
            (row[0] == 0, moved[0]),
            (row[-1] == rows - 1, moved[-1]),
            (column[0] == 0, moved[:, 0]),
            (column[-1] == cols - 1, moved[:, -1]),
        ]
        if any(at_edge and line.any() for at_edge, line in edges):
            raise TerrainError(
                where,
                "has a bank that runs off the terrain read: raise batter_percent, set a larger "
                "ground.elevation.extent_m, or grade a smaller area",
            )
        window[..., 2] = new.reshape(window.shape[:2])
        graded = replace(surface, vertices_m=mesh)
    return graded
