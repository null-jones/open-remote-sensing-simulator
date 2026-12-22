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
* a distance ``d`` farther out it is ``n`` held within ``p +- d batter_percent / 100``, a bank
  that ends where it meets the natural ground.

Distances are horizontal, in metres. The outline is kept to the mesh's resolution.
"""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from orss.errors import TerrainError
from orss.geo import TerrainSurface
from orss.scene.footprints import Rings, contains
from orss.scene.polygon import make_polygon
from orss.scene.spec.models import GradedArea

__all__ = ["grade_terrain", "graded_extent"]

FloatArray = NDArray[np.float64]

_SAMPLES = 41  # a side of the grid the plane is fitted over
_MOVED_M = 1e-3  # a change at the edge of the mesh that means the bank runs off it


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


def grade_terrain(surface: TerrainSurface, areas: tuple[GradedArea, ...]) -> TerrainSurface:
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
        reach = shoulder + relief / batter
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
        new = np.clip(natural, design - batter * away, design + batter * away)
        moved = (np.abs(new - natural) > _MOVED_M).reshape(window.shape[:2])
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
