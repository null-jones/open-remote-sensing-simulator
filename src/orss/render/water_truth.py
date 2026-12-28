"""The depth of the water under each pixel, for the truth layers (ADR-0009, section 6; WP-8.3).

Found from the geometry alone, on a fixed grid of rays through each pixel, so it has no noise
and does not depend on the samples of the picture. A pixel with water at its edge averages the
rays that meet water.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from orss.render.renderer import Renderer

__all__ = ["SUBRAYS", "water_depths"]

SUBRAYS = 4
"""Rays along each side of a pixel."""


def water_depths(
    renderer: Renderer, window: tuple[int, int, int, int]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """``(depth, depth_below)`` of the block ``(row, col, rows, cols)``, metres, NaN where no
    ray of the pixel meets water.

    ``depth``: vertical distance from the water level to the bottom where the ray, refracted at
    the surface, meets it; what the pixel shows. ``depth_below``: that straight under the point
    where the ray meets the surface, at the pixel's place on a map.
    """
    water = renderer._water
    assert water is not None  # noqa: S101 - asked for water scenes only
    row, col, rows, cols = window
    camera = renderer.camera
    origin = np.array([*water.origin_xy_m, 0.0])
    along = (np.arange(SUBRAYS) + 0.5) / SUBRAYS
    u = (col + np.arange(cols)[:, None] + along).ravel()  # cols * SUBRAYS
    v = (row + np.arange(rows)[:, None] + along).ravel()
    out = np.zeros((2, rows, cols))
    count = np.zeros((rows, cols))
    # one row of pixels at a time: the memory is that of its rays
    for i in range(rows):
        uu, vv = np.meshgrid(u, v[i * SUBRAYS : (i + 1) * SUBRAYS])
        starts, directions = camera.rays(uu.ravel(), vv.ravel(), origin)
        starts32 = np.ascontiguousarray(starts, np.float32)
        directions32 = np.ascontiguousarray(directions, np.float32)
        t = (water.water.level_m - starts[:, 2]) / directions[:, 2]
        point = starts + t[:, None] * directions
        wet = t > 0
        if water.water.outline is not None:
            wet &= water.water.outline.evaluate(point[:, :2] + water.origin_xy_m) > 0
        found = renderer.intersector.intersect(starts32, directions32)
        wet[found.index[found.t < t[found.index]]] = False
        dry = renderer.scene.dry
        if dry is not None:  # as the tracer: kept out where an object lies beyond
            inside = found.index[wet[found.index]]
            wet[inside[dry.covers(point[inside, :2] + water.origin_xy_m)]] = False
        at = np.flatnonzero(wet)
        pixel = np.broadcast_to(np.arange(cols).repeat(SUBRAYS), (SUBRAYS, cols * SUBRAYS))
        pixel = pixel.ravel()[at]
        down = np.broadcast_to([0.0, 0.0, -1.0], (len(at), 3))
        for k, direction in enumerate((directions[at], down)):
            depth = water.bottom_point(point[at], direction)[1].depth_m
            out[k, i] = np.bincount(pixel, weights=depth, minlength=cols)
        count[i] = np.bincount(pixel, minlength=cols)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = out / count
    return mean[0].astype(np.float32), mean[1].astype(np.float32)
