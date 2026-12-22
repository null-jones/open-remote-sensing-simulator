"""Framing cameras, orthographic or perspective.

Orientation (docs/specs.md): row 0 is the top of the image, columns run to the right, never
mirrored. The top points towards ``heading_deg`` (azimuth, clockwise from north) as nearly as
the boresight allows; with heading 0 at nadir, up is north and right is east.

The boresight passes through the target; the camera is ``altitude_m`` above it, in the
direction (view zenith, view azimuth) from it. ``gsd_m`` is altitude times the pixel's angular
size (pixel pitch / focal length): the pixel at nadir on the ground.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from orss.errors import RenderError
from orss.geo import TerrainSurface
from orss.render.view_geometry import slant_range_m

__all__ = ["Camera", "direction_vector"]

FloatArray = NDArray[np.float64]

Projection = Literal["perspective", "orthographic"]


def direction_vector(zenith_deg: float, azimuth_deg: float) -> FloatArray:
    """Unit vector (east, north, up) towards zenith angle and azimuth (clockwise from north)."""
    z, a = math.radians(zenith_deg), math.radians(azimuth_deg)
    return np.array([math.sin(z) * math.sin(a), math.sin(z) * math.cos(a), math.cos(z)])


@dataclass(frozen=True)
class Camera:
    """A frame camera over the scene.

    Attributes:
        rows, cols: image size.
        gsd_m: altitude times the pixel's angular size.
        altitude_m: height of the camera above the target.
        view_zenith_deg, view_azimuth_deg: direction from the target to the camera.
        heading_deg: azimuth that the top of the image points to.
        target_m: the point the boresight passes through (east, north, up).
        projection: ``"perspective"``, or ``"orthographic"`` (parallel rays, pixels of
            ``gsd_m`` perpendicular to the boresight).
    """

    rows: int
    cols: int
    gsd_m: float
    altitude_m: float = 500.0
    view_zenith_deg: float = 0.0
    view_azimuth_deg: float = 0.0
    heading_deg: float = 0.0
    target_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    projection: Projection = "perspective"

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise RenderError("the image needs at least one row and one column")
        if not (self.gsd_m > 0 and self.altitude_m > 0):
            raise RenderError("gsd_m and altitude_m must be positive")
        if not 0 <= self.view_zenith_deg < 90:
            raise RenderError(f"view_zenith_deg must be in [0, 90), got {self.view_zenith_deg}")
        if self.projection not in ("perspective", "orthographic"):
            raise RenderError(
                f"projection must be 'perspective' or 'orthographic', got {self.projection!r}; "
                "pushbroom cameras are not supported yet"
            )

    def on_terrain(self, terrain: TerrainSurface) -> Camera:
        """This camera with its target's height moved onto the terrain (ADR-0003, decision 2):
        ``altitude_m`` is then the height above the ground at the target.

        Raises:
            OutsideTerrainError: the target is not over the terrain.
        """
        x, y, _ = self.target_m
        return replace(self, target_m=(x, y, float(terrain.height(x, y))))

    @property
    def axes(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Unit vectors (right, up, forward) of the image."""
        forward = -direction_vector(self.view_zenith_deg, self.view_azimuth_deg)
        heading = direction_vector(90.0, self.heading_deg)
        up = heading - (heading @ forward) * forward
        up = up / np.linalg.norm(up)
        return np.cross(forward, up), up, forward

    @property
    def position_m(self) -> FloatArray:
        """Camera position."""
        distance = slant_range_m(self.altitude_m, self.view_zenith_deg)
        to_camera = direction_vector(self.view_zenith_deg, self.view_azimuth_deg)
        out: FloatArray = np.asarray(self.target_m, np.float64) + distance * to_camera
        return out

    def rays(
        self, u: np.ndarray, v: np.ndarray, origin_m: np.ndarray | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Rays through image points (u across from the left edge, v down from the top, pixels).

        Returns origins, relative to ``origin_m``, and unit directions, both float64.
        """
        right, up, forward = self.axes
        x = (np.asarray(u, np.float64) - self.cols / 2)[..., None] * self.gsd_m
        y = (self.rows / 2 - np.asarray(v, np.float64))[..., None] * self.gsd_m
        offset = x * right + y * up
        position = self.position_m
        if origin_m is not None:
            position = position - origin_m
        if self.projection == "orthographic":
            return position + offset, np.broadcast_to(forward, offset.shape).copy()
        direction = forward * self.altitude_m + offset
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        return np.broadcast_to(position, offset.shape).copy(), direction
