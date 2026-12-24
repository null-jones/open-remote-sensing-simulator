"""Framing cameras, orthographic or perspective.

Orientation (docs/guides/specs.md): row 0 is the top of the image, columns run to the right, never
mirrored. The top points towards ``heading_deg`` (azimuth, clockwise from north) as nearly as
the boresight allows; with heading 0 at nadir, up is north and right is east.

The boresight passes through the target; the camera is ``altitude_m`` above it, in the
direction (view zenith, view azimuth) from it. ``gsd_m`` is altitude times the pixel's angular
size (pixel pitch / focal length): the pixel at nadir on the ground.

A ``level`` camera has its image plane parallel to the ground instead of square to the boresight
(a shift lens). Every pixel then sees an equal square of level ground at the target's height,
however far off nadir: what an image that has to lie on a map grid needs. It is the same pinhole
in the same place, so raised things lean as in any tilted view, and at nadir nothing differs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import RenderError
from orss.geo import TerrainSurface
from orss.render.view_geometry import slant_range_m

__all__ = ["Camera", "direction_vector", "project_points"]

FloatArray = NDArray[np.float64]

Projection = Literal["perspective", "orthographic"]

#: axes further from square than this (a dot product) are a level camera's, not rounding
_SQUARE = 1e-9


def direction_vector(zenith_deg: float, azimuth_deg: float) -> FloatArray:
    """Unit vector (east, north, up) towards zenith angle and azimuth (clockwise from north)."""
    z, a = math.radians(zenith_deg), math.radians(azimuth_deg)
    return np.array([math.sin(z) * math.sin(a), math.sin(z) * math.cos(a), math.cos(z)])


def project_points(
    points_m: ArrayLike,
    position_m: FloatArray,
    axes: tuple[FloatArray, FloatArray, FloatArray],
    altitude_m: float,
    gsd_m: float,
    rows: int,
    cols: int,
) -> tuple[FloatArray, FloatArray]:
    """Where a perspective (pinhole) camera sees points: the inverse of :meth:`Camera.rays`.

    With ``(a, b, k)`` the coefficients of ``p - position = a right + b up + k forward``, and the
    image plane reached at ``altitude_m`` times ``forward``: ``u = cols/2 + a * altitude / (k *
    gsd)`` and ``v = rows/2 - b * altitude / (k * gsd)``. For perpendicular axes ``a``, ``b`` and
    ``k`` are the dot products with them.

    Args:
        points_m: ``(..., 3)`` points (east, north, up), metres.
        position_m: the camera's position, metres.
        axes: unit vectors (right, up, forward) of the image; ``right`` and ``up`` are square to
            ``forward``, or (a level camera) lie in the ground plane.
        altitude_m, gsd_m: the camera's altitude and pixel size at that distance, metres.
        rows, cols: image size in pixels.

    Returns:
        ``(..., 2)`` image points ``(u, v)`` in pixels (u across from the left edge, v down
        from the top) and the depths along ``forward`` in metres. Points behind the camera (for a
        level one, at or above its height) are NaN.
    """
    right, up, forward = axes
    relative = np.asarray(points_m, dtype=np.float64) - position_m
    depth = relative @ forward
    along = depth
    if max(abs(right @ forward), abs(up @ forward)) > _SQUARE:  # a level camera's axes
        # the dual basis: its dot products give the coefficients in (right, up, forward)
        right, up, plane = np.linalg.inv(np.column_stack(axes))
        along = relative @ plane
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(along > 0, altitude_m / along, np.nan) / gsd_m
        u = cols / 2 + (relative @ right) * scale
        v = rows / 2 - (relative @ up) * scale
    return np.stack([u, v], axis=-1), depth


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
        level: the image plane is parallel to the ground (perspective only); ``right`` and
            ``up`` are then level, not square to ``forward``.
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
    level: bool = False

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
        if self.level and self.projection != "perspective":
            raise RenderError("a level camera is a perspective camera")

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
        if self.level:
            sin, cos = (
                math.sin(math.radians(self.heading_deg)),
                math.cos(math.radians(self.heading_deg)),
            )
            return np.array([cos, -sin, 0.0]), np.array([sin, cos, 0.0]), forward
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

    def project(self, points_m: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Image points and depths of ``points_m`` (:func:`project_points`). For a
        perspective camera only.

        Raises:
            RenderError: the camera is orthographic.
        """
        if self.projection != "perspective":
            raise RenderError("project is for perspective cameras")
        return project_points(
            points_m,
            self.position_m,
            self.axes,
            self.altitude_m,
            self.gsd_m,
            self.rows,
            self.cols,
        )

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
