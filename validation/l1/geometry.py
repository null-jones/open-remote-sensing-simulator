"""Cameras, convex polygons and scene documents turned into polygons.

Frame: x east, y north, z up, metres. An image has rows counted downwards and columns
counted to the right; pixel ``(r, c)`` covers ``r <= v <= r + 1``, ``c <= u <= c + 1`` in
continuous image coordinates ``(u, v)``. Straight lines in space are straight lines in the
image for both projections, so area fractions can be computed exactly by clipping polygons
in image coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.scene.spec import Box, Plane, SceneSpec, Transform

FloatArray = NDArray[np.float64]

Z_UP: FloatArray = np.array([0.0, 0.0, 1.0])


def direction(zenith_deg: float, azimuth_deg: float) -> FloatArray:
    """Unit vector towards ``(zenith, azimuth)``; azimuth is clockwise from north."""
    zenith_rad, azimuth_rad = math.radians(zenith_deg), math.radians(azimuth_deg)
    return np.array(
        [
            math.sin(zenith_rad) * math.sin(azimuth_rad),
            math.sin(zenith_rad) * math.cos(azimuth_rad),
            math.cos(zenith_rad),
        ]
    )


@dataclass(frozen=True)
class View:
    """The camera of a validation case.

    The boresight passes through ``target_m``. The camera is at height ``altitude_m`` above
    the target, in the direction ``(view_zenith_deg, view_azimuth_deg)`` from it, which is the
    platform block of a sensor document. ``nadir_gsd_m`` is altitude x pixel pitch / focal
    length, as in ``docs/guides/specs.md``.

    Orientation: the top of the image (decreasing row) points towards the azimuth
    ``heading_deg``, as nearly as the boresight allows, and the image is what an observer at
    the camera sees (not mirrored). With heading 0 at nadir, row 0 is the north edge and
    column 0 the west edge. **The sensor document does not define this yet**; the validation
    cases fix it here.

    ``projection="orthographic"`` uses parallel rays with pixels of ``nadir_gsd_m``
    perpendicular to the boresight.
    """

    rows: int
    columns: int
    nadir_gsd_m: float
    altitude_m: float = 500.0
    view_zenith_deg: float = 0.0
    view_azimuth_deg: float = 0.0
    heading_deg: float = 0.0
    target_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    projection: Literal["perspective", "orthographic"] = "perspective"

    def orthographic(self) -> View:
        """The same view with parallel rays."""
        return replace(self, projection="orthographic")

    @property
    def to_sensor(self) -> FloatArray:
        """Unit vector from the target to the camera."""
        return direction(self.view_zenith_deg, self.view_azimuth_deg)

    @property
    def position_m(self) -> FloatArray:
        """Camera position."""
        range_m = self.altitude_m / math.cos(math.radians(self.view_zenith_deg))
        return np.asarray(self.target_m + range_m * self.to_sensor, dtype=np.float64)

    @property
    def axes(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Unit vectors (right, up, forward) of the image; right = forward x up."""
        forward = -self.to_sensor
        heading = direction(90.0, self.heading_deg)
        up = heading - (heading @ forward) * forward
        up = up / np.linalg.norm(up)
        return np.cross(forward, up), up, forward

    @property
    def pixel_area_m2(self) -> float:
        """Area of a pixel at the target, perpendicular to the boresight."""
        if self.projection == "orthographic":
            return self.nadir_gsd_m**2
        return (self.nadir_gsd_m / math.cos(math.radians(self.view_zenith_deg))) ** 2

    def rays(self, u: ArrayLike, v: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Origins and unit directions of the rays through image points ``(u, v)``."""
        right, up, forward = self.axes
        x = (np.asarray(u, dtype=np.float64) - self.columns / 2)[..., None] * self.nadir_gsd_m
        y = (self.rows / 2 - np.asarray(v, dtype=np.float64))[..., None] * self.nadir_gsd_m
        offset = x * right + y * up
        if self.projection == "orthographic":
            return self.position_m + offset, np.broadcast_to(forward, offset.shape).copy()
        directions = forward * self.altitude_m + offset
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        return np.broadcast_to(self.position_m, offset.shape).copy(), directions

    def project(self, points_m: ArrayLike) -> FloatArray:
        """Image coordinates ``(u, v)`` of points in front of the camera."""
        right, up, forward = self.axes
        relative = np.asarray(points_m, dtype=np.float64) - self.position_m
        x, y = relative @ right, relative @ up
        if self.projection == "perspective":
            depth = relative @ forward
            if np.any(depth <= 0):
                raise ValueError("a point is behind the camera")
            x, y = x * self.altitude_m / depth, y * self.altitude_m / depth
        return np.stack(
            [self.columns / 2 + x / self.nadir_gsd_m, self.rows / 2 - y / self.nadir_gsd_m],
            axis=-1,
        )

    def to_plane(self, uv: ArrayLike, point_m: ArrayLike, normal: ArrayLike) -> FloatArray:
        """Where the rays through image points ``uv`` meet a plane."""
        image = np.asarray(uv, dtype=np.float64)
        origins, directions = self.rays(image[..., 0], image[..., 1])
        n = np.asarray(normal, dtype=np.float64)
        distance = ((np.asarray(point_m) - origins) @ n) / (directions @ n)
        return np.asarray(origins + distance[..., None] * directions, dtype=np.float64)


# --------------------------------------------------------------------------- convex polygons


def polygon_area(polygon: FloatArray) -> float:
    """Signed area of a plane polygon ``(n, 2)`` (shoelace formula)."""
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0] - polygon[0, 0], polygon[:, 1] - polygon[0, 1]
    return 0.5 * float(x[:-1] @ y[1:] - x[1:] @ y[:-1])  # the closing term is zero


def clip_halfspace(polygon: FloatArray, normal: ArrayLike, offset: float) -> FloatArray:
    """The part of a convex polygon where ``point . normal >= offset`` (2-D or 3-D points)."""
    if len(polygon) == 0:
        return polygon
    signed = polygon @ np.asarray(normal, dtype=np.float64) - offset
    kept: list[FloatArray] = []
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        if signed[i] >= 0:
            kept.append(polygon[i])
        if (signed[i] > 0 > signed[j]) or (signed[i] < 0 < signed[j]):
            t = signed[i] / (signed[i] - signed[j])
            kept.append(polygon[i] + t * (polygon[j] - polygon[i]))
    return np.array(kept) if len(kept) >= 3 else np.empty((0, polygon.shape[1]))


def _edges(clip: FloatArray) -> list[tuple[FloatArray, float]]:
    """Inward half-planes ``(normal, offset)`` of a convex 2-D polygon of either winding."""
    sign = 1.0 if polygon_area(clip) > 0 else -1.0
    halves = []
    for a, b in zip(clip, np.roll(clip, -1, axis=0), strict=True):
        edge = b - a
        if edge @ edge > 0:
            normal = sign * np.array([-edge[1], edge[0]])
            halves.append((normal, float(normal @ a)))
    return halves


def intersect(polygon: FloatArray, clip: FloatArray) -> FloatArray:
    """Intersection of two convex 2-D polygons."""
    for normal, offset in _edges(clip):
        polygon = clip_halfspace(polygon, normal, offset)
        if len(polygon) == 0:
            break
    return polygon


def subtract(polygon: FloatArray, clip: FloatArray) -> list[FloatArray]:
    """A convex polygon minus a convex polygon, as disjoint convex pieces."""
    pieces: list[FloatArray] = []
    for normal, offset in _edges(clip):
        outside = clip_halfspace(polygon, -normal, -offset)
        if abs(polygon_area(outside)) > 0:
            pieces.append(outside)
        polygon = clip_halfspace(polygon, normal, offset)
        if len(polygon) == 0:
            break
    return pieces


def subtract_all(pieces: list[FloatArray], clips: list[FloatArray]) -> list[FloatArray]:
    """Convex pieces minus every clip polygon."""
    for clip in clips:
        pieces = [rest for piece in pieces for rest in subtract(piece, clip)]
    return pieces


def convex_hull(points: FloatArray) -> FloatArray:
    """Convex hull of 2-D points, counter-clockwise (monotone chain)."""
    ordered = sorted({(float(x), float(y)) for x, y in points})

    def half(sequence: list[tuple[float, float]]) -> list[tuple[float, float]]:
        chain: list[tuple[float, float]] = []
        for p in sequence:
            while len(chain) >= 2:
                (ax, ay), (bx, by) = chain[-2], chain[-1]
                if (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) > 0:
                    break
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return np.array(half(ordered) + half(ordered[::-1]))


# --------------------------------------------------------------------------- scene documents


@dataclass(frozen=True)
class Face:
    """A flat convex face: vertices ``(n, 3)`` counter-clockwise seen from outside."""

    vertices_m: FloatArray
    material: str

    @property
    def normal(self) -> FloatArray:
        """Outward unit normal."""
        v = self.vertices_m
        n = np.cross(v[1] - v[0], v[2] - v[0])
        return np.asarray(n / np.linalg.norm(n), dtype=np.float64)


def rotation_matrix(rotation_deg: tuple[float, float, float]) -> FloatArray:
    """``Rz Ry Rx``: rotations about the fixed axes x, then y, then z, counter-clockwise."""
    (cx, sx), (cy, sy), (cz, sz) = (
        (math.cos(math.radians(a)), math.sin(math.radians(a))) for a in rotation_deg
    )
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return np.asarray(rz @ ry @ rx, dtype=np.float64)


def place(points: ArrayLike, transform: Transform) -> FloatArray:
    """Scale, rotate, then translate points."""
    scaled = np.asarray(points, dtype=np.float64) * np.asarray(transform.scale)
    turned = scaled @ rotation_matrix(transform.rotation_deg).T
    return np.asarray(turned + np.asarray(transform.translation_m), dtype=np.float64)


_UNIT_SQUARE = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]])


def _box_faces(size_m: tuple[float, float, float]) -> list[FloatArray]:
    faces = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            b, c = (axis + 1) % 3, (axis + 2) % 3
            corners = np.empty((4, 3))
            corners[:, axis] = sign / 2
            corners[:, b] = _UNIT_SQUARE[:, 0]
            corners[:, c] = _UNIT_SQUARE[:, 1]
            faces.append((corners if sign > 0 else corners[::-1]) * np.asarray(size_m))
    return faces


def object_faces(scene: SceneSpec, object_id: str) -> list[Face]:
    """The faces of a box or a plane (one face, its +z side) in scene coordinates."""
    item = scene.objects[object_id]
    if isinstance(item.geometry, Box):
        local = _box_faces(item.geometry.size_m)
    elif isinstance(item.geometry, Plane):
        local = [_UNIT_SQUARE * np.array([*item.geometry.size_m, 1.0])]
    else:
        raise TypeError(f"{object_id}: only boxes and planes have flat faces")
    return [Face(place(corners, item.transform), item.material) for corners in local]
