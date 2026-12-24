"""Where each pixel looks from: angles, range and pixel size on a spherical Earth, and the view
directions a frame needs tables for (ADR-0005).

The scene is flat. For the camera's geometry the Earth is the sphere that the scene's plane
touches at the camera's target. Seen from a
camera far away the ground falls away from that plane, so these functions meet each ray with the
sphere of radius :data:`EARTH_RADIUS_M` plus the pixel's height, and measure angles from the
vertical at the point met. Directions are (east, north, up) as everywhere; azimuths are
clockwise from north, from the ground *towards* the camera or the sun. North is the scene's
grid north (+y), which differs from true north by about ``x tan(latitude) / R`` radians, ``x``
metres east of the scene's origin. What a pixel sees is taken at the mean height of what it
sees: where it sees surfaces at different heights the point lies between them, and it varies
with the sampling.

The sphere's radius is the mean radius ``R1`` of the WGS 84 / GRS 80 ellipsoid (H. Moritz,
"Geodetic Reference System 1980", Journal of Geodesy 74, 128, 2000); the ellipsoid's radii of
curvature differ from it by at most 0.6 %, which changes these figures by far less. Refraction is
not modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere.views import ViewNode, view_stencil
from orss.errors import OutsideAnalyticValidityError

if TYPE_CHECKING:
    from orss.render.camera import Camera

__all__ = [
    "CONTROL_SPACING_DEG",
    "EARTH_RADIUS_M",
    "PixelGeometry",
    "control_directions",
    "control_points",
    "frame_span_deg",
    "frame_view_nodes",
    "off_nadir_deg",
    "one_view_suffices",
    "pixel_geometry",
    "slant_range_m",
    "sun_zenith_span_deg",
]

FloatArray = NDArray[np.float64]

EARTH_RADIUS_M = 6_371_008.8
"""Mean radius of the Earth, metres."""
CONTROL_SPACING_DEG = 1.0
"""Most that neighbouring control points of a frame's tables differ in view direction, degrees.
Blending tables bilinearly in such a cell differs from interpolating them at the same direction by
at most 0.12 % to view zenith 70 (0.47 % at 2 degrees; ``docs/science/physics/atmosphere.md``)."""
#: The spherical range is used where the flat one is longer by more than this fraction.
_FLAT_EXCESS = 1e-3


def slant_range_m(altitude_m: float, view_zenith_deg: float) -> float:
    """Distance from the target to a camera ``altitude_m`` above the ground, in the direction at
    ``view_zenith_deg`` from the target's vertical.

    ``d = sqrt((R cos z)^2 + h^2 + 2 R h) - R cos z``, with ``R`` :data:`EARTH_RADIUS_M`. Where
    the flat ``h / cos z`` is within 0.1 % of it, the flat value is returned, unchanged from a
    plane Earth: aircraft, except at steep views (10 km beyond about 49 degrees, 3 km beyond
    about 65).

    Args:
        altitude_m: height of the camera above the ground, > 0.
        view_zenith_deg: in [0, 90).
    """
    cos_z = math.cos(math.radians(view_zenith_deg))
    flat = altitude_m / cos_z
    beyond = altitude_m * (altitude_m + 2.0 * EARTH_RADIUS_M)
    # the same as the formula above, without the difference of two large numbers
    sphere = beyond / (math.sqrt((EARTH_RADIUS_M * cos_z) ** 2 + beyond) + EARTH_RADIUS_M * cos_z)
    return sphere if flat > sphere * (1.0 + _FLAT_EXCESS) else flat


def off_nadir_deg(altitude_m: float, view_zenith_deg: float) -> float:
    """The angle at the camera between its own nadir and the target seen at
    ``view_zenith_deg`` from the ground: ``asin(R sin z / (R + h))``, degrees."""
    ratio = EARTH_RADIUS_M / (EARTH_RADIUS_M + altitude_m)
    return math.degrees(math.asin(ratio * math.sin(math.radians(view_zenith_deg))))


@dataclass(frozen=True)
class _Seen:
    """Where rays meet the ground, and the camera as seen from there."""

    point_m: FloatArray  # (..., 3); NaN where the ray misses the Earth
    range_m: FloatArray
    up: FloatArray  # (..., 3), the local vertical and the horizontal axes
    east: FloatArray
    north: FloatArray
    to_camera: FloatArray  # (..., 3), unit


def _meet(camera: Camera, u: ArrayLike, v: ArrayLike, height_m: ArrayLike) -> _Seen:
    """Rays through the image points, met with the sphere at ``height_m`` above z = 0."""
    origin, direction = camera.rays(np.asarray(u, np.float64), np.asarray(v, np.float64))
    centre = np.array([camera.target_m[0], camera.target_m[1], -EARTH_RADIUS_M])
    height = np.broadcast_to(np.asarray(height_m, np.float64), origin.shape[:-1])
    radius = EARTH_RADIUS_M + height
    out = origin - centre
    # |origin - centre|^2 - radius^2, factored so that nothing large cancels
    excess = (
        out[..., 0] ** 2 + out[..., 1] ** 2 + (origin[..., 2] - height) * (out[..., 2] + radius)
    )
    along = np.sum(out * direction, axis=-1)
    with np.errstate(invalid="ignore"):
        root = np.sqrt(along**2 - excess)
        distance = np.where(along < 0.0, excess / (root - along), np.nan)
    point = origin + distance[..., None] * direction
    up = point - centre
    up /= np.linalg.norm(up, axis=-1, keepdims=True)
    east = np.cross(np.array([0.0, 1.0, 0.0]), up)
    east /= np.linalg.norm(east, axis=-1, keepdims=True)
    return _Seen(point, distance, up, east, np.cross(up, east), -direction)


def _zenith_azimuth(seen: _Seen, towards: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Zenith angle and azimuth, degrees, of unit vectors in the local frames; azimuth 0 where
    the direction is vertical."""
    up = np.sum(towards * seen.up, axis=-1)
    east = np.sum(towards * seen.east, axis=-1)
    north = np.sum(towards * seen.north, axis=-1)
    level = np.hypot(east, north)
    zenith = np.degrees(np.arctan2(level, up))
    azimuth = np.degrees(np.arctan2(east, north)) % 360.0
    azimuth = np.where((level < 1e-9) | (azimuth >= 360.0), 0.0, azimuth)
    return zenith, np.where(np.isnan(zenith), np.nan, azimuth)


def _sun(camera: Camera, seen: _Seen, zenith_deg: float, azimuth_deg: float) -> FloatArray:
    """The one direction towards the sun, given at the scene's origin, in the coordinates of the
    scene: the origin's vertical leans from that of the camera's target by the distance between
    them over the Earth's radius."""
    z, a = math.radians(zenith_deg), math.radians(azimuth_deg)
    sun = np.array([math.sin(z) * math.sin(a), math.sin(z) * math.cos(a), math.cos(z)])
    x, y = camera.target_m[0], camera.target_m[1]
    away = math.hypot(x, y)
    if away > 0.0:
        lean = away / EARTH_RADIUS_M
        towards = np.array([-x / away, -y / away, 0.0])  # from the target to the origin
        axis = np.cross(np.array([0.0, 0.0, 1.0]), towards)
        sun = (
            sun * math.cos(lean)
            + np.cross(axis, sun) * math.sin(lean)
            + axis * float(axis @ sun) * (1.0 - math.cos(lean))
        )
    return np.asarray(np.broadcast_to(sun, seen.up.shape), dtype=np.float64)


@dataclass(frozen=True)
class PixelGeometry:
    """Each array ``(rows, columns)``; NaN where the pixel's ray misses the Earth.

    Attributes:
        view_zenith_deg, view_azimuth_deg: towards the camera, at the ground the pixel centre
            sees.
        sun_zenith_deg, sun_azimuth_deg: towards the one sun of the image, seen from the same
            point (the sun's light is parallel, the vertical is not).
        slant_range_m: from the camera to that point.
        gsd_across_m, gsd_along_m: distance on the ground between the left and right edges, and
            between the top and bottom edges, of the pixel.
    """

    view_zenith_deg: FloatArray
    view_azimuth_deg: FloatArray
    sun_zenith_deg: FloatArray
    sun_azimuth_deg: FloatArray
    slant_range_m: FloatArray
    gsd_across_m: FloatArray
    gsd_along_m: FloatArray


def pixel_geometry(
    camera: Camera,
    rows: slice,
    height_m: ArrayLike,
    sun_zenith_deg: float,
    sun_azimuth_deg: float,
    *,
    columns: slice = slice(None),
) -> PixelGeometry:
    """The geometry of the pixels of some rows (and columns) of the image.

    Args:
        camera: the camera that rendered; with terrain, ``camera.on_terrain(terrain)``.
        rows: which rows (a strip), ``slice(start, stop)``.
        columns: which columns; all of them by default.
        height_m: height above the plane z = 0 of what each pixel sees, metres, ``(rows,
            columns)`` of the strip or one number.
        sun_zenith_deg, sun_azimuth_deg: the sun at the scene's origin, degrees.
    """
    v, u = np.meshgrid(
        np.arange(camera.rows)[rows] + 0.5,
        np.arange(camera.cols)[columns] + 0.5,
        indexing="ij",
    )
    seen = _meet(camera, u, v, height_m)
    view_zenith, view_azimuth = _zenith_azimuth(seen, seen.to_camera)
    sun_zenith, sun_azimuth = _zenith_azimuth(
        seen, _sun(camera, seen, sun_zenith_deg, sun_azimuth_deg)
    )

    def apart(du: float, dv: float) -> FloatArray:
        one = _meet(camera, u - du, v - dv, height_m).point_m
        two = _meet(camera, u + du, v + dv, height_m).point_m
        return np.asarray(np.linalg.norm(two - one, axis=-1), dtype=np.float64)

    return PixelGeometry(
        view_zenith,
        view_azimuth,
        sun_zenith,
        sun_azimuth,
        seen.range_m,
        apart(0.5, 0.0),
        apart(0.0, 0.5),
    )


def _apart_deg(camera: Camera, u: FloatArray, v: FloatArray) -> tuple[float, float]:
    """The largest angle between the view directions, each in its own local frame, of
    neighbouring points of a grid: along ``u`` and along ``v``, degrees."""
    grid_v, grid_u = np.meshgrid(v, u, indexing="ij")
    seen = _meet(camera, grid_u, grid_v, camera.target_m[2])
    local = np.stack(
        [np.sum(seen.to_camera * axis, axis=-1) for axis in (seen.east, seen.north, seen.up)], -1
    )
    if not np.isfinite(local).all():
        raise OutsideAnalyticValidityError(
            "part of the frame misses the Earth; reduce the view zenith angle or the field of view"
        )

    def most(one: FloatArray, two: FloatArray) -> float:
        across = np.linalg.norm(np.cross(one, two), axis=-1)
        angle = np.arctan2(across, np.sum(one * two, axis=-1))
        return float(np.degrees(angle.max(initial=0.0)))

    return most(local[:, 1:], local[:, :-1]), most(local[1:], local[:-1])


def control_points(
    camera: Camera, spacing_deg: float = CONTROL_SPACING_DEG
) -> tuple[FloatArray, FloatArray]:
    """Image coordinates ``u`` and ``v`` of the lines of a frame's control grid: from edge to
    edge, evenly, with neighbouring points at most ``spacing_deg`` apart in view direction as
    seen from the ground, each from its own vertical. From orbit that angle changes several
    times faster than the angle at the camera. Where it would take as many cells as there are
    pixels, the lines are the pixel centres, and nothing is blended.

    Raises:
        OutsideAnalyticValidityError: part of the frame misses the Earth.
    """
    pixels = (camera.cols, camera.rows)
    angle_rad = camera.gsd_m / camera.altitude_m
    cells = [max(1, math.ceil(n * angle_rad / math.radians(spacing_deg) - 1e-9)) for n in pixels]

    def lines(n: int, count: int) -> FloatArray:
        if count >= n > 1:
            return np.asarray(np.arange(n) + 0.5, dtype=np.float64)
        return np.asarray(np.linspace(0.0, n, count + 1), dtype=np.float64)

    while True:
        u, v = (lines(n, count) for n, count in zip(pixels, cells, strict=True))
        apart = _apart_deg(camera, u, v)
        more = [
            count < n and most > spacing_deg * (1.0 + 1e-9)
            for count, n, most in zip(cells, pixels, apart, strict=True)
        ]
        if not any(more):
            return u, v
        cells = [
            min(n, math.ceil(count * most / spacing_deg * 1.02)) if grow else count
            for count, n, most, grow in zip(cells, pixels, apart, more, strict=True)
        ]


def control_directions(
    camera: Camera,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The control grid of :func:`control_points` and the view from each of its points, seen
    from the ground at the target's height: ``u``, ``v``, and zenith and azimuth ``(len(v),
    len(u))``, degrees."""
    u, v = control_points(camera)
    grid_v, grid_u = np.meshgrid(v, u, indexing="ij")
    seen = _meet(camera, grid_u, grid_v, camera.target_m[2])
    zenith, azimuth = _zenith_azimuth(seen, seen.to_camera)
    return u, v, zenith, azimuth


def frame_span_deg(camera: Camera) -> tuple[float, float]:
    """The largest angle between the view direction of any pixel and that of the image centre,
    and the view zenith at the centre, degrees, at the height of the target."""
    cols, rows = camera.cols, camera.rows
    u = np.array([cols / 2, 0, cols / 2, cols, 0, cols, 0, cols / 2, cols])
    v = np.array([rows / 2, 0, 0, 0, rows / 2, rows / 2, rows, rows, rows])
    seen = _meet(camera, u, v, camera.target_m[2])
    local = np.stack(
        [np.sum(seen.to_camera * axis, axis=-1) for axis in (seen.east, seen.north, seen.up)], -1
    )
    across = np.linalg.norm(np.cross(local[1:], local[0]), axis=-1)
    delta = np.degrees(np.arctan2(across, local[1:] @ local[0]))
    centre = math.degrees(math.atan2(math.hypot(local[0, 0], local[0, 1]), local[0, 2]))
    return float(np.max(delta)), centre


def one_view_suffices(span_deg: float, centre_zenith_deg: float) -> bool:
    """ADR-0005, decision 1: one set of tables, at the centre's view, for the whole frame if
    ``span * (1 + 3 tan(centre zenith)) <= 1`` (degrees)."""
    return span_deg * (1.0 + 3.0 * math.tan(math.radians(centre_zenith_deg))) <= 1.0


def sun_zenith_span_deg(camera: Camera, sun_zenith_deg: float, sun_azimuth_deg: float) -> float:
    """How much the sun's zenith angle differs over the image, degrees: the largest less the
    smallest of its values at a grid of 9 x 9 points from edge to edge, each from that point's
    own vertical."""
    v, u = np.meshgrid(
        np.linspace(0.0, camera.rows, 9), np.linspace(0.0, camera.cols, 9), indexing="ij"
    )
    seen = _meet(camera, u, v, camera.target_m[2])
    zenith, _ = _zenith_azimuth(seen, _sun(camera, seen, sun_zenith_deg, sun_azimuth_deg))
    return float(np.nanmax(zenith) - np.nanmin(zenith))


def frame_view_nodes(camera: Camera, solar_azimuth_deg: float) -> tuple[ViewNode, ...]:
    """The nodes of the view lattice that the control points of a frame are interpolated from,
    in lattice order. Only these need tables, and they cover the cells the frame's directions
    fall in and one ring around them.

    Raises:
        OutsideAnalyticValidityError: a control point is seen at more than 70 degrees.
    """
    _, _, zenith, azimuth = control_directions(camera)
    nodes: set[ViewNode] = set()
    for z, a in zip(zenith.ravel(), azimuth.ravel(), strict=True):
        nodes.update(node for node, _ in view_stencil(float(z), float(a) - solar_azimuth_deg))
    return tuple(sorted(nodes))
