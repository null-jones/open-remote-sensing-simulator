"""Where a run's image is on the map.

For a scene with an ``origin``, the image gets a coordinate reference system and a pixel
transform (:mod:`orss.geo.mapgrid`): of the scene's own frame, or of ``acquisition.map_grid``.
The transform is exact for a camera straight down on the flat plane it looks at, and for a map
grid at any tilt (the camera's image plane is then level). It is left out, with the reason, where
the ground of some pixel would be more than :data:`MAX_DISPLACEMENT_PX` from where the transform
puts it: a tilted view off a grid, or terrain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.geo.frames import LocalFrame
from orss.geo.mapgrid import MapCrs, Transform, from_frame
from orss.render.camera import Camera as RenderCamera
from orss.services.geometry.camera import Camera
from orss.services.run.plan import RunPlan
from orss.services.run.renderer import render_camera

__all__ = ["MAX_DISPLACEMENT_PX", "MapPosition", "map_position"]

MAX_DISPLACEMENT_PX = 0.5
"""Farthest, in pixels, the ground may be from where a written transform puts it because of the
camera (tilt, perspective) and the relief of terrain. Raised things above the ground are not
counted: they lean, as in any image that is not orthorectified."""

PROJECTION_WARNING_PX = 0.5
"""Above this the mismatch of the scene's frame and the map grid is said as a warning."""

#: points along each side of the image at which the camera's ground is looked at
_SAMPLES = 9

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MapPosition:
    """The georeference of a run's product and what to say of it."""

    #: stored in the product and in ``summary.json``
    record: dict[str, Any]
    #: one line for the terminal
    text: str
    #: what a user has to be told (no transform, or a poor fit to the grid), else None
    warning: str | None = None


def map_position(plan: RunPlan) -> MapPosition | None:
    """The image's place on the map; None for a scene without ``origin``, on flat ground.

    Over terrain the record also holds what it did before (the camera and the ground at the
    corners), under the same keys.
    """
    origin = plan.bundle.scene.origin
    if origin is None:  # a terrain scene always has one
        return None
    terrain = None if plan.ground is None else plan.ground.georeference(plan.camera)
    frame = LocalFrame(origin.latitude_deg, origin.longitude_deg)
    camera = render_camera(plan.camera)
    rows, columns = camera.rows, camera.cols
    u, v = np.meshgrid(np.linspace(0, columns, _SAMPLES), np.linspace(0, rows, _SAMPLES))
    ground = _on_plane(camera, u, v)

    grid = plan.bundle.acquisition.map_grid
    heading = math.radians(camera.heading_deg)
    tx, ty, _ = camera.target_m
    if grid is None:
        crs = MapCrs.local(frame)
        pixel_m = local_pixel_m = camera.gsd_m
        cos, sin = math.cos(heading), math.sin(heading)
        transform: Transform = (
            tx - pixel_m * (columns * cos - rows * sin) / 2,
            pixel_m * cos,
            -pixel_m * sin,
            ty + pixel_m * (columns * sin + rows * cos) / 2,
            -pixel_m * sin,
            -pixel_m * cos,
        )
    else:
        crs = MapCrs.utm(grid.crs)
        full = Camera.of(plan.bundle.sensor, plan.bundle.acquisition)
        coarser = camera.gsd_m / full.nadir_gsd_m  # a preview: fewer, larger pixels
        pixel_m = grid.pixel_size_m * coarser
        assert plan.bundle.acquisition.grid_pixel_m is not None  # noqa: S101 - set with map_grid
        local_pixel_m = plan.bundle.acquisition.grid_pixel_m * coarser
        east = grid.upper_left_easting_m + grid.columns * grid.pixel_size_m / 2
        north = grid.upper_left_northing_m - grid.rows * grid.pixel_size_m / 2
        assert plan.bundle.acquisition.grid_azimuth_deg is not None  # noqa: S101 - set with it
        heading = math.radians(plan.bundle.acquisition.grid_azimuth_deg)
        transform = (
            east - columns * pixel_m / 2,
            pixel_m,
            0.0,
            north + rows * pixel_m / 2,
            0.0,
            -pixel_m,
        )

    # where the ground would be if the camera were straight down and parallel
    x = (u - columns / 2) * local_pixel_m
    y = (rows / 2 - v) * local_pixel_m
    ideal = np.stack(
        [
            tx + x * math.cos(heading) + y * math.sin(heading),
            ty - x * math.sin(heading) + y * math.cos(heading),
        ],
        axis=-1,
    )
    camera_m = float(np.hypot(*np.moveaxis(ground - ideal, -1, 0)).max())
    relief_m = _relief_shift_m(plan, camera, local_pixel_m)
    projection_m = 0.0
    if grid is not None:
        east_at, north_at = from_frame(frame, crs, ideal[..., 0], ideal[..., 1])
        x0, a, _, y0, _, e = transform
        projection_m = float(np.hypot(east_at - (x0 + a * u), north_at - (y0 + e * v)).max())

    record: dict[str, Any] = dict(terrain) if terrain is not None else {}
    record.setdefault("type", "frame_camera_over_flat_ground")
    record.setdefault("orthorectified", False)
    record["origin"] = {
        "latitude_deg": origin.latitude_deg,
        "longitude_deg": origin.longitude_deg,
        "height_m": origin.height_m,
    }
    record.setdefault("corner_order", "top-left, top-right, bottom-right, bottom-left")
    if terrain is None:
        corners = _on_plane(
            camera, np.array([0, columns, columns, 0.0]), np.array([0, 0, rows, 1.0 * rows])
        )
        latitude, longitude = frame.from_local(corners[:, 0], corners[:, 1])
        record["footprint_latitude_longitude_deg"] = [
            [round(float(a), 8), round(float(b), 8)]
            for a, b in zip(latitude, longitude, strict=True)
        ]
    error = {
        "camera_and_relief": _round_up(camera_m + relief_m),
        "projection": _round_up(projection_m),
    }
    shift_px = (camera_m + relief_m) / local_pixel_m
    projection_px = projection_m / pixel_m
    reason = None
    if shift_px > MAX_DISPLACEMENT_PX:
        cause = (
            "the terrain's relief"
            if relief_m > camera_m
            else "the camera is tilted, so its pixels do not fall on a regular grid"
        )
        reason = (
            f"No map transform is written: {cause} (the ground of a pixel can be "
            f"{shift_px:.1f} pixels from where a plain transform would put it; at most "
            f"{MAX_DISPLACEMENT_PX:g}). The corners of the image are given instead."
        )
    record["map"] = {
        "crs": crs.record(),
        "transform": None if reason else [float(v) for v in transform],
        "reason": reason,
        "pixel": "area: (column 0, row 0) is the outer corner of the upper-left pixel; its "
        "centre is (0.5, 0.5)",
        "error_m": error,
        "surface": "the flat ground the camera looks at; things raised above it lean away from "
        "the image centre (not orthorectified)",
    }
    if reason:
        return MapPosition(record, "no map transform (see the notes), corners only", reason)
    centre = frame.from_local(tx, ty)
    text = (
        f"image centre {_degrees(float(centre[0]), 'N', 'S')} "
        f"{_degrees(float(centre[1]), 'E', 'W')}; {pixel_m:.4g} m pixels in "
        + (crs.name if crs.epsg is None else f"EPSG:{crs.epsg}")
        + f", upper left corner {transform[0]:.2f} E {transform[3]:.2f} N"
    )
    warning = None
    if projection_px > PROJECTION_WARNING_PX:
        warning = (
            f"The flat scene frame and the map grid differ by up to {projection_m:.2f} m "
            f"({projection_px:.1f} pixels) across this image; use smaller tiles for a closer fit."
        )
    return MapPosition(record, text, warning)


def _on_plane(camera: RenderCamera, u: FloatArray, v: FloatArray) -> FloatArray:
    """``(..., 2)``: where the rays through ``(u, v)`` meet the plane of the target."""
    origin, direction = camera.rays(u, v)
    reach = (camera.target_m[2] - origin[..., 2]) / direction[..., 2]
    out: FloatArray = (origin + reach[..., None] * direction)[..., :2]
    return out


def _relief_shift_m(plan: RunPlan, camera: RenderCamera, pixel_m: float) -> float:
    """How far the relief of terrain can move a pixel's ground, metres."""
    if plan.ground is None:
        return 0.0
    relief = plan.ground.relief_m
    half_diagonal = pixel_m * math.hypot(camera.rows, camera.cols) / 2
    above = max(camera.altitude_m - relief, 1e-6)
    return relief * (math.tan(math.radians(camera.view_zenith_deg)) + half_diagonal / above)


def _round_up(value_m: float) -> float:
    return math.ceil(value_m * 1000.0 - 1e-6) / 1000.0


def _degrees(value: float, positive: str, negative: str) -> str:
    return f"{abs(value):.5f} {positive if value >= 0 else negative}"
