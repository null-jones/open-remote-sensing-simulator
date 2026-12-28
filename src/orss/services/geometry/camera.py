"""The camera of a run: where it is, what it sees and how big its pixels are on the ground.

The conventions are the ones the renderer is tested against (``validation/l1/geometry.py``,
``View``). The heading is the run's ``acquisition.image_top_azimuth_deg``:

* The camera is at height ``altitude_m`` above the ground plane, in the direction
  ``(view_zenith_deg, view_azimuth_deg)`` from the target point on the ground.
* The top of the image points towards ``image_top_azimuth_deg`` (clockwise from north, 0 by
  default), as nearly as the line of sight allows, and the image is not mirrored
  (right = forward x up).
* The image plane is at distance ``altitude_m`` along the boresight, with square pixels of
  ``nadir_gsd_m``: the GSD at nadir is altitude x pixel pitch / focal length.
* A tilted view onto a map grid has a ``level`` camera (:mod:`orss.render.camera`): the image
  plane is parallel to the ground, so that each pixel's ground cell at the target's height is its
  grid cell exactly. A square-to-the-boresight plane cannot do that: its cells are longer by
  ``1 / cos(view_zenith_deg)`` one way than the other, whatever single pixel size it is given.
  Raised things still lean.
* Pixel ``(row, column)`` covers ``row <= v <= row + 1``, ``column <= u <= column + 1``.

Flat ground, as in ``docs/guides/specs.md``; the camera's distance is that of a spherical Earth
where
it differs (:func:`orss.render.view_geometry.slant_range_m`).
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.geo import TerrainSurface
from orss.instrument.spec.models import FramingCamera, SensorSpec
from orss.render.camera import project_points
from orss.render.view_geometry import slant_range_m
from orss.scene.terrain import first_hit
from orss.services.specs.acquisition import EffectiveAcquisition

__all__ = ["Camera", "azimuth_deg", "direction"]

FloatArray = NDArray[np.float64]

#: A ray this close to horizontal (or above it) is taken not to reach the ground.
_HORIZON_Z = -1e-6


def direction(zenith_deg: float, azimuth_of_deg: float) -> FloatArray:
    """Unit vector ``[east, north, up]`` towards a zenith angle and a clockwise azimuth."""
    zenith_rad, azimuth_rad = math.radians(zenith_deg), math.radians(azimuth_of_deg)
    return np.array(
        [
            math.sin(zenith_rad) * math.sin(azimuth_rad),
            math.sin(zenith_rad) * math.cos(azimuth_rad),
            math.cos(zenith_rad),
        ]
    )


def azimuth_deg(east: float, north: float) -> float:
    """Azimuth of a horizontal vector, degrees clockwise from north in [0, 360)."""
    return math.degrees(math.atan2(east, north)) % 360.0


@dataclass(frozen=True)
class Camera:
    """A perspective (frame) camera above flat ground.

    Lengths are metres, angles degrees. ``target_m`` is the ground point ``[east, north]``
    at the image centre.
    """

    rows: int
    columns: int
    nadir_gsd_m: float
    altitude_m: float
    view_zenith_deg: float = 0.0
    view_azimuth_deg: float = 0.0
    target_m: tuple[float, float] = (0.0, 0.0)
    image_top_azimuth_deg: float = 0.0
    #: the ground, instead of the plane z = 0; the altitude is then above it at the target
    terrain: TerrainSurface | None = None
    #: the image plane is parallel to the ground: a tilted view onto a map grid
    level: bool = False

    @classmethod
    def of(cls, sensor: SensorSpec, acquisition: EffectiveAcquisition) -> "Camera":
        """The camera of a sensor flown as ``acquisition`` says."""
        camera = sensor.camera
        altitude = acquisition.sensor_altitude_m
        if isinstance(camera, FramingCamera):
            gsd = altitude * camera.pixel_pitch_um * 1e-6 / (camera.focal_length_mm * 1e-3)
            rows, columns = camera.rows, camera.columns
        else:
            gsd = camera.gsd_m
            rows, columns = camera.rows(), camera.columns()
        if acquisition.image_size_px is not None:
            rows, columns = acquisition.image_size_px
        level = False
        if (grid := acquisition.map_grid) is not None:
            # a map grid sets pixel and image size; on a tilted view the plane is level, and
            # a pixel on the ground is the one on the plane stretched by the range
            assert acquisition.grid_pixel_m is not None  # noqa: S101 - set together
            zenith = acquisition.view_zenith_deg
            stretch = slant_range_m(altitude, zenith) / altitude
            gsd = acquisition.grid_pixel_m / stretch
            rows, columns = grid.rows, grid.columns
            level = zenith > 0
        return cls(
            rows,
            columns,
            gsd,
            altitude,
            acquisition.view_zenith_deg,
            acquisition.view_azimuth_deg,
            acquisition.scene_centre_offset_m,
            acquisition.image_top_azimuth_deg,
            level=level,
        )

    @property
    def to_sensor(self) -> FloatArray:
        """Unit vector from the target to the camera."""
        return direction(self.view_zenith_deg, self.view_azimuth_deg)

    @property
    def slant_range_m(self) -> float:
        """Distance from the camera to the target."""
        return slant_range_m(self.altitude_m, self.view_zenith_deg)

    @property
    def position_m(self) -> FloatArray:
        """Camera position ``[east, north, up]``."""
        height = 0.0 if self.terrain is None else float(self.terrain.height(*self.target_m))
        target = np.array([*self.target_m, height])
        return np.asarray(target + self.slant_range_m * self.to_sensor, dtype=np.float64)

    @property
    def axes(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Unit vectors (right, up, forward) of the image."""
        forward = -self.to_sensor
        heading_rad = math.radians(self.image_top_azimuth_deg)
        heading = np.array([math.sin(heading_rad), math.cos(heading_rad), 0.0])
        if self.level:
            return np.array([heading[1], -heading[0], 0.0]), heading, forward
        up = heading - (heading @ forward) * forward
        up = up / np.linalg.norm(up)
        return np.cross(forward, up), up, forward

    def project(self, points_m: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Image coordinates ``(..., 2)`` as ``(u, v)`` of points, and their depth along the
        boresight. Coordinates of points with depth <= 0 (behind the camera) are NaN."""
        return project_points(
            points_m,
            self.position_m,
            self.axes,
            self.altitude_m,
            self.nadir_gsd_m,
            self.rows,
            self.columns,
        )

    def ground(self, u: float, v: float) -> tuple[float, float] | None:
        """The ground point ``[east, north]`` seen at image point ``(u, v)``, or ``None`` if
        the ray points at or above the horizon, or passes the edge of the terrain."""
        right, up, forward = self.axes
        ray = (
            forward * self.altitude_m
            + (u - self.columns / 2) * self.nadir_gsd_m * right
            + (self.rows / 2 - v) * self.nadir_gsd_m * up
        )
        ray = ray / np.linalg.norm(ray)
        if ray[2] >= _HORIZON_Z:
            return None
        position = self.position_m
        if self.terrain is not None:
            found = first_hit(self.terrain, position, ray)
            return None if found is None else (float(found[0]), float(found[1]))
        hit = position - position[2] / ray[2] * ray
        return float(hit[0]), float(hit[1])

    def footprint(self) -> tuple[tuple[float, float], ...] | None:
        """Ground points of the image corners, top-left, top-right, bottom-right,
        bottom-left; ``None`` if the horizon is in view."""
        corners = [
            self.ground(u, v)
            for u, v in ((0, 0), (self.columns, 0), (self.columns, self.rows), (0, self.rows))
        ]
        found = tuple(c for c in corners if c is not None)
        return found if len(found) == 4 else None

    def pixel_size_m(self, u: float, v: float) -> tuple[float, float] | None:
        """Ground length of the pixel at ``(u, v)`` from left to right and from top to bottom
        of the image, or ``None`` if it does not lie on the ground."""
        left, right = self.ground(u - 0.5, v), self.ground(u + 0.5, v)
        top, bottom = self.ground(u, v - 0.5), self.ground(u, v + 0.5)
        if left is None or right is None or top is None or bottom is None:
            return None
        return math.dist(left, right), math.dist(top, bottom)
