"""Map coordinate systems an image can carry, and a map grid seen from a scene's local frame.

Two kinds of coordinate reference system are written, both transverse Mercator on WGS 84:
the scene's own local frame (:class:`~orss.geo.frames.LocalFrame`, scale 1 about the origin,
no EPSG code) and Universal Transverse Mercator (EPSG 32601-32660 and 32701-32760).

A pixel transform is six numbers ``(x0, a, b, y0, d, e)`` in GDAL's order: the map point of
image position ``(column, row)`` is ``x = x0 + a column + b row``,
``y = y0 + d column + e row``. ``(0, 0)`` is the **outer corner** of the upper-left pixel
(GeoTIFF's "pixel is area"), so that pixel's centre is at ``(0.5, 0.5)``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from orss.errors import InvalidGeoValueError
from orss.geo._values import FloatArray
from orss.geo.frames import LocalFrame, utm_projection
from orss.geo.projection import TransverseMercator

__all__ = [
    "UTM_CRS_PATTERN",
    "GridInFrame",
    "MapCrs",
    "Transform",
    "from_frame",
    "grid_in_frame",
    "to_frame",
]

UTM_CRS_PATTERN = r"EPSG:32[67](0[1-9]|[1-5][0-9]|60)"
"""The coordinate systems a map grid may name: WGS 84 UTM, north (326zz) or south (327zz)."""

Transform = tuple[float, float, float, float, float, float]

_WGS84_WKT = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
    'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,'
    'AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
    'AUTHORITY["EPSG","4326"]]'
)


@dataclass(frozen=True)
class MapCrs:
    """A projected coordinate reference system, metres.

    Attributes:
        name: what a GIS shows.
        epsg: the EPSG code, or None for a scene's local frame.
        projection: the transverse Mercator projection it is.
    """

    name: str
    epsg: int | None
    projection: TransverseMercator

    @classmethod
    def local(cls, frame: LocalFrame) -> MapCrs:
        """The scene's own frame: x east, y north of its origin."""
        lat, lon = frame.origin_latitude_deg, frame.origin_longitude_deg
        return cls(f"ORSS local frame at {lat:.6f} N {lon:.6f} E", None, frame.projection)

    @classmethod
    def utm(cls, code: str) -> MapCrs:
        """``"EPSG:32631"`` and its relatives (:data:`UTM_CRS_PATTERN`).

        Raises:
            InvalidGeoValueError: a code that is not WGS 84 UTM.
        """
        if not re.fullmatch(UTM_CRS_PATTERN, code):
            raise InvalidGeoValueError(
                "crs", f"must be a WGS 84 UTM code, EPSG:32601-32660 or 32701-32760, got {code!r}"
            )
        number = int(code.removeprefix("EPSG:"))
        zone, south = number % 100, number >= 32700
        name = f"WGS 84 / UTM zone {zone}{'S' if south else 'N'}"
        return cls(name, number, utm_projection(zone, south=south))

    @property
    def parameters(self) -> dict[str, float]:
        """The five numbers of the projection; angles in degrees, lengths in metres."""
        p = self.projection
        return {
            "latitude_of_origin_deg": p.latitude_of_origin_deg,
            "central_meridian_deg": p.central_meridian_deg,
            "scale_factor": p.scale_factor,
            "false_easting_m": p.false_easting_m,
            "false_northing_m": p.false_northing_m,
        }

    @property
    def wkt(self) -> str:
        """OGC WKT 1 (GDAL's form, which QGIS and ENVI read), one line, ASCII."""
        p = self.parameters
        authority = "" if self.epsg is None else f',AUTHORITY["EPSG","{self.epsg}"]'
        return (
            f'PROJCS["{self.name}",{_WGS84_WKT},PROJECTION["Transverse_Mercator"],'
            f'PARAMETER["latitude_of_origin",{p["latitude_of_origin_deg"]!r}],'
            f'PARAMETER["central_meridian",{p["central_meridian_deg"]!r}],'
            f'PARAMETER["scale_factor",{p["scale_factor"]!r}],'
            f'PARAMETER["false_easting",{p["false_easting_m"]!r}],'
            f'PARAMETER["false_northing",{p["false_northing_m"]!r}],'
            'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],'
            f'AXIS["Northing",NORTH]{authority}]'
        )

    def record(self) -> dict[str, object]:
        """JSON-serialisable."""
        return {
            "name": self.name,
            "epsg": self.epsg,
            "wkt": self.wkt,
            "projection": "transverse_mercator",
            "datum": "WGS84",
            **self.parameters,
        }


@dataclass(frozen=True, slots=True)
class GridInFrame:
    """A north-up map grid as a camera in the scene's frame has to see it.

    Attributes:
        centre_m: ``(x, y)`` of the grid's centre in the local frame.
        up_azimuth_deg: bearing of the grid's north in the local frame, clockwise from +y, in
            [0, 360). The difference of the meridian convergences of the two projections.
        pixel_m: length in the local frame of one grid pixel at the centre: the grid's pixel
            divided by the ratio of the point scales of the two projections.
    """

    centre_m: tuple[float, float]
    up_azimuth_deg: float
    pixel_m: float


def grid_in_frame(
    frame: LocalFrame,
    crs: MapCrs,
    *,
    upper_left_easting_m: float,
    upper_left_northing_m: float,
    pixel_size_m: float,
    columns: int,
    rows: int,
) -> GridInFrame:
    """The position, turn and size of a north-up grid of ``crs`` in ``frame``.

    Differences of the projected points one half pixel (at least 0.5 m) either side of the
    centre give the turn and the scale; both vary across a large grid (second order).

    Raises:
        InvalidGeoValueError, OutsideProjectionError: a grid that cannot be projected.
    """
    east = upper_left_easting_m + columns * pixel_size_m / 2
    north = upper_left_northing_m - rows * pixel_size_m / 2
    step = max(pixel_size_m / 2, 0.5)
    x, y = to_frame(
        frame, crs, [east, east - step, east + step, east, east],
        [north, north, north, north - step, north + step],
    )  # fmt: skip
    across = math.hypot(x[2] - x[1], y[2] - y[1]) / (2 * step)
    up = math.hypot(x[4] - x[3], y[4] - y[3]) / (2 * step)
    azimuth = math.degrees(math.atan2(x[4] - x[3], y[4] - y[3])) % 360.0
    scale = math.sqrt(across * up)
    return GridInFrame((float(x[0]), float(y[0])), azimuth % 360.0, pixel_size_m * scale)


def to_frame(
    frame: LocalFrame, crs: MapCrs, easting_m: ArrayLike, northing_m: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Points of ``crs`` in the local frame, ``(x_m, y_m)``."""
    latitude, longitude = crs.projection.inverse(easting_m, northing_m)
    x, y = frame.to_local(latitude, longitude)
    return np.asarray(x), np.asarray(y)


def from_frame(
    frame: LocalFrame, crs: MapCrs, x_m: ArrayLike, y_m: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Points of the local frame in ``crs``, ``(easting_m, northing_m)``."""
    latitude, longitude = frame.from_local(x_m, y_m)
    easting, northing = crs.projection.forward(latitude, longitude)
    return np.asarray(easting), np.asarray(northing)
