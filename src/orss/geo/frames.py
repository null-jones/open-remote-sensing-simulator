"""The local frame of a scene with a place, and Universal Transverse Mercator."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import InvalidGeoValueError
from orss.geo._values import FloatArray, broadcast, finite, scalar
from orss.geo.projection import WGS84, TransverseMercator

LOCAL_FRAME_MAX_LATITUDE_DEG = 85.0
"""Origins nearer a pole are refused: grid north leaves true north quickly there."""

UTM_MIN_LATITUDE_DEG = -80.0
UTM_MAX_LATITUDE_DEG = 84.0
"""UTM is defined from 80 degrees south to 84 degrees north."""

_UTM_SCALE = 0.9996
_UTM_FALSE_EASTING_M = 500_000.0
_UTM_SOUTH_FALSE_NORTHING_M = 10_000_000.0


@dataclass(frozen=True)
class LocalFrame:
    """Metres east (x) and north (y) of an origin, on WGS 84.

    Transverse Mercator with its central meridian and latitude of origin at the origin and
    scale factor 1 (ADR-0003, decision 1), so the origin is (0, 0). +y is true north on the
    central meridian; elsewhere it leaves it by :meth:`grid_convergence_deg`. A distance on
    the grid exceeds the distance on the ellipsoid by at most ``d^2 / (2 R^2)`` of itself at
    ``d`` from the origin (1.2 parts in a million at 10 km). Heights are not handled here.

    Attributes:
        origin_latitude_deg: in [-85, 85].
        origin_longitude_deg: in [-180, 360].

    Raises:
        InvalidGeoValueError: an origin outside those ranges.
    """

    origin_latitude_deg: float
    origin_longitude_deg: float
    projection: TransverseMercator = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        limit = LOCAL_FRAME_MAX_LATITUDE_DEG
        latitude = scalar("origin_latitude_deg", self.origin_latitude_deg, -limit, limit)
        longitude = scalar("origin_longitude_deg", self.origin_longitude_deg, -180.0, 360.0)
        object.__setattr__(self, "origin_latitude_deg", latitude)
        object.__setattr__(self, "origin_longitude_deg", longitude)
        object.__setattr__(
            self,
            "projection",
            TransverseMercator(longitude, latitude_of_origin_deg=latitude, ellipsoid=WGS84),
        )

    def to_local(
        self, latitude_deg: ArrayLike, longitude_deg: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """``(x_m, y_m)`` of geodetic points; see :meth:`TransverseMercator.forward`."""
        return self.projection.forward(latitude_deg, longitude_deg)

    def from_local(self, x_m: ArrayLike, y_m: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """``(latitude_deg, longitude_deg)``; see :meth:`TransverseMercator.inverse`."""
        x, y = broadcast("x_m", finite("x_m", x_m), "y_m", finite("y_m", y_m))
        return self.projection.inverse(x, y)

    def grid_convergence_deg(self, latitude_deg: ArrayLike, longitude_deg: ArrayLike) -> FloatArray:
        """Bearing of +y, degrees clockwise from true north, at geodetic points."""
        return self.projection.grid_convergence_deg(latitude_deg, longitude_deg)


def utm_zone(latitude_deg: ArrayLike, longitude_deg: ArrayLike) -> NDArray[np.int64]:
    """The UTM zone, 1 to 60: ``floor((longitude + 180) / 6) mod 60 + 1``.

    A point on a zone boundary belongs to the zone east of it. The widened zones that the
    military grid reference system uses off Norway and Svalbard are not applied.

    Args:
        latitude_deg: in [-80, 84].
        longitude_deg: in [-180, 360].

    Raises:
        InvalidGeoValueError: a point outside UTM.
    """
    _, longitude = _utm_points(latitude_deg, longitude_deg)
    zone = np.floor(np.mod(longitude + 180.0, 360.0) / 6.0).astype(np.int64) % 60 + 1
    return zone[()]


def utm_projection(zone: int, *, south: bool) -> TransverseMercator:
    """The projection of one UTM zone on WGS 84 (EPSG 32601-32660 and 32701-32760).

    Central meridian ``6 zone - 183`` degrees, scale 0.9996, false easting 500 000 m, false
    northing 0 in the north and 10 000 000 m in the south.

    Raises:
        InvalidGeoValueError: a zone that is not an integer from 1 to 60, or ``south`` not a
            bool.
    """
    if isinstance(zone, bool) or not isinstance(zone, int | np.integer) or not 1 <= zone <= 60:
        raise InvalidGeoValueError("zone", f"must be an integer from 1 to 60, got {zone!r}")
    if not isinstance(south, bool | np.bool_):
        raise InvalidGeoValueError("south", f"must be true or false, got {south!r}")
    return TransverseMercator(
        6.0 * int(zone) - 183.0,
        scale_factor=_UTM_SCALE,
        false_easting_m=_UTM_FALSE_EASTING_M,
        false_northing_m=_UTM_SOUTH_FALSE_NORTHING_M if south else 0.0,
        ellipsoid=WGS84,
    )


def to_utm(
    latitude_deg: ArrayLike,
    longitude_deg: ArrayLike,
    *,
    zone: int | None = None,
    south: bool | None = None,
) -> tuple[FloatArray, FloatArray, int, bool]:
    """``(easting_m, northing_m, zone, south)``: points in one UTM zone.

    One zone and hemisphere serve all the points, as one grid needs. When not given, they are
    those of the first point; points outside that zone are still projected into it.

    Args:
        latitude_deg: in [-80, 84].
        longitude_deg: in [-180, 360].
        zone: 1 to 60.
        south: whether to use the southern false northing.

    Raises:
        InvalidGeoValueError: a point outside UTM, no points, or a bad zone.
        OutsideProjectionError: a point too far from the zone's central meridian.
    """
    latitude, longitude = _utm_points(latitude_deg, longitude_deg)
    if latitude.size == 0:
        raise InvalidGeoValueError("latitude_deg", "must hold at least one point")
    if zone is None:
        zone = int(utm_zone(latitude.flat[0], longitude.flat[0]))
    if south is None:
        south = bool(latitude.flat[0] < 0.0)
    projection = utm_projection(zone, south=south)
    easting, northing = projection.forward(latitude, longitude)
    return easting, northing, int(zone), bool(south)


def from_utm(
    easting_m: ArrayLike, northing_m: ArrayLike, *, zone: int, south: bool
) -> tuple[FloatArray, FloatArray]:
    """``(latitude_deg, longitude_deg)`` of points of one UTM zone, on WGS 84.

    Raises:
        InvalidGeoValueError: a bad argument.
        OutsideProjectionError: as :meth:`TransverseMercator.inverse`.
    """
    return utm_projection(zone, south=south).inverse(easting_m, northing_m)


def _utm_points(latitude_deg: ArrayLike, longitude_deg: ArrayLike) -> list[FloatArray]:
    return broadcast(
        "latitude_deg",
        finite("latitude_deg", latitude_deg, UTM_MIN_LATITUDE_DEG, UTM_MAX_LATITUDE_DEG),
        "longitude_deg",
        finite("longitude_deg", longitude_deg, -180.0, 360.0),
    )
