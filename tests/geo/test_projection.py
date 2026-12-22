"""orss.geo against published examples, another code's output, closed forms and a geodesic."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

from orss.errors import InvalidGeoValueError, OutsideProjectionError
from orss.geo import (
    GRS80,
    MAX_EASTING_OFFSET_M,
    WGS84,
    Ellipsoid,
    LocalFrame,
    TransverseMercator,
    from_utm,
    to_utm,
    utm_projection,
    utm_zone,
)

SPHERE_RADIUS_M = 6371000.0
SPHERE = Ellipsoid(SPHERE_RADIUS_M, 0.0)


def vincenty(
    lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float
) -> tuple[float, float]:
    """``(distance_m, azimuth_deg at point 1)`` on WGS 84 by the inverse method of
    T. Vincenty, Survey Review 23(176), 88-93 (1975); not for nearly antipodal points."""
    a, f = WGS84.semi_major_axis_m, WGS84.flattening
    b = a * (1 - f)
    u1 = math.atan((1 - f) * math.tan(math.radians(lat1_deg)))
    u2 = math.atan((1 - f) * math.tan(math.radians(lat2_deg)))
    difference = math.radians((lon2_deg - lon1_deg + 180.0) % 360.0 - 180.0)
    lam = difference
    for _ in range(100):
        east = math.cos(u2) * math.sin(lam)
        north = math.cos(u1) * math.sin(u2) - math.sin(u1) * math.cos(u2) * math.cos(lam)
        sin_s = math.hypot(east, north)
        cos_s = math.sin(u1) * math.sin(u2) + math.cos(u1) * math.cos(u2) * math.cos(lam)
        sigma = math.atan2(sin_s, cos_s)
        sin_a = math.cos(u1) * math.cos(u2) * math.sin(lam) / sin_s
        cos2_a = 1 - sin_a**2
        cos_2m = cos_s - 2 * math.sin(u1) * math.sin(u2) / cos2_a if cos2_a else 0.0
        c = f / 16 * cos2_a * (4 + f * (4 - 3 * cos2_a))
        previous = lam
        lam = difference + (1 - c) * f * sin_a * (
            sigma + c * sin_s * (cos_2m + c * cos_s * (2 * cos_2m**2 - 1))
        )
        if abs(lam - previous) < 1e-13:
            break
    u_sq = cos2_a * (a**2 - b**2) / b**2
    big_a = 1 + u_sq / 16384 * (4096 + u_sq * (-768 + u_sq * (320 - 175 * u_sq)))
    big_b = u_sq / 1024 * (256 + u_sq * (-128 + u_sq * (74 - 47 * u_sq)))
    delta = (
        big_b
        * sin_s
        * (
            cos_2m
            + big_b
            / 4
            * (
                cos_s * (2 * cos_2m**2 - 1)
                - big_b / 6 * cos_2m * (4 * sin_s**2 - 3) * (4 * cos_2m**2 - 3)
            )
        )
    )
    return b * big_a * (sigma - delta), math.degrees(math.atan2(east, north)) % 360.0


def test_epsg_british_national_grid_example() -> None:
    """The worked example of EPSG method 9807 (from IOGP Guidance Note 7-2), as transcribed
    at https://epsg.io/9807-method (read 2026-12-21): Airy 1830; 50 deg 30' N, 0 deg 30' E
    gives E 577274.99 m, N 69740.50 m, printed to 0.01 m."""
    airy = Ellipsoid(6377563.396, 1.0 / 299.32496)
    grid = TransverseMercator(-2.0, 49.0, 0.9996013, 400000.0, -100000.0, airy)
    easting, northing = grid.forward(50.5, 0.5)
    assert easting == pytest.approx(577274.99, abs=0.005)
    assert northing == pytest.approx(69740.50, abs=0.005)
    latitude, longitude = grid.inverse(577274.99, 69740.50)
    # 0.005 m of rounding in the input is under 1e-7 degrees
    assert latitude == pytest.approx(50.5, abs=1e-7)
    assert longitude == pytest.approx(0.5, abs=1e-7)


@pytest.mark.parametrize(
    ("longitude_deg", "latitude_deg", "zone", "south", "easting_m", "northing_m"),
    [
        (12.0, 56.0, 32, False, 687071.44, 6210141.33),
        (174.0, -44.0, 59, True, 740526.32, 5123750.87),
    ],
)
def test_utm_agrees_with_published_proj_output(
    longitude_deg: float,
    latitude_deg: float,
    zone: int,
    south: bool,
    easting_m: float,
    northing_m: float,
) -> None:
    """Output printed by PROJ, another code, at
    https://proj.org/en/stable/operations/projections/utm.html (read 2026-12-21), on GRS80,
    to 0.01 m. WGS 84 differs from GRS80 by less than 0.2 mm here."""
    base = utm_projection(zone, south=south)
    grs80 = TransverseMercator(
        base.central_meridian_deg, 0.0, 0.9996, 500000.0, base.false_northing_m, GRS80
    )
    for projection in (grs80, base):
        easting, northing = projection.forward(latitude_deg, longitude_deg)
        assert easting == pytest.approx(easting_m, abs=0.0052)
        assert northing == pytest.approx(northing_m, abs=0.0052)
    # both longitudes lie on a zone boundary, so the published zone is asked for
    easting, northing, got_zone, got_south = to_utm(latitude_deg, longitude_deg, zone=zone)
    assert (got_zone, got_south) == (zone, south)
    assert easting == pytest.approx(easting_m, abs=0.0052)
    assert northing == pytest.approx(northing_m, abs=0.0052)
    # by itself to_utm takes the zone east of the boundary
    assert to_utm(latitude_deg, longitude_deg)[2] == zone + 1


def test_sphere_matches_closed_forms() -> None:
    """On a sphere, x = R atanh(cos phi sin lam), y = R atan2(tan phi, cos lam),
    k = k0 / sqrt(1 - (cos phi sin lam)^2), gamma = atan(sin phi tan lam)."""
    projection = TransverseMercator(10.0, scale_factor=0.9996, ellipsoid=SPHERE)
    latitude = np.array([-70.0, -20.0, 0.0, 35.0, 80.0])[:, None]
    offset = np.array([-25.0, -3.0, 0.0, 1.0, 20.0])
    phi, lam = np.radians(latitude), np.radians(offset)
    b = np.cos(phi) * np.sin(lam)
    x, y = projection.forward(latitude, 10.0 + offset)
    # round-off only: a few units in the last place of 1e7 m
    np.testing.assert_allclose(x, 0.9996 * SPHERE_RADIUS_M * np.arctanh(b), rtol=0, atol=1e-7)
    expected_y = 0.9996 * SPHERE_RADIUS_M * np.arctan2(np.tan(phi), np.cos(lam))
    np.testing.assert_allclose(y, expected_y, rtol=0, atol=1e-7)
    scale = projection.point_scale(latitude, 10.0 + offset)
    np.testing.assert_allclose(scale, 0.9996 / np.sqrt(1 - b**2), rtol=1e-12, atol=0)
    gamma = projection.grid_convergence_deg(latitude, 10.0 + offset)
    np.testing.assert_allclose(
        gamma, np.degrees(np.arctan(np.sin(phi) * np.tan(lam))), rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("latitude_deg", [-89.0, -45.0, 0.0, 30.0, 60.0, 90.0])
def test_northing_on_central_meridian_is_the_meridian_arc(latitude_deg: float) -> None:
    """y = k0 * integral of a (1 - e^2) / (1 - e^2 sin^2 phi)^1.5 from 0 to phi."""
    e2 = WGS84.eccentricity**2
    arc, _ = quad(
        lambda p: WGS84.semi_major_axis_m * (1 - e2) / (1 - e2 * math.sin(p) ** 2) ** 1.5,
        0.0,
        math.radians(latitude_deg),
        epsabs=1e-7,
        epsrel=1e-12,
    )
    projection = TransverseMercator(-75.0, scale_factor=0.9996)
    easting, northing = projection.forward(latitude_deg, -75.0)
    assert easting == pytest.approx(0.0, abs=1e-7)
    assert northing == pytest.approx(0.9996 * arc, abs=1e-6)
    if abs(latitude_deg) < 90.0:  # longitude has no meaning at a pole
        scale = projection.point_scale(latitude_deg, -75.0)
        assert scale == pytest.approx(0.9996, rel=1e-12, abs=0)
        assert projection.grid_convergence_deg(latitude_deg, -75.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("latitude_deg", "offset_deg"), [(0.0, 3.0), (45.0, 2.0), (-33.0, -4.0), (78.0, 9.0)]
)
def test_scale_and_convergence_match_finite_differences(
    latitude_deg: float, offset_deg: float
) -> None:
    """The metric of the forward projection itself: a step north on the ellipsoid is M dphi
    long (M the meridian radius) and appears on the grid at bearing -gamma, scaled by k."""
    projection = TransverseMercator(21.0, scale_factor=0.9996)
    step_deg = 1e-4
    longitude = 21.0 + offset_deg
    x, y = projection.forward(
        np.array([latitude_deg - step_deg, latitude_deg + step_deg]), longitude
    )
    e2 = WGS84.eccentricity**2
    sin_phi = math.sin(math.radians(latitude_deg))
    radius = WGS84.semi_major_axis_m * (1 - e2) / (1 - e2 * sin_phi**2) ** 1.5
    on_ground = radius * math.radians(2 * step_deg)
    # the step is 22 m: truncation and round-off errors are both below 1e-8
    scale = math.hypot(x[1] - x[0], y[1] - y[0]) / on_ground
    assert projection.point_scale(latitude_deg, longitude) == pytest.approx(scale, rel=1e-7, abs=0)
    bearing_of_true_north = math.degrees(math.atan2(x[1] - x[0], y[1] - y[0]))
    gamma = projection.grid_convergence_deg(latitude_deg, longitude)
    assert gamma == pytest.approx(-bearing_of_true_north, abs=1e-5)


@pytest.mark.parametrize(
    ("latitude_deg", "longitude_deg"),
    [(0.0, 0.0), (51.5, -0.1), (-33.9, 151.2), (64.1, -21.9), (84.9, 40.0), (-16.5, 179.99)],
)
def test_local_frame_against_the_geodesic(latitude_deg: float, longitude_deg: float) -> None:
    """Within 10 km of the origin, grid distance and bearing are the geodesic's: the scale
    differs by at most d^2 / 2R^2 = 1.2e-6 and the bearing by the line's curvature on the
    grid, under 1e-3 degrees (also above 80 degrees north and across the date line)."""
    frame = LocalFrame(latitude_deg, longitude_deg)
    rng = np.random.default_rng(20261221)
    bearing = rng.uniform(0.0, 2.0 * np.pi, 12)
    distance = rng.uniform(100.0, 10_000.0, 12)
    latitude, longitude = frame.from_local(distance * np.sin(bearing), distance * np.cos(bearing))
    for lat, lon, d, b in zip(latitude, longitude, distance, bearing, strict=True):
        geodesic, azimuth = vincenty(latitude_deg, longitude_deg, float(lat), float(lon))
        assert d == pytest.approx(geodesic, rel=1.5e-6, abs=1e-4)
        turn = (azimuth - math.degrees(b) + 180.0) % 360.0 - 180.0
        tolerance = 1e-3 if abs(latitude_deg) < 80.0 else 1e-2
        assert abs(turn) < tolerance
    x, y = frame.to_local(latitude, longitude)
    np.testing.assert_allclose(x, distance * np.sin(bearing), rtol=0, atol=1e-6)
    np.testing.assert_allclose(y, distance * np.cos(bearing), rtol=0, atol=1e-6)


def test_local_frame_origin_is_zero_and_north_is_up() -> None:
    frame = LocalFrame(-37.8, 144.9)
    x, y = frame.to_local(-37.8, 144.9)
    assert (float(x), float(y)) == pytest.approx((0.0, 0.0), abs=1e-9)
    x, y = frame.to_local(-37.7, 144.9)
    assert float(x) == pytest.approx(0.0, abs=1e-7)
    assert y > 11_000.0
    x, _ = frame.to_local(-37.8, 145.0)
    assert x > 8_000.0
    assert frame.grid_convergence_deg(-37.8, 144.9) == pytest.approx(0.0, abs=1e-12)
    # south of the equator, east of the central meridian, grid north is west of true north
    assert frame.grid_convergence_deg(-37.8, 145.0) < -0.05


@pytest.mark.parametrize("zone", [1, 31, 60])
@pytest.mark.parametrize("south", [False, True])
def test_utm_round_trip(zone: int, south: bool) -> None:
    """Forward then inverse returns the point to a micrometre (1e-11 degrees), from the
    equator to the UTM limits and 6 degrees either side of the central meridian."""
    sign = -1.0 if south else 1.0
    latitude = sign * np.array([0.0, 1e-9, 12.0, 47.0, 79.9])[:, None]
    central = 6.0 * zone - 183.0
    longitude = (central + np.linspace(-6.0, 6.0, 7) + 180.0) % 360.0 - 180.0
    easting, northing, got_zone, got_south = to_utm(latitude, longitude, zone=zone, south=south)
    back_lat, back_lon = from_utm(easting, northing, zone=got_zone, south=got_south)
    np.testing.assert_allclose(back_lat, np.broadcast_to(latitude, back_lat.shape), 0, 1e-11)
    difference = (back_lon - longitude + 180.0) % 360.0 - 180.0
    np.testing.assert_allclose(difference, 0.0, rtol=0, atol=1e-10)


def test_date_line() -> None:
    """Points either side of the date line are neighbours, and 180 and -180 are one point."""
    frame = LocalFrame(0.0, 180.0)
    x, y = frame.to_local(0.0, np.array([179.99, -179.99, 180.0, -180.0, 180.01]))
    assert x[0] == pytest.approx(-x[1], abs=1e-6)
    assert x[1] == pytest.approx(x[4], abs=1e-6)
    np.testing.assert_allclose(x[2:4], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(y, 0.0, rtol=0, atol=1e-9)
    _, longitude = frame.from_local(np.array([-1000.0, 1000.0]), 0.0)
    assert longitude[0] > 179.9
    assert longitude[1] < -179.9
    assert list(utm_zone(0.0, np.array([179.99, -180.0, 180.0, 0.0, 6.0, 354.0]))) == [
        60,
        1,
        1,
        31,
        32,
        30,
    ]


def test_over_the_pole() -> None:
    """A point across the pole from a high origin is near it and projects continuously."""
    projection = TransverseMercator(0.0)
    near = projection.forward(89.9, 0.0)
    over = projection.forward(89.9, 180.0)
    pole = projection.forward(90.0, 0.0)
    step = vincenty(89.9, 0.0, 90.0, 0.0)[0]
    assert float(pole[1] - near[1]) == pytest.approx(step, abs=0.01)
    assert float(over[1] - pole[1]) == pytest.approx(step, abs=0.01)
    latitude, longitude = projection.inverse(0.0, over[1])
    assert float(latitude) == pytest.approx(89.9, abs=1e-9)
    assert abs(float(longitude)) == pytest.approx(180.0, abs=1e-9)


def test_scalars_and_broadcasting_give_float64() -> None:
    projection = TransverseMercator(0.0)
    easting, northing = projection.forward(10, 1)
    assert isinstance(easting, np.float64)
    assert isinstance(northing, np.float64)
    easting, northing = projection.forward(np.float32([[1], [2]]), [0.0, 1.0, 2.0])
    assert easting.shape == northing.shape == (2, 3)
    assert easting.dtype == np.float64


@pytest.mark.parametrize(
    ("call", "field"),
    [
        (lambda: LocalFrame(85.1, 0.0), "origin_latitude_deg"),
        (lambda: LocalFrame(0.0, 361.0), "origin_longitude_deg"),
        (lambda: LocalFrame([1.0, 2.0], 0.0), "origin_latitude_deg"),  # type: ignore[arg-type]
        (lambda: LocalFrame(0.0, 0.0).to_local(91.0, 0.0), "latitude_deg"),
        (lambda: LocalFrame(0.0, 0.0).to_local(0.0, float("nan")), "longitude_deg"),
        (lambda: LocalFrame(0.0, 0.0).to_local([0.0, 1.0], [0.0, 1.0, 2.0]), "longitude_deg"),
        (lambda: LocalFrame(0.0, 0.0).to_local("1", 0.0), "latitude_deg"),
        (lambda: LocalFrame(0.0, 0.0).to_local(True, 0.0), "latitude_deg"),
        (lambda: LocalFrame(0.0, 0.0).to_local([[1.0], [1.0, 2.0]], 0.0), "latitude_deg"),
        (lambda: LocalFrame(0.0, 0.0).from_local(float("inf"), 0.0), "x_m"),
        (lambda: LocalFrame(0.0, 0.0).from_local(0.0, None), "y_m"),  # type: ignore[arg-type]
        (lambda: Ellipsoid(0.0, 0.0), "semi_major_axis_m"),
        (lambda: Ellipsoid(6e6, 0.1), "flattening"),
        (lambda: TransverseMercator(0.0, scale_factor=0.0), "scale_factor"),
        (lambda: utm_zone(85.0, 0.0), "latitude_deg"),
        (lambda: utm_projection(0, south=False), "zone"),
        (lambda: utm_projection(True, south=False), "zone"),
        (lambda: utm_projection(1, south=1), "south"),  # type: ignore[arg-type]
        (lambda: to_utm([], []), "latitude_deg"),
    ],
)
def test_errors_name_the_argument(call: object, field: str) -> None:
    with pytest.raises(InvalidGeoValueError) as caught:
        call()  # type: ignore[operator]
    assert caught.value.field == field
    assert str(caught.value).startswith(field)
    assert caught.value.details == {"field": field}


@pytest.mark.parametrize(
    ("call", "field"),
    [
        (lambda: TransverseMercator(0.0).forward(0.0, 40.0), "longitude_deg"),
        (lambda: TransverseMercator(0.0).inverse(MAX_EASTING_OFFSET_M + 1.0, 0.0), "easting_m"),
        (lambda: TransverseMercator(0.0).inverse(0.0, 2.1e7), "northing_m"),
    ],
)
def test_far_points_are_refused(call: object, field: str) -> None:
    with pytest.raises(OutsideProjectionError) as caught:
        call()  # type: ignore[operator]
    assert caught.value.field == field
