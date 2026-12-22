"""WP-1.14c: each pixel's angles, range and size on a spherical Earth (ADR-0005).

Oracles: triangles with a corner at the Earth's centre. From a camera at height ``h``, a ray at
``a`` from its nadir meets a sphere of radius ``R`` at view zenith ``z`` with
``R sin z = (R + h) sin a``, at distance ``(R + h) cos a - sqrt(R^2 - (R + h)^2 sin^2 a)``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from orss.atmosphere import view_stencil
from orss.errors import OutsideAnalyticValidityError
from orss.render.camera import Camera
from orss.render.view_geometry import (
    CONTROL_SPACING_DEG,
    EARTH_RADIUS_M,
    control_points,
    frame_span_deg,
    frame_view_nodes,
    off_nadir_deg,
    one_view_suffices,
    pixel_geometry,
    slant_range_m,
    sun_zenith_span_deg,
)

R = EARTH_RADIUS_M
ORBIT_M = 600_000.0
SUN = (40.0, 90.0)  # zenith, azimuth: in the east


def _on_sphere(height_m: float, off_nadir_rad: float) -> tuple[float, float]:
    """View zenith (degrees) and range of the ground seen at an angle from the camera's nadir."""
    across = (R + height_m) * math.sin(off_nadir_rad)
    distance = (R + height_m) * math.cos(off_nadir_rad) - math.sqrt(R**2 - across**2)
    return math.degrees(math.asin(across / R)), distance


def _nadir(altitude_m: float, gsd_m: float, rows: int = 5, cols: int = 101) -> Camera:
    return Camera(rows=rows, cols=cols, gsd_m=gsd_m, altitude_m=altitude_m)


@pytest.mark.parametrize(("altitude_m", "gsd_m"), [(ORBIT_M, 1000.0), (3000.0, 30.0)])
def test_across_a_nadir_frame_the_angles_and_range_are_those_on_the_sphere(
    altitude_m: float, gsd_m: float
) -> None:
    camera = _nadir(altitude_m, gsd_m)
    seen = pixel_geometry(camera, slice(0, 5), 0.0, *SUN)
    for column in (0, 25, 50, 77, 100):
        off = math.atan((column + 0.5 - 50.5) * gsd_m / altitude_m)
        zenith, distance = _on_sphere(altitude_m, abs(off))
        assert seen.view_zenith_deg[2, column] == pytest.approx(zenith, rel=1e-9, abs=1e-9)
        assert seen.slant_range_m[2, column] == pytest.approx(distance, rel=1e-12, abs=0)
        if column != 50:  # towards the camera: east of nadir it lies to the west
            expected = 270.0 if off > 0 else 90.0
            assert seen.view_azimuth_deg[2, column] == pytest.approx(expected, rel=0, abs=1e-9)
    assert seen.view_azimuth_deg[2, 50] == 0.0  # straight down
    assert seen.gsd_across_m[2, 50] == pytest.approx(gsd_m, rel=2e-6, abs=0)
    assert seen.gsd_along_m[2, 50] == pytest.approx(gsd_m, rel=2e-6, abs=0)


def test_the_sun_stands_lower_or_higher_by_the_tilt_of_the_vertical() -> None:
    """East of the target the vertical leans east, towards an eastern sun, by the angle the
    ground point makes at the Earth's centre."""
    camera = _nadir(ORBIT_M, 1000.0)
    seen = pixel_geometry(camera, slice(2, 3), 0.0, *SUN)
    for column in (0, 100):
        off = math.atan((column + 0.5 - 50.5) * 1000.0 / ORBIT_M)
        zenith, _ = _on_sphere(ORBIT_M, abs(off))
        at_centre = math.radians(zenith) - abs(off)
        expected = SUN[0] - math.copysign(math.degrees(at_centre), off)
        assert seen.sun_zenith_deg[0, column] == pytest.approx(expected, rel=0, abs=1e-9)
        assert seen.sun_azimuth_deg[0, column] == pytest.approx(SUN[1], rel=0, abs=1e-9)
    assert seen.sun_zenith_deg[0, 50] == pytest.approx(SUN[0], rel=0, abs=1e-9)


def test_a_satellite_pointed_30_degrees_off_nadir() -> None:
    """The target is seen 3.2 degrees further from the vertical than the camera points from its
    nadir, and 1.8 % nearer than on a flat Earth."""
    ground = math.degrees(math.asin((R + ORBIT_M) / R * math.sin(math.radians(30.0))))
    assert ground == pytest.approx(33.2, abs=0.05)
    assert off_nadir_deg(ORBIT_M, ground) == pytest.approx(30.0, rel=1e-12, abs=0)
    zenith, distance = _on_sphere(ORBIT_M, math.radians(30.0))
    assert slant_range_m(ORBIT_M, zenith) == pytest.approx(distance, rel=1e-12, abs=0)
    flat = ORBIT_M / math.cos(math.radians(ground))
    assert flat / slant_range_m(ORBIT_M, ground) == pytest.approx(1.017, abs=0.002)
    # seen from the south, image top north: the tilt lies along the rows
    camera = Camera(
        rows=3,
        cols=3,
        gsd_m=600.0,
        altitude_m=ORBIT_M,
        view_zenith_deg=ground,
        view_azimuth_deg=180.0,
    )
    seen = pixel_geometry(camera, slice(0, 3), 0.0, *SUN)
    assert seen.view_zenith_deg[1, 1] == pytest.approx(ground, rel=0, abs=1e-9)
    assert seen.view_azimuth_deg[1, 1] == pytest.approx(180.0, rel=0, abs=1e-9)
    assert seen.slant_range_m[1, 1] == pytest.approx(distance, rel=1e-12, abs=0)
    # across the boresight a pixel of angle gsd/h at that range; along it, stretched by 1/cos
    across = distance * 600.0 / ORBIT_M
    assert seen.gsd_across_m[1, 1] == pytest.approx(across, rel=1e-5, abs=0)
    along = across / math.cos(math.radians(ground))
    assert seen.gsd_along_m[1, 1] == pytest.approx(along, rel=1e-5, abs=0)


@pytest.mark.parametrize("zenith_deg", [0.0, 30.0, 45.0])
def test_an_aircraft_keeps_its_flat_distance_to_the_last_bit(zenith_deg: float) -> None:
    assert slant_range_m(3000.0, zenith_deg) == 3000.0 / math.cos(math.radians(zenith_deg))


def test_what_stands_above_the_ground_is_nearer() -> None:
    camera = _nadir(500.0, 0.1, rows=1, cols=3)
    height = np.array([[0.0, 30.0, 0.0]])
    seen = pixel_geometry(camera, slice(0, 1), height, *SUN)
    assert seen.slant_range_m[0, 1] == pytest.approx(470.0, rel=1e-9, abs=0)
    assert seen.gsd_across_m[0, 1] == pytest.approx(0.1 * 470.0 / 500.0, rel=1e-6, abs=0)


def test_a_ray_past_the_horizon_has_no_geometry() -> None:
    # from 600 km the horizon is 66 degrees from nadir; this frame reaches 72
    camera = _nadir(ORBIT_M, 37_000.0, rows=1, cols=101)
    seen = pixel_geometry(camera, slice(0, 1), 0.0, *SUN)
    limb = math.asin(R / (R + ORBIT_M))
    off = np.arctan(np.abs(np.arange(101) - 50) * 37_000.0 / ORBIT_M)
    np.testing.assert_array_equal(np.isnan(seen.view_zenith_deg[0]), off > limb)
    np.testing.assert_array_equal(np.isnan(seen.view_azimuth_deg[0]), off > limb)
    np.testing.assert_array_equal(np.isnan(seen.slant_range_m[0]), off > limb)


def test_strips_join_to_the_whole_image() -> None:
    camera = Camera(
        rows=20,
        cols=16,
        gsd_m=2.0,
        altitude_m=500.0,
        view_zenith_deg=25.0,
        view_azimuth_deg=200.0,
        heading_deg=70.0,
    )
    whole = pixel_geometry(camera, slice(0, 20), 0.0, *SUN)
    top, bottom = (pixel_geometry(camera, part, 0.0, *SUN) for part in (slice(0, 7), slice(7, 27)))
    for name in ("view_zenith_deg", "view_azimuth_deg", "slant_range_m", "gsd_along_m"):
        joined = np.concatenate([getattr(top, name), getattr(bottom, name)])
        np.testing.assert_array_equal(joined, getattr(whole, name))


@pytest.mark.parametrize(("pixels", "gsd_m"), [(101, 0.1), (4000, 0.05), (2000, 0.5)])
def test_control_points_are_no_further_apart_than_asked(pixels: int, gsd_m: float) -> None:
    camera = _nadir(120.0, gsd_m, rows=pixels, cols=pixels)
    for lines in control_points(camera):
        assert (lines[0], lines[-1]) == (0.0, pixels)
        angles = np.degrees(np.arctan((lines - pixels / 2) * gsd_m / 120.0))
        assert np.max(np.diff(angles)) <= CONTROL_SPACING_DEG + 1e-9


def test_a_small_frame_takes_one_view_and_a_wide_or_tilted_one_does_not() -> None:
    narrow = _nadir(1000.0, 0.1, rows=100, cols=100)  # 0.4 degrees to the corner
    span, centre = frame_span_deg(narrow)
    corner_m = math.hypot(50, 50) * 0.1
    # the angle at the camera and the tilt of the vertical at the corner
    expected = math.degrees(math.atan(corner_m / 1000.0) + corner_m / R)
    assert span == pytest.approx(expected, rel=1e-8, abs=0)
    assert centre == 0.0
    assert one_view_suffices(span, centre)
    wide = _nadir(500.0, 0.1, rows=512, cols=512)  # 4 degrees
    assert not one_view_suffices(*frame_span_deg(wide))
    assert one_view_suffices(0.99, 0.0)
    assert not one_view_suffices(1.01, 0.0)
    assert one_view_suffices(0.24, 45.0)
    assert not one_view_suffices(0.26, 45.0)


def test_the_nodes_of_a_frame_are_those_its_control_points_need() -> None:
    camera = Camera(
        rows=400,
        cols=600,
        gsd_m=1.0,
        altitude_m=1000.0,
        view_zenith_deg=20.0,
        view_azimuth_deg=60.0,
    )  # about 33 by 22 degrees
    sun_azimuth = 150.0
    nodes = frame_view_nodes(camera, sun_azimuth)
    assert list(nodes) == sorted(set(nodes))
    assert len(nodes) < 140  # of 240
    seen = pixel_geometry(camera, slice(0, 400), 0.0, 30.0, sun_azimuth)
    u, v = control_points(camera)
    have = set(nodes)
    for row in np.minimum(v.astype(int), 399):
        for column in np.minimum(u.astype(int), 599):
            zenith = float(seen.view_zenith_deg[row, column])
            relative = float(seen.view_azimuth_deg[row, column]) - sun_azimuth
            # the pixel beside a control point; its stencil lies in the same or the next cell
            missing = {n for n, _ in view_stencil(zenith, relative)} - have
            assert len(missing) <= 4
    small = _nadir(1000.0, 0.1, rows=100, cols=100)
    assert len(frame_view_nodes(small, sun_azimuth)) < len(nodes)


@pytest.mark.parametrize(
    ("altitude_m", "zenith_deg", "pixels", "gsd_m"),
    [(800_000.0, 66.0, 4000, 30.0), (35_786_000.0, 45.0, 1000, 1760.0)],
)
def test_control_points_are_a_degree_apart_as_seen_from_the_ground(
    altitude_m: float, zenith_deg: float, pixels: int, gsd_m: float
) -> None:
    """From orbit the angle at the ground runs ahead of the angle at the camera, by
    ``(R + h) cos(off nadir) / (R cos zenith)``: the spacing is that of the ground's."""
    camera = Camera(
        rows=pixels, cols=pixels, gsd_m=gsd_m, altitude_m=altitude_m, view_zenith_deg=zenith_deg
    )
    u, v = control_points(camera)
    rows = [int(min(line, pixels - 1)) for line in v]
    for row in rows[:: max(1, len(rows) // 7)]:
        seen = pixel_geometry(camera, slice(row, row + 1), 0.0, 30.0, 0.0)
        z = np.radians(seen.view_zenith_deg[0])
        a = np.radians(seen.view_azimuth_deg[0])
        towards = np.stack([np.sin(z) * np.sin(a), np.sin(z) * np.cos(a), np.cos(z)], -1)
        at = np.clip(u.astype(int), 0, pixels - 1)
        apart = np.degrees(
            np.arccos(np.clip(np.sum(towards[at][1:] * towards[at][:-1], -1), -1, 1))
        )
        # half a pixel either way: the lines fall between pixel centres
        pixel = np.degrees(
            np.max(np.arccos(np.clip(np.sum(towards[1:] * towards[:-1], -1), -1, 1)))
        )
        assert apart.max() <= CONTROL_SPACING_DEG + 2.0 * pixel
        assert apart.max() > 0.5 * CONTROL_SPACING_DEG  # not finer than it needs to be


def test_a_frame_that_misses_the_earth_has_no_control_points() -> None:
    camera = Camera(rows=64, cols=64, gsd_m=400_000.0, altitude_m=35_786_000.0)
    with pytest.raises(OutsideAnalyticValidityError, match="misses the Earth"):
        control_points(camera)


def test_an_azimuth_that_rounds_up_to_north_is_still_below_360() -> None:
    camera = _nadir(600_000.0, 10.0, rows=3, cols=3)
    seen = pixel_geometry(camera, slice(0, 3), 0.0, 30.0, 0.0)
    assert np.all(seen.sun_azimuth_deg < 360.0)


def test_the_sun_of_a_scene_far_from_its_origin_stands_higher_towards_it() -> None:
    """The one sun is the origin's: 20 km east of it, towards a sun in the east, its zenith
    angle is less by 20 km over R."""
    camera = Camera(rows=3, cols=3, gsd_m=1.0, altitude_m=1000.0, target_m=(20_000.0, 0.0, 0.0))
    seen = pixel_geometry(camera, slice(1, 2), 0.0, 45.0, 90.0)
    expected = 45.0 - math.degrees(20_000.0 / R)
    assert seen.sun_zenith_deg[0, 1] == pytest.approx(expected, rel=0, abs=1e-9)
    assert seen.view_zenith_deg[0, 1] == pytest.approx(0.0, abs=1e-6)


def test_the_sun_differs_over_an_image_by_its_extent_over_the_radius() -> None:
    camera = _nadir(600_000.0, 1000.0, rows=96, cols=96)
    span = sun_zenith_span_deg(camera, 45.0, 90.0)
    assert span == pytest.approx(math.degrees(96_000.0 / R), rel=5e-3, abs=0)
