"""The camera agrees with the one the renderer is validated against, and with hand numbers."""

import math
from dataclasses import replace

import numpy as np
import pytest
from validation.l1.cases import all_cases
from validation.l1.geometry import View

from orss.services.geometry.camera import Camera

# Validation cases use heading 0 (north up) except the orientation case, and a target on the
# ground except the two-plate cases; both are changed to what a sensor document can say.
VIEWS = {
    f"{case.name}-{k}": replace(case.view, heading_deg=0.0, target_m=(*case.view.target_m[:2], 0.0))
    for k, case in enumerate(all_cases())
}
ROTATED = {
    f"view-{zenith}-{azimuth}": View(
        24,
        32,
        0.4,
        view_zenith_deg=zenith,
        view_azimuth_deg=azimuth,
        target_m=(3.0, -2.0, 0.0),
    )
    for zenith, azimuth in ((0, 0), (35, 0), (35, 90), (35, 180), (35, 270), (60, 45))
}


def camera_of(view: View) -> Camera:
    return Camera(
        view.rows,
        view.columns,
        view.nadir_gsd_m,
        view.altitude_m,
        view.view_zenith_deg,
        view.view_azimuth_deg,
        (view.target_m[0], view.target_m[1]),
    )


@pytest.mark.parametrize("view", [*VIEWS.values(), *ROTATED.values()], ids=[*VIEWS, *ROTATED])
def test_position_axes_projection_and_ground_match_the_validation_view(view: View) -> None:
    camera = camera_of(view)
    np.testing.assert_allclose(camera.position_m, view.position_m, atol=1e-9)
    for got, want in zip(camera.axes, view.axes, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-12)
    points = np.array([[0.0, 0.0, 0.0], [5.0, 3.0, 2.0], [-4.0, 1.0, 7.0]])
    uv, depth = camera.project(points)
    np.testing.assert_allclose(uv, view.project(points), atol=1e-9)
    assert (depth > 0).all()
    for u, v in ((0.0, 0.0), (view.columns, view.rows), (3.5, 7.25)):
        expected = view.to_plane([u, v], [0, 0, 0], [0, 0, 1])
        ground = camera.ground(u, v)
        assert ground is not None
        np.testing.assert_allclose(ground, expected[:2], atol=1e-8)


def test_nadir_footprint_and_pixels_by_hand() -> None:
    camera = Camera(rows=100, columns=200, nadir_gsd_m=0.5, altitude_m=300.0)
    assert camera.footprint() == ((-50, 25), (50, 25), (50, -25), (-50, -25))
    assert camera.pixel_size_m(100, 50) == pytest.approx((0.5, 0.5), rel=1e-9, abs=0)


def test_off_nadir_centre_pixel_is_stretched_by_the_cosine() -> None:
    camera = Camera(
        rows=64,
        columns=64,
        nadir_gsd_m=1.0,
        altitude_m=1_000.0,
        view_zenith_deg=60.0,
        view_azimuth_deg=90.0,
    )
    size = camera.pixel_size_m(32, 32)
    assert size is not None
    # Seen from the east looking west with north up, the image's top is north, so columns run
    # along the line of sight (east): gsd / cos^2 = 4 m, and rows run across it: gsd / cos = 2 m.
    assert size == pytest.approx((4.0, 2.0), rel=1e-6, abs=0)
    assert camera.position_m == pytest.approx([1000 * math.sqrt(3), 0, 1000], abs=1e-6)


def test_a_pointed_satellite_is_as_far_as_on_a_spherical_earth() -> None:
    """600 km at 30 degrees from the target's vertical: the law of cosines at the Earth's
    centre, ``(R + h)^2 = R^2 + d^2 + 2 R d cos z``."""
    camera = Camera(rows=8, columns=8, nadir_gsd_m=10.0, altitude_m=600_000.0, view_zenith_deg=30.0)
    radius, distance = 6_371_008.8, camera.slant_range_m
    seen = math.sqrt(radius**2 + distance**2 + 2 * radius * distance * math.cos(math.pi / 6))
    assert seen == pytest.approx(radius + 600_000.0, rel=1e-12, abs=0)
    assert np.linalg.norm(camera.position_m) == pytest.approx(distance, rel=1e-12, abs=0)
    assert distance < 0.99 * 600_000.0 / math.cos(math.pi / 6)


def test_the_horizon_has_no_footprint() -> None:
    camera = Camera(rows=100, columns=100, nadir_gsd_m=2.0, altitude_m=100.0, view_zenith_deg=75.0)
    assert camera.footprint() is None
    # The camera is north of the target looking south, so the far side is the bottom.
    assert camera.ground(50, 100) is None
    assert camera.pixel_size_m(50, 99.6) is None
