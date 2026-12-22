import math

import numpy as np
import pytest
from validation.l1.geometry import View

from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.view_geometry import slant_range_m

VIEWS = [
    View(8, 12, 0.5),
    View(8, 12, 0.5, view_zenith_deg=35, view_azimuth_deg=60, heading_deg=200),
    View(5, 7, 30.0, altitude_m=600_000, view_zenith_deg=15, view_azimuth_deg=270),
    View(6, 6, 0.1, target_m=(3.0, -2.0, 1.0), heading_deg=30, projection="orthographic"),
]


@pytest.mark.parametrize("view", VIEWS)
def test_rays_agree_with_the_validation_camera(view: View):
    camera = Camera(
        view.rows,
        view.columns,
        view.nadir_gsd_m,
        view.altitude_m,
        view.view_zenith_deg,
        view.view_azimuth_deg,
        view.heading_deg,
        view.target_m,
        view.projection,
    )
    rng = np.random.default_rng(1)
    u, v = rng.random(50) * view.columns, rng.random(50) * view.rows
    mine, expected = camera.rays(u, v), view.rays(u, v)
    # the validation camera is on a flat Earth; a pointed satellite is nearer (ADR-0005)
    flat_m = view.altitude_m / math.cos(math.radians(view.view_zenith_deg))
    nearer = slant_range_m(view.altitude_m, view.view_zenith_deg) / flat_m
    assert (nearer < 1.0) == (view.altitude_m == 600_000)
    target = np.array(view.target_m)
    origins = expected[0]
    if nearer != 1.0:
        origins = target + (origins - target) * nearer
    # positions up to 600 km: the last bits of float64
    np.testing.assert_allclose(mine[0], origins, rtol=0, atol=1e-8)
    np.testing.assert_allclose(mine[1], expected[1], rtol=0, atol=1e-12)


def test_top_is_north_and_right_is_east_at_nadir():
    origin, direction = Camera(4, 4, 1.0, projection="orthographic").rays(
        np.array([4.0]), np.array([0.0])
    )
    assert origin[0, 0] == pytest.approx(2.0)
    assert origin[0, 1] == pytest.approx(2.0)
    assert direction[0, 2] == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"rows": 0},
        {"gsd_m": 0.0},
        {"view_zenith_deg": 90.0},
        {"projection": "pushbroom"},
    ],
)
def test_refusals(bad: dict):
    with pytest.raises(RenderError):
        Camera(**{"rows": 2, "cols": 2, "gsd_m": 1.0, **bad})
