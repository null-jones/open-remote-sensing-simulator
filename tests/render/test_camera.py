import numpy as np
import pytest
from validation.l1.geometry import View

from orss.errors import RenderError
from orss.instrument.spec.models import SensorSpec
from orss.render.camera import Camera, camera_from_sensor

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
    # positions up to 600 km: the last bits of float64
    np.testing.assert_allclose(mine[0], expected[0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(mine[1], expected[1], rtol=0, atol=1e-12)


def test_top_is_north_and_right_is_east_at_nadir():
    origin, direction = Camera(4, 4, 1.0, projection="orthographic").rays(
        np.array([4.0]), np.array([0.0])
    )
    assert origin[0, 0] == pytest.approx(2.0)
    assert origin[0, 1] == pytest.approx(2.0)
    assert direction[0, 2] == pytest.approx(-1.0)


def _sensor(camera: dict, **platform) -> SensorSpec:
    return SensorSpec.model_validate(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {"type": "regular", "start_nm": 500, "stop_nm": 600, "step_nm": 50,
                      "fwhm_nm": 50},
            "camera": camera,
            "platform": {"altitude_m": 2000.0, **platform},
        }
    )  # fmt: skip


def test_camera_of_a_framing_sensor():
    sensor = _sensor(
        {"type": "framing", "focal_length_mm": 60, "pixel_pitch_um": 30, "columns": 640,
         "rows": 480},
        view_zenith_deg=10,
        view_azimuth_deg=90,
    )  # fmt: skip
    camera = camera_from_sensor(sensor)
    assert (camera.rows, camera.cols) == (480, 640)
    assert camera.gsd_m == pytest.approx(1.0, rel=1e-12, abs=0)
    assert (camera.view_zenith_deg, camera.view_azimuth_deg) == (10, 90)
    lower = camera_from_sensor(sensor, altitude_m=200.0, view_zenith_deg=0.0,
                               scene_centre_offset_m=(5.0, 6.0))  # fmt: skip
    assert lower.gsd_m == pytest.approx(0.1, rel=1e-12, abs=0)
    assert lower.target_m == (5.0, 6.0, 0.0)
    assert lower.view_zenith_deg == 0


def test_camera_of_a_gsd_sensor():
    camera = camera_from_sensor(_sensor({"type": "gsd", "gsd_m": 30, "swath_m": 3000,
                                         "along_track_m": 1500}))  # fmt: skip
    assert (camera.rows, camera.cols, camera.gsd_m) == (50, 100, 30)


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
