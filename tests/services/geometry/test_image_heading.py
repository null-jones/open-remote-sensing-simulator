"""WP-2.7 P1: the image heading in the acquisition and the two cameras."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from orss.render.camera import Camera as RenderCamera
from orss.services.geometry.camera import Camera
from orss.services.specs.acquisition import Acquisition


def test_wp27_p1_at_nadir_ninety_puts_east_up_and_south_right() -> None:
    camera = Camera(10, 10, 1.0, 100.0, image_top_azimuth_deg=90.0)
    right, up, forward = camera.axes
    assert up == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)
    assert right == pytest.approx([0.0, -1.0, 0.0], abs=1e-12)
    assert forward == pytest.approx([0.0, 0.0, -1.0], abs=1e-12)


@pytest.mark.parametrize("top_deg", [0.0, 17.0, 90.0, 251.0])
@pytest.mark.parametrize("view", [(0.0, 0.0), (20.0, 130.0)])
def test_wp27_p1_geometry_and_renderer_cameras_agree(
    top_deg: float, view: tuple[float, float]
) -> None:
    zenith, azimuth = view
    mine = Camera(8, 12, 0.5, 200.0, zenith, azimuth, image_top_azimuth_deg=top_deg)
    theirs = RenderCamera(8, 12, 0.5, 200.0, zenith, azimuth, heading_deg=top_deg)
    for a, b in zip(mine.axes, theirs.axes, strict=True):
        assert a == pytest.approx(b, abs=1e-12)


def test_wp27_p1_the_heading_leaves_an_unturned_camera_exactly_as_it_was() -> None:
    right, up, _ = Camera(4, 4, 1.0, 100.0, 15.0, 40.0).axes
    north = np.array([0.0, 1.0, 0.0])
    forward = -Camera(4, 4, 1.0, 100.0, 15.0, 40.0).to_sensor
    expected = north - (north @ forward) * forward
    np.testing.assert_array_equal(up, expected / np.linalg.norm(expected))
    assert right @ up == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("value", [-1.0, 360.0, float("nan")])
def test_wp27_p1_a_heading_outside_the_compass_is_refused(value: float) -> None:
    with pytest.raises(ValidationError, match="image_top_azimuth_deg"):
        Acquisition(image_top_azimuth_deg=value)
