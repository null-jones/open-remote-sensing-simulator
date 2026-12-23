"""WP-1.7d: the error of a kernel on the pixel image, which the slanted edge cannot see.

Oracle and method: ``validation/l4/blur_aliasing.py`` (exact Fourier reference on a fine grid).
"""

from __future__ import annotations

import numpy as np
from validation.l4.blur_aliasing import errors, kernel_on, sampled, scenes, sigma_px

from orss.instrument import BlurModel


def test_the_error_of_a_sharp_sensor_is_aliasing_and_stays_below_the_documented_size() -> None:
    """MTF 0.8 at Nyquist, rectangles down to 0.7 pixel: single pixels are off by 5 to 10 % of
    the contrast (docs/science/physics/instrument.md says up to 8 %), rms 1 %; rendering 2x finer
    lowers the rms."""
    found = errors(scenes()["random shapes"], 0.8)
    rms, largest = found["kernel"]
    assert 0.005 < rms < 0.015
    assert 0.04 < largest < 0.10
    assert rms < 0.6 * found["none"][0]
    assert found["2x finer"][0] < 0.9 * rms


def test_without_detail_finer_than_two_pixels_there_is_no_such_error() -> None:
    """The cause: the same kernel on a scene of waves below Nyquist agrees with the reference
    to the kernel's own tolerance (0.03 of an amplitude of 0.25, under 0.01)."""
    at = (np.arange(48 * 8) + 0.5) / 8
    x, y = np.meshgrid(at, at)
    scene = 0.5 + 0.25 * np.sin(2 * np.pi * 14 * x / 48) * np.cos(2 * np.pi * 9 * y / 48)
    sigma = sigma_px(0.8)

    def optics(fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2)))

    model = BlurModel(sigma_across_px=sigma, sigma_along_px=sigma)
    image = kernel_on(sampled(scene, 1, None), model)
    assert np.abs(image - sampled(scene, 1, optics)).max() < 0.01
