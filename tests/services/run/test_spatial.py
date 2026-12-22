"""WP-1.7d step 2: the frame inside the traced image, and digital numbers of blurred light."""

from __future__ import annotations

import numpy as np
import pytest

from orss.core import SpectralGrid
from orss.instrument import (
    band_photon_radiance,
    band_set_from_spec,
    blur_from_sensor,
    detector_parameters_from_spec,
    simulate_dn,
)
from orss.instrument.spec import SensorSpec
from orss.services.run.renderer import Window
from orss.services.run.spatial import Frame, blur_bands, blur_noise, detect_blurred


def sensor(native: float | None, blur: dict | None = None) -> SensorSpec:  # type: ignore[type-arg]
    bands = [
        {"id": "a", "center_nm": 500.0, "fwhm_nm": 40.0},
        {"id": "b", "center_nm": 600.0, "fwhm_nm": 40.0},
    ]
    if native:
        bands[1]["native_gsd_m"] = native
    return SensorSpec.model_validate(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {"type": "list", "items": bands},
            "camera": {"type": "gsd", "gsd_m": 1.0, "swath_m": 8.0},
            "platform": {"altitude_m": 1000.0},
            "detector": {"integration_time_s": 0.0005},
            "optics": {"aperture_diameter_mm": 30.0, **({"blur": blur} if blur else {})},
        }
    )


def test_a_tiles_frame_part() -> None:
    frame = Frame(10, 20, 3)
    assert frame.part(Window(0, 0, 3, 8)) is None
    assert frame.part(Window(13, 0, 3, 8)) is None
    where, within = frame.part(Window(0, 0, 8, 8))  # type: ignore[misc]
    assert where == Window(0, 0, 5, 5)
    assert within == (slice(3, 8), slice(3, 8))
    where, within = frame.part(Window(8, 16, 8, 10))  # type: ignore[misc]
    assert where == Window(5, 13, 5, 7)
    assert within == (slice(0, 5), slice(0, 7))


def test_bright_beside_dark_stays_between_the_two() -> None:
    blur = blur_from_sensor(
        sensor(None, {"type": "parts", "smear_px": 1.0}),
        image_gsd_m=1.0,
        full_gsd_m=1.0,
        altitude_m=1000.0,
    )
    frame = Frame(8, 8, blur.margin(8, 8))
    size = 8 + 2 * frame.margin
    traced = np.zeros((size, size, 2), np.float32)
    traced[: size // 2] = 1.0
    out = np.empty((8, 8, 2))
    blur_bands(blur, traced, out, frame)
    assert out.min() >= 0.0
    assert out.max() <= 1.0 + 1e-12


@pytest.mark.parametrize("native", [None, 2.0])
def test_digital_numbers_of_bands(native: float | None) -> None:
    """Without coarser bands the noise is the unblurred run's, bit for bit. A 2 m band reads
    once per 2 x 2 block, with four times the light (tolerance: 1.5 % covers the noise of
    16 readings of some 1e4 electrons at |z| < 5)."""
    grid = SpectralGrid(np.arange(440.0, 661.0, 5.0))
    spec = sensor(native)
    band_set = band_set_from_spec(spec, grid)
    detector = detector_parameters_from_spec(spec)
    radiance = np.full((8, 8, grid.size), 0.0002)
    photons = band_photon_radiance(radiance, grid, band_set)
    blur = blur_from_sensor(spec, image_gsd_m=1.0, full_gsd_m=1.0, altitude_m=1000.0)
    plain = simulate_dn(radiance, grid, band_set, detector, np.random.SeedSequence([5, 0x444E]))
    dn = np.empty((8, 8, 2), plain.dn.dtype)
    saturated = np.empty((8, 8, 2), bool)
    detect_blurred(blur, photons, band_set, detector, 5, dn, saturated, 3)
    assert not saturated.any()
    if native is None:
        np.testing.assert_array_equal(dn, plain.dn)
        return
    b = dn[:, :, 1]
    np.testing.assert_array_equal(b, np.repeat(np.repeat(b[::2, ::2], 2, 0), 2, 1))
    assert len(np.unique(b)) > 1
    signal = dn.astype(float) - detector.bias_dn
    assert signal[:, :, 1].mean() == pytest.approx(
        4 * (plain.dn[:, :, 1].astype(float) - detector.bias_dn).mean(), rel=0.015
    )


def test_each_noise_estimate_is_blurred_as_the_band_nearest_its_wavelength() -> None:
    """Band a (500 nm) has no blur, band b (600 nm) a smear: an impulse at 590 nm is spread as
    band b, one at 510 nm stays."""
    parts = {"type": "parts", "bands": {"b": {"smear_px": 1.0}}}
    blur = blur_from_sensor(sensor(None, parts), image_gsd_m=1.0, full_gsd_m=1.0, altitude_m=1000.0)
    frame = Frame(8, 8, blur.margin(8, 8))
    size = 8 + 2 * frame.margin
    traced = np.zeros((size, size, 1, 1, 2))
    traced[frame.margin + 4, frame.margin + 4] = 1.0
    out = np.empty((8, 8, 1, 1, 2))
    blur_noise(blur, traced, (510.0, 590.0), np.array([500.0, 600.0]), frame, out)
    assert out[4, 4, 0, 0, 0] == 1.0
    assert out[4, 4, 0, 0, 1] < 0.9
    assert out[:, :, 0, 0, 1].sum() == pytest.approx(1.0, rel=1e-12)


def test_a_coarse_bands_noise_is_not_the_fine_bands_again() -> None:
    """Bands alike but for the pixel size: the noise of one reading per 2 x 2 block is
    independent of the fine band's (correlation of 1024 pairs: standard error 0.03)."""
    grid = SpectralGrid(np.arange(440.0, 661.0, 5.0))
    spec = sensor(2.0)
    band_set = band_set_from_spec(spec, grid)
    detector = detector_parameters_from_spec(spec)
    photons = band_photon_radiance(np.full((64, 64, grid.size), 0.0002), grid, band_set)
    blur = blur_from_sensor(spec, image_gsd_m=1.0, full_gsd_m=1.0, altitude_m=1000.0)
    dn = np.empty((64, 64, 2), np.uint16)
    detect_blurred(blur, photons, band_set, detector, 5, dn, np.empty((64, 64, 2), bool), 64)
    coarse = dn[::2, ::2, 1].astype(float).ravel()
    fine = dn[:32, :32, 0].astype(float).ravel()
    assert abs(np.corrcoef(coarse, fine)[0, 1]) < 0.16
