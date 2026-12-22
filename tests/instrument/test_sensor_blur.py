"""WP-1.7d step 2: the sensor document's blur, resolved for an image and applied."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError, SpecValidationError
from orss.instrument import (
    BlurModel,
    block_mean,
    block_repeat,
    blur_from_sensor,
    gaussian_sigma_for_mtf_px,
)
from orss.instrument.spec import SensorSpec
from orss.services.specs.presets import load_preset


def document(blur: Any = None, **band: Any) -> dict[str, Any]:
    optics: dict[str, Any] = {"aperture_diameter_mm": 100.0}
    if blur is not None:
        optics["blur"] = blur
    return {
        "kind": "sensor",
        "schema_version": 0,
        "bands": {
            "type": "list",
            "items": [
                {"id": "a", "center_nm": 500.0, "fwhm_nm": 20.0},
                {"id": "b", "center_nm": 800.0, "fwhm_nm": 20.0, **band},
            ],
        },
        "camera": {"type": "gsd", "gsd_m": 10.0, "swath_m": 500.0},
        "platform": {"altitude_m": 500_000.0},
        "optics": optics,
    }


def resolve(data: dict[str, Any], image_gsd_m: float = 10.0) -> Any:
    sensor = SensorSpec.model_validate(data)
    return blur_from_sensor(sensor, image_gsd_m=image_gsd_m, full_gsd_m=10.0, altitude_m=500_000.0)


def test_no_blur_is_the_identity_and_every_band_is_unknown() -> None:
    blur = resolve(document())
    assert blur.is_identity
    assert blur.margin(50, 50) == 0
    assert blur.optics_unknown == ("a", "b")


def test_a_stated_mtf_is_at_each_bands_own_nyquist_with_its_own_pixel() -> None:
    """A 20 m band on a 10 m grid: the Gaussian is twice as wide in image pixels, and the block
    average makes the native footprint."""
    stated = {"type": "mtf_at_nyquist", "across_track": 0.25, "along_track": 0.3}
    blur = resolve(document(stated, native_gsd_m=20.0))
    across = gaussian_sigma_for_mtf_px(0.25)
    assert blur.blocks == (1, 2)
    assert blur.native_gsd_m == (10.0, 20.0)
    assert blur.models[0].sigma_across_px == pytest.approx(across, rel=1e-12)
    assert blur.models[1].sigma_across_px == pytest.approx(2 * across, rel=1e-12)
    assert blur.models[1].sigma_along_px == pytest.approx(
        2 * gaussian_sigma_for_mtf_px(0.3), rel=1e-12
    )
    assert blur.optics_unknown == ()


def test_parts_bands_replace_them_and_null_is_none() -> None:
    parts = {
        "type": "parts",
        "diffraction": True,
        "smear_px": 0.8,
        "bands": {"b": {"smear_px": 0.4}},
    }
    blur = resolve(document(parts))
    # nu_c = D * IFOV / lambda = 0.1 m * (10 / 500 000) / 500 nm = 4 cycles per pixel
    assert blur.models[0].cutoff_cyc_px == pytest.approx(4.0, rel=1e-12)
    assert blur.models[1] == BlurModel(smear_px=0.4)
    assert blur.optics_unknown == ("b",)
    none = resolve(document({**parts, "bands": {"b": None}}))
    assert none.models[1].is_identity


def test_a_preview_keeps_the_blurs_size_on_the_ground_and_says_what_it_rounds() -> None:
    parts = {"type": "parts", "gaussian_px": 0.6}
    blur = resolve(document(parts, native_gsd_m=60.0), image_gsd_m=25.0)
    assert blur.models[0].sigma_across_px == pytest.approx(0.6 * 10 / 25, rel=1e-12)
    assert blur.models[1].sigma_across_px == pytest.approx(0.6 * 60 / 25, rel=1e-12)
    assert blur.blocks == (1, 2)
    assert blur.rounded == ("b",)


@pytest.mark.parametrize(
    ("data", "path"),
    [
        (document(native_gsd_m=25.0), "native_gsd_m"),
        (document(native_gsd_m=5.0), "native_gsd_m"),
        (document({"type": "parts", "bands": {"z": None}}), "bands.z"),
        (document({"type": "mtf_at_nyquist", "across_track": 0.7, "along_track": 0.2}), "across"),
    ],
)
def test_what_a_document_cannot_say_is_refused_with_its_path(
    data: dict[str, Any], path: str
) -> None:
    with pytest.raises((SpecValidationError, ValueError), match=path):
        SensorSpec.model_validate(data)


def test_diffraction_needs_an_aperture() -> None:
    data = document({"type": "parts", "diffraction": True})
    del data["optics"]["aperture_diameter_mm"]
    with pytest.raises((SpecValidationError, ValueError), match="aperture_diameter_mm"):
        SensorSpec.model_validate(data)


def test_a_framing_cameras_native_size_is_checked_against_its_pixel_at_altitude() -> None:
    data = document(native_gsd_m=20.0)
    sensor = SensorSpec.model_validate(data)
    with pytest.raises(InvalidInstrumentParameterError, match="whole multiple"):
        blur_from_sensor(sensor, image_gsd_m=8.0, full_gsd_m=8.0, altitude_m=1000.0)


def test_block_mean_and_repeat() -> None:
    image = np.arange(24.0).reshape(4, 6)
    means = block_mean(image, 2)
    assert means.tolist() == [[3.5, 5.5, 7.5], [15.5, 17.5, 19.5]]
    assert block_repeat(means, 2, 3, 5).tolist() == [
        [3.5, 3.5, 5.5, 5.5, 7.5],
        [3.5, 3.5, 5.5, 5.5, 7.5],
        [15.5, 15.5, 17.5, 17.5, 19.5],
    ]
    with pytest.raises(InstrumentShapeError):
        block_mean(image, 4)


def test_coarse_bands_are_whole_blocks_from_the_top_left_and_do_not_shift() -> None:
    """A ramp: a symmetric blur and a block mean keep it, so each block holds the ramp's value
    at the block's middle; the frame (10 x 7) is not a multiple of 3."""
    stated = {"type": "parts", "gaussian_px": 0.3}
    blur = resolve(document(stated, native_gsd_m=30.0))
    rows, cols = 10, 7
    margin = blur.margin(rows, cols)
    assert margin >= blur.half_width + 2
    x = np.arange(-margin, cols + margin, dtype=float)
    images = np.broadcast_to(x[None, :, None], (rows + 2 * margin, x.size, 2))
    out = blur.apply(images, rows, cols, [0, 1])
    assert out.shape == (rows, cols, 2)
    np.testing.assert_allclose(out[0, :, 0], np.arange(cols), atol=1e-9)
    np.testing.assert_allclose(out[0, :, 1], [1, 1, 1, 4, 4, 4, 7], atol=1e-9)
    assert (out[:, :, 1] == out[0:1, :, 1]).all()
    with pytest.raises(InstrumentShapeError):
        blur.apply(images[1:], rows, cols, [0, 1])


@pytest.mark.parametrize(
    "preset", ["sentinel2a_msi", "sentinel2b_msi", "sentinel2c_msi", "landsat8_oli"]
)
def test_the_real_sensor_presets_state_what_is_known(preset: str) -> None:
    sensor = load_preset("sensor", preset)
    assert isinstance(sensor, SensorSpec)
    gsd = sensor.camera.gsd_m  # type: ignore[union-attr]
    blur = blur_from_sensor(
        sensor, image_gsd_m=gsd, full_gsd_m=gsd, altitude_m=sensor.platform.altitude_m
    )
    by_id = dict(zip([b.id for b in sensor.band_table()], blur.blocks, strict=True))
    if preset == "landsat8_oli":
        assert set(by_id.values()) == {1}
        assert len(blur.optics_unknown) == 9
        assert blur.models[[b.id for b in sensor.band_table()].index("b08")].smear_px == 0.425
    else:
        assert [by_id[b] for b in ("b02", "b05", "b01")] == [1, 2, 6]
        assert sorted(blur.optics_unknown) == ["b01", "b09", "b10"]


def test_the_reached_mtf_is_stated_and_a_preset_does_not_warn() -> None:
    """Sentinel-2's 0.25 on 10 m pixels: the image has about 0.31 at Nyquist, 0.055 off the
    curve: below the default limit of 0.06, above a document's 0.02. No tap is negative."""
    sensor = load_preset("sensor", "sentinel2a_msi")
    assert isinstance(sensor, SensorSpec)
    ids = [b.id for b in sensor.band_table()]
    at = {"image_gsd_m": 10.0, "full_gsd_m": 10.0, "altitude_m": 786_000.0}
    blur = blur_from_sensor(sensor, **at)  # type: ignore[arg-type]
    assert blur.unreached(ids) is None
    sharp, coarse = blur.reached(ids)
    assert "stated 0.25, in the image 0.3" in sharp
    assert "bands b02, b03, b04, b08" in sharp
    assert "stated 0.25, in the image 0.25" in coarse
    assert min(k.min() for k in blur.kernels) >= 0.0
    data = sensor.model_dump(mode="json")
    data["optics"]["blur"]["mtf_tolerance"] = 0.02
    strict = blur_from_sensor(SensorSpec.model_validate(data), **at)  # type: ignore[arg-type]
    text = strict.unreached(ids)
    assert text is not None
    assert "bands b02, b03, b04, b08" in text
    assert "limit 0.02" in text


def test_many_values_are_told_as_ranges_and_no_blur_not_at_all() -> None:
    sensor = load_preset("sensor", "generic_vnir_swir_10nm")
    assert isinstance(sensor, SensorSpec)
    ids = [b.id for b in sensor.band_table()]
    blur = blur_from_sensor(sensor, image_gsd_m=1.0, full_gsd_m=1.0, altitude_m=1000.0)
    (line,) = blur.reached(ids)
    assert " to " in line
    assert "every band" in line
    assert resolve(document()).reached(["a", "b"]) == ()
