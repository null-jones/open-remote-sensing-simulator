"""WP-1.7d step 2: the sensor document's blur, resolved for an image and applied."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError, SpecValidationError
from orss.instrument import (
    BlurModel,
    BlurStatementError,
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


#: MTF at Nyquist (across, along) the presets must hold, from the documents they cite: ESA DQR
#: issue 128, Table 9 (2025) for Sentinel-2; the edge slope fit for Landsat 8.
PUBLISHED = {
    "sentinel2a_msi": {"b01": (0.28, 0.38), "b05": (0.41, 0.29), "b09": (0.28, 0.37),
                       "b12": (0.23, 0.18), "b10": (0.38, 0.38)},
    "sentinel2b_msi": {"b02": (0.39, 0.31), "b8a": (0.34, 0.28), "b11": (0.21, 0.19)},
    "sentinel2c_msi": {"b04": (0.29, 0.22), "b08": (0.26, 0.17), "b07": (0.39, 0.27)},
    "landsat8_oli": {"b04": (0.41, 0.40), "b08": (0.41, 0.51), "b09": (0.41, 0.40)},
}  # fmt: skip


@pytest.mark.parametrize("preset", [*PUBLISHED, "generic_vnir_swir_10nm"])
def test_the_presets_state_the_published_values_and_do_not_warn(preset: str) -> None:
    sensor = load_preset("sensor", preset)
    assert isinstance(sensor, SensorSpec)
    gsd = getattr(sensor.camera, "gsd_m", None) or 1.0
    blur = blur_from_sensor(
        sensor, image_gsd_m=gsd, full_gsd_m=gsd, altitude_m=sensor.platform.altitude_m
    )
    ids = [b.id for b in sensor.band_table()]
    assert blur.notes(ids) == ()
    assert blur.kernels.min() >= 0.0
    stated = dict(zip(ids, blur.mtf_at_native_nyquist_stated(), strict=True))
    for band, pair in PUBLISHED.get(preset, {}).items():
        assert stated[band] == pytest.approx(pair, rel=1e-9, abs=0), band


def test_the_reached_mtf_is_stated_and_a_tolerance_of_the_document_warns() -> None:
    """Sentinel-2A's 10 m bands: the image is about 0.055 off, sharper at Nyquist: below the
    default limit of 0.06, above a document's 0.02."""
    sensor = load_preset("sensor", "sentinel2a_msi")
    assert isinstance(sensor, SensorSpec)
    ids = [b.id for b in sensor.band_table()]
    at = {"image_gsd_m": 10.0, "full_gsd_m": 10.0, "altitude_m": 786_000.0}
    blur = blur_from_sensor(sensor, **at)  # type: ignore[arg-type]
    assert blur.unreached(ids) is None
    assert all(t.startswith("MTF at Nyquist, stated blur ") for t in blur.reached(ids))
    data = sensor.model_dump(mode="json")
    data["optics"]["blur"]["mtf_tolerance"] = 0.02
    strict = blur_from_sensor(SensorSpec.model_validate(data), **at)  # type: ignore[arg-type]
    text = strict.unreached(ids)
    assert text is not None
    assert text.startswith("Bands b02, b03, b04, b05")
    assert "sharper than stated: MTF 0.3" in text or "off the stated blur" in text
    assert "mtf_tolerance 0.02" in text


def test_the_warning_names_the_axis_that_is_furthest_off() -> None:
    """Along track is stated far below what non-negative taps give; across is not."""
    stated = {"type": "mtf_at_nyquist", "across_track": 0.6, "along_track": 0.25}
    blur = resolve(document({**stated, "mtf_tolerance": 0.02}))
    text = blur.unreached(["a", "b"])
    assert text is not None
    assert text.startswith("Every band is sharper than stated: MTF 0.")
    assert "instead of 0.25" in text
    of_parts = resolve(document({"type": "parts", "gaussian_px": 0.4, "mtf_tolerance": 0}))
    preview = resolve(document(stated | {"mtf_tolerance": 0}), image_gsd_m=20.0)
    for blur in (of_parts, preview):
        assert "the stated blur" in str(blur.unreached(["a", "b"]))


def test_widths_are_those_of_the_bands_own_pixel_and_diffraction_of_the_images() -> None:
    """A 30 m band on a 10 m grid: widths three times as wide in image pixels; the diffraction
    cut-off is D IFOV / lambda with the *image* pixel (0.1 m x 10/500000 / 800 nm = 2.5)."""
    parts = {"type": "parts", "diffraction": True, "gaussian_px": 0.2, "jitter_px": 0.1,
             "smear_px": 0.5}  # fmt: skip
    model = resolve(document(parts, native_gsd_m=30.0)).models[1]
    got = (model.sigma_across_px, model.jitter_px, model.smear_px, model.cutoff_cyc_px)
    assert got == pytest.approx((0.6, 0.3, 1.5, 2.5), rel=1e-12)


def test_a_coarse_bands_recorded_pixel_is_the_one_used_and_blocks_complete_the_margin() -> None:
    blur = resolve(document({"type": "parts"}, native_gsd_m=60.0), image_gsd_m=25.0)
    assert blur.native_gsd_m == (25.0, 50.0)  # not the 60 m asked for
    coarse = resolve(document({"type": "parts"}, native_gsd_m=30.0))
    # rows are a multiple of 3, columns are not: the last blocks of columns need 2 more
    assert coarse.margin(9, 7) == 2
    assert coarse.margin(7, 9) == 2
    assert coarse.margin(9, 9) == 0


def test_a_stated_mtf_beyond_pixel_and_aperture_is_said() -> None:
    """D = 0.5 mm, 500 nm, 10 m at 500 km: cut-off 0.02 cycles per pixel, nothing left at
    Nyquist."""
    data = document({"type": "mtf_at_nyquist", "across_track": 0.6, "along_track": 0.6})
    data["optics"]["aperture_diameter_mm"] = 0.5
    blur = resolve(data)
    assert blur.beyond_aperture == ("a", "b")
    assert "diffraction" in blur.notes(["a", "b"])[-1]


def test_too_wide_a_blur_names_the_band_and_its_field() -> None:
    parts = {"type": "parts", "gaussian_px": 0.5, "bands": {"b": {"gaussian_px": 3.0}}}
    with pytest.raises(BlurStatementError, match=r"band b: .*Gaussian is 9 ") as caught:
        resolve(document(parts, native_gsd_m=30.0))
    assert caught.value.pointer == "/optics/blur/bands/b"
    sensor = SensorSpec.model_validate(document(native_gsd_m=20.0))
    with pytest.raises(BlurStatementError, match="whole multiple") as native:
        blur_from_sensor(sensor, image_gsd_m=8.0, full_gsd_m=8.0, altitude_m=1000.0)
    assert native.value.pointer == "/bands/items/1/native_gsd_m"


def test_diffraction_in_one_bands_entry_needs_an_aperture_too() -> None:
    data = document({"type": "parts", "bands": {"b": {"diffraction": True}}})
    del data["optics"]["aperture_diameter_mm"]
    with pytest.raises((SpecValidationError, ValueError), match="aperture_diameter_mm"):
        SensorSpec.model_validate(data)


def test_many_values_are_told_as_ranges_and_no_blur_not_at_all() -> None:
    sensor = load_preset("sensor", "generic_vnir_swir_10nm")
    assert isinstance(sensor, SensorSpec)
    ids = [b.id for b in sensor.band_table()]
    blur = blur_from_sensor(sensor, image_gsd_m=1.0, full_gsd_m=1.0, altitude_m=1000.0)
    (line,) = blur.reached(ids)
    assert " to " in line
    assert "every band" in line
    assert resolve(document()).reached(["a", "b"]) == ()
    (note,) = resolve(document()).notes(["a", "b"])
    assert "no optical blur or motion is stated" in note


def test_the_error_of_a_coarse_band_is_judged_up_to_its_own_nyquist() -> None:
    """A 20 m band on a 10 m grid: |K - H| times the block's sinc up to 0.25 cycles per image
    pixel, computed here from the taps."""
    stated = {"type": "mtf_at_nyquist", "across_track": 0.5, "along_track": 0.5}
    blur = resolve(document(stated, native_gsd_m=20.0))
    kernel, model = blur.kernels[1], blur.models[1]
    taps = np.arange(kernel.shape[0]) - kernel.shape[0] // 2
    f = np.linspace(0.0, 0.25, 101)
    wave = np.cos(2 * np.pi * f[:, None] * taps)
    had = wave @ kernel @ wave.T
    wanted = model.blur_mtf(f[None, :], f[:, None])
    window = np.abs(np.sinc(2 * f))
    worst = (np.abs(had - wanted) * window[:, None] * window[None, :]).max()
    assert blur.mtf_errors()[1] == pytest.approx(worst, rel=0.02, abs=1e-4)


def test_bands_whose_optical_blur_is_not_stated_are_named() -> None:
    parts = {"type": "parts", "gaussian_px": 1.0, "bands": {"b": None}}
    (note,) = resolve(document(parts)).notes(["a", "b"])
    assert note.startswith("the optical blur of band b is not stated")
