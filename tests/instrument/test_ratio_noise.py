"""CR-7: noise stated as a signal-to-noise ratio at a reference radiance."""

from typing import Any

import numpy as np
import pytest

from orss.errors import InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument import RatioNoise, ratio_noise_from_spec, simulate_ratio_dn, streams
from orss.instrument.spec import SensorSpec
from orss.services.specs.presets import load_preset
from orss.specs.hashing import INPUT_HASH, hashed_form

SENTINEL2 = ["sentinel2a_msi", "sentinel2b_msi", "sentinel2c_msi"]
PRESETS = [*SENTINEL2, "landsat8_oli"]
RENDERS = 16
#: pixels of one render: rows x columns, more than one column group wide
SHAPE = (100, 300)


def document(**noise: Any) -> dict[str, Any]:
    entry = {"reference_radiance_w_m2_sr_nm": 0.1, "snr": 200.0}
    return {
        "kind": "sensor",
        "schema_version": 0,
        "bands": {
            "type": "list",
            "items": [
                {"id": "b1", "center_nm": 500, "fwhm_nm": 20},
                {"id": "b2", "center_nm": 800, "fwhm_nm": 20},
            ],
        },
        "camera": {"type": "gsd", "gsd_m": 10, "swath_m": 100},
        "platform": {"altitude_m": 500_000},
        "noise": {
            "type": "signal_to_noise",
            "fixed_share": 0.25,
            "bands": {"b1": entry, "b2": entry},
            "digital_numbers": {
                "type": "toa_reflectance",
                "bit_depth": 16,
                "dn_per_unit_reflectance": 10000,
                "offset_dn": 1000,
            },
            **noise,
        },
    }


def renders(noise: RatioNoise, radiance: np.ndarray, per_radiance: np.ndarray) -> np.ndarray:
    """``(RENDERS, pixels, bands)`` radiance recovered from the DN of independent renders of a
    flat scene."""
    found = []
    for seed in np.random.SeedSequence(20261228).spawn(RENDERS):
        dn, saturated = simulate_ratio_dn(
            np.broadcast_to(radiance, (*SHAPE, radiance.size)), noise, per_radiance, seed
        )
        assert not saturated.any()
        per_dn = 1 / (noise.dn_per_unit_reflectance * per_radiance)
        found.append(
            ((dn.astype(np.float64) - noise.offset_dn) * per_dn).reshape(-1, radiance.size)
        )
    return np.stack(found)


def z_of(values: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """z-score of the mean over renders (axis 0) against ``expected``."""
    standard_error = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
    return (values.mean(axis=0) - expected) / standard_error


def with_rounding(noise: RatioNoise, radiance: np.ndarray, per_radiance: np.ndarray) -> np.ndarray:
    """The expected standard deviation of the radiance read back from the DN: the model's and
    the rounding to whole DN (Sheppard, 1/12 DN^2)."""
    step = 1 / (noise.dn_per_unit_reflectance * per_radiance)
    return np.sqrt(noise.noise_std_w_m2_sr_nm(radiance) ** 2 + step**2 / 12)


@pytest.mark.parametrize("preset", PRESETS)
def test_ac3_a_flat_scene_at_the_reference_radiance_gives_the_stated_ratio(preset: str) -> None:
    """Every band of every preset with noise: mean over standard deviation, 16 renders of
    30 000 pixels, |z| < 5. The expected value includes the rounding to whole DN, which lowers
    the ratio by under 2 %."""
    noise = ratio_noise_from_spec(load_preset("sensor", preset))
    reference = noise.reference_radiance_w_m2_sr_nm
    per_radiance = 0.3 / reference  # a reflectance of 0.3 at the reference radiance
    found = renders(noise, reference, per_radiance)
    ratio = found.mean(axis=1) / found.std(axis=1, ddof=1)
    expected = reference / with_rounding(noise, reference, per_radiance)
    assert np.all(np.abs(z_of(ratio, expected)) < 5)
    assert np.all(expected > 0.98 * noise.snr)
    assert np.all(expected <= noise.snr)


@pytest.mark.parametrize("times", [0.1, 1.0, 5.0])
def test_ac2_noise_grows_as_shot_plus_fixed(times: float) -> None:
    """The variance is s + (1 - s) x times the reference's, at a tenth, once and five times the
    reference radiance, for s = 0, 1/3 and 1; |z| < 5."""
    noise = ratio_noise_from_spec(
        SensorSpec.model_validate(
            document(
                bands={
                    "b1": {"reference_radiance_w_m2_sr_nm": 0.1, "snr": 100, "fixed_share": 0},
                    "b2": {"reference_radiance_w_m2_sr_nm": 0.1, "snr": 100, "fixed_share": 1},
                }
            )
        )
    )
    third = RatioNoise(
        np.array([0.1]), np.array([100.0]), np.array([1 / 3]), 16, 10_000, 1000, True
    )
    for model in (noise, third):
        radiance = times * model.reference_radiance_w_m2_sr_nm
        per_radiance = np.full(radiance.size, 3.0)
        found = renders(model, radiance, per_radiance)
        variance = found.var(axis=1, ddof=1)
        expected = with_rounding(model, radiance, per_radiance) ** 2
        assert np.all(np.abs(z_of(variance, expected)) < 5)
        assert np.all(np.abs(z_of(found.mean(axis=1), radiance)) < 5)
    share = np.array([0.0, 1.0])
    stated = 0.1 / 100 * np.sqrt(share + (1 - share) * times)
    assert noise.noise_std_w_m2_sr_nm(np.full(2, 0.1 * times)) == pytest.approx(
        stated, rel=1e-12, abs=0
    )


def test_ac2_the_ratio_of_a_third_fixed_at_a_tenth_and_five_times_the_reference() -> None:
    """The stated effect of the assumed split: 0.158 and 2.61 times the reference ratio."""
    noise = ratio_noise_from_spec(load_preset("sensor", "sentinel2a_msi")).select([0])  # b01
    reference = noise.reference_radiance_w_m2_sr_nm
    for times, effect in ((0.1, 0.1582), (5.0, 2.611)):
        ratio = times * reference / noise.noise_std_w_m2_sr_nm(times * reference)
        assert ratio / noise.snr == pytest.approx(effect, rel=1e-3, abs=0)


@pytest.mark.parametrize("preset", SENTINEL2)
def test_ac4_sentinel2_digital_numbers_are_level_1c(preset: str) -> None:
    """16 bits, reflectance x 10000 + 1000, 0 no data, 65535 saturated; the detector stays 12."""
    spec = load_preset("sensor", preset)
    assert (spec.dn_bit_depth, spec.detector.bit_depth) == (16, 12)
    noise = ratio_noise_from_spec(spec)
    bright = noise.reference_radiance_w_m2_sr_nm
    quiet = RatioNoise(bright, np.full(13, 1e5), np.zeros(13), 16, 10_000, noise.offset_dn, True)
    radiance = np.stack([0 * bright, bright, 100 * bright, np.full(13, np.nan)])[:, None, :]
    dn, saturated = simulate_ratio_dn(radiance, quiet, 0.25 / bright, 1)
    assert dn.dtype == np.uint16
    assert np.all(dn[0] == 1000)
    assert np.all(np.abs(dn[1].astype(int) - 3500) <= 1)  # noise 0.03 DN, rounding
    assert np.all(dn[2] == 65535)
    assert saturated[2].all()
    assert not saturated[:2].any()
    assert np.all(dn[3] == 0)


def test_ac4_landsat8_digital_numbers_are_level_1() -> None:
    """16 bits, reflectance without sun angle = 0.00002 DN - 0.1."""
    spec = load_preset("sensor", "landsat8_oli")
    noise = ratio_noise_from_spec(spec)
    assert (spec.dn_bit_depth, spec.detector.bit_depth) == (16, 12)
    assert (noise.dn_per_unit_reflectance, noise.offset_dn) == (50_000, 5000)
    assert noise.sun_zenith_in_reflectance is False
    assert 1 / noise.dn_per_unit_reflectance == pytest.approx(2e-5, rel=1e-12, abs=0)
    assert -noise.offset_dn / noise.dn_per_unit_reflectance == pytest.approx(-0.1, rel=1e-12)


#: ESA, Sentinel-2 Data Quality Report, October 2026, Table 8: reference radiance
#: (W m-2 sr-1 um-1) and the ratios of S2A, S2B and S2C; then the band's sampling (m) and the
#: fixed shares of S2A, S2B and S2C (None: the preset's third), worked from the dark signal of
#: Gascon et al. 2017 and each unit's gains (preset comments).
SENTINEL2_TABLE = {
    "b01": (129, 1365, 1325, 1430, 60, None, None, None),
    "b02": (128, 206, 208, 220, 10, 0.05, 0.05, 0.05),
    "b03": (128, 235, 236, 235, 10, 0.05, 0.05, 0.05),
    "b04": (108, 219, 225, 240, 10, 0.05, 0.05, 0.06),
    "b05": (74.5, 243, 242, 264, 20, 0.10, 0.10, 0.12),
    "b06": (68, 212, 217, 254, 20, 0.10, 0.10, 0.15),
    "b07": (67, 221, 226, 262, 20, 0.13, 0.13, 0.19),
    "b08": (103, 213, 225, 235, 10, 0.03, 0.03, 0.03),
    "b8a": (52.5, 156, 166, 179, 20, 0.08, 0.08, 0.11),
    "b09": (9, 215, 231, 273, 60, None, None, None),
    "b10": (6, 384, 394, 452, 60, None, None, None),
    "b11": (4, 157, 164, 182, 20, 0.89, 0.88, 1.0),
    "b12": (1.7, 165, 169, 183, 20, 0.60, 0.60, 0.74),
}
#: Morfitt et al. 2015: typical radiance (Table 1, W m-2 sr-1 um-1), a and b of the noise
#: variance (Table 3), measured ratio (Table 4), measured pixel (m).
LANDSAT8_TABLE = {
    "b01": (40, 0.012, 0.00042, 237, 30),
    "b02": (40, 0.0082, 0.000094, 367, 30),
    "b03": (30, 0.0073, 0.000089, 304, 30),
    "b04": (22, 0.0071, 0.00011, 227, 30),
    "b05": (14, 0.0032, 0.00012, 201, 30),
    "b06": (4.0, 0.00013, 0.000026, 267, 30),
    "b07": (1.7, 0.000011, 0.0000091, 327, 30),
    "b08": (23, 0.0078, 0.00069, 148, 15),
    "b09": (6.0, 0.00059, 0.00014, 160, 30),
}


@pytest.mark.parametrize("unit", [0, 1, 2], ids=["s2a", "s2b", "s2c"])
def test_ac5_every_sentinel2_figure_is_the_published_one(unit: int) -> None:
    spec = load_preset("sensor", SENTINEL2[unit])
    stated = spec.noise
    assert stated is not None
    assert set(stated.bands) == set(SENTINEL2_TABLE)
    for band, row in SENTINEL2_TABLE.items():
        entry = stated.bands[band]
        assert entry.reference_radiance_w_m2_sr_nm == pytest.approx(row[0] / 1000, rel=1e-12, abs=0)
        assert entry.snr == row[1 + unit], band
        assert entry.pixel_size_m == row[4], band
        assert entry.fixed_share == row[5 + unit], band
    assert stated.fixed_share == pytest.approx(1 / 3, abs=0.001)


def test_ac5_every_landsat8_figure_is_the_published_one() -> None:
    stated = load_preset("sensor", "landsat8_oli").noise
    assert stated is not None
    assert set(stated.bands) == set(LANDSAT8_TABLE)
    for band, (typical, a, b, snr, pixel) in LANDSAT8_TABLE.items():
        entry = stated.bands[band]
        assert entry.reference_radiance_w_m2_sr_nm == pytest.approx(
            typical / 1000, rel=1e-12, abs=0
        )
        assert (entry.snr, entry.pixel_size_m) == (snr, pixel), band
        assert entry.fixed_share == pytest.approx(a / (a + b * typical), abs=0.001), band
        # the two published tables agree, to the two figures a and b are printed with
        assert entry.snr == pytest.approx(typical / np.sqrt(a + b * typical), rel=0.025), band


def test_ac5_legion_has_no_noise() -> None:
    legion = load_preset("sensor", "worldview_legion")
    assert legion.noise is None
    assert not legion.has_digital_numbers


def test_the_ratio_is_scaled_to_the_pixel_drawn() -> None:
    """Landsat's pan is measured on 15 m pixels and drawn on 30 m ones: four of them, so twice
    the ratio with the same share. A Sentinel-2 60 m band drawn on 10 m pixels: a sixth."""
    landsat = ratio_noise_from_spec(load_preset("sensor", "landsat8_oli"))
    bands = [b.id for b in load_preset("sensor", "landsat8_oli").band_table()]
    drawn = landsat.at_pixel_size([30.0] * 9)
    factor = drawn.snr / landsat.snr
    assert factor[bands.index("b08")] == pytest.approx(2, rel=1e-12)
    assert np.delete(factor, bands.index("b08")) == pytest.approx(np.ones(8), rel=1e-12)
    assert np.array_equal(drawn.fixed_share, landsat.fixed_share)
    sentinel = ratio_noise_from_spec(load_preset("sensor", "sentinel2a_msi"))
    assert sentinel.at_pixel_size([10.0] * 13).snr[0] == pytest.approx(1365 / 6, rel=1e-12)
    unstated = ratio_noise_from_spec(SensorSpec.model_validate(document()))
    assert np.array_equal(unstated.at_pixel_size([3.0, 7.0]).snr, unstated.snr)


def test_select_takes_every_figure_of_the_bands_asked_for() -> None:
    noise = ratio_noise_from_spec(load_preset("sensor", "sentinel2a_msi"))
    some = noise.select([12, 2])
    assert list(some.snr) == [165, 235]
    assert list(some.fixed_share) == [0.60, 0.05]
    assert list(some.pixel_size_m) == [20, 10]
    assert some.reference_radiance_w_m2_sr_nm == pytest.approx([0.0017, 0.128], rel=1e-12)


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0], ids=["shot", "both", "fixed"])
def test_noise_of_bands_pixels_and_frames_is_independent(share: float) -> None:
    """Correlation between the two bands, neighbouring columns, neighbouring rows, the two
    column groups and two frames: under 5 / sqrt(N)."""
    noise = RatioNoise(
        np.full(2, 0.1), np.full(2, 100.0), np.full(2, share), 16, 10_000, 1000, True
    )
    flat = np.full((200, 512, 2), 0.1)

    def drawn(frame: int) -> np.ndarray:
        dn, _ = simulate_ratio_dn(flat, noise, np.full(2, 3.0), 11, frame=frame)
        return dn.astype(np.float64)

    dn, other = drawn(0), drawn(1)
    pairs = {
        "bands": (dn[..., 0], dn[..., 1]),
        "columns": (dn[:, :-1, 0], dn[:, 1:, 0]),
        "rows": (dn[:-1, :, 0], dn[1:, :, 0]),
        "column groups": (dn[:, :256, 0], dn[:, 256:, 0]),
        "frames": (dn[..., 0], other[..., 0]),
    }
    for name, (first, second) in pairs.items():
        r = np.corrcoef(first.ravel(), second.ravel())[0, 1]
        assert abs(r) < 5 / np.sqrt(first.size), name


def test_the_streams_are_the_documented_ones() -> None:
    """The streams table of the instrument note: (ratio, frame, row, column group, component),
    Poisson on the shot component and the Gaussian on the read component."""
    noise = RatioNoise(np.array([0.1]), np.array([50.0]), np.array([0.5]), 16, 10_000, 1000, True)
    radiance = np.full((2, 300, 1), 0.08)
    dn, _ = simulate_ratio_dn(
        radiance, noise, np.array([3.0]), 5, frame=3, row_start=2, column_start=256
    )
    reference = (0.1 / 50) ** 2
    step, fixed = 0.5 * reference / 0.1, np.sqrt(0.5 * reference)
    root = streams.as_seed_sequence("noise_seed", 5)
    for row in range(2):
        for group, columns in streams.column_groups(300, 256):
            key = (streams.STREAM_RATIO, 3, 2 + row, group)
            values = radiance[row, columns]
            shot = streams.row_generator(root, *key, streams.COMPONENT_SHOT).poisson(values / step)
            read = streams.row_generator(root, *key, streams.COMPONENT_READ)
            noisy = shot * step + fixed * read.standard_normal(values.shape)
            expected = np.rint(noisy * 30_000 + 1000)
            assert np.array_equal(dn[row, columns], expected)


def test_every_stream_has_its_own_number() -> None:
    numbers = [v for k, v in vars(streams).items() if k.startswith("STREAM_")]
    assert len(numbers) == len(set(numbers)) >= 5


def test_the_ends_of_the_scale() -> None:
    """DN 0 is kept for no data, so a noisy zero reads 1; the largest DN itself is not
    saturated, one more is."""
    zero = RatioNoise(np.array([0.1]), np.array([10.0]), np.array([1.0]), 16, 10_000, 0, True)
    dn, _ = simulate_ratio_dn(np.zeros((4, 64, 1)), zero, np.ones(1), 2)
    assert dn.min() == 1
    # no noise to speak of (a millionth of the signal), so the number is the level itself
    exact = RatioNoise(np.array([0.1]), np.array([1e6]), np.array([1.0]), 16, 10_000, 0, True)
    radiance = np.full((1, 64, 1), 0.1)
    for level, over in ((65_535, False), (65_536, True)):
        dn, saturated = simulate_ratio_dn(radiance, exact, np.array([level / 1000]), 2)
        assert np.all(dn == 65_535)
        assert np.all(saturated == over)


def test_absurd_values_are_refused_by_name() -> None:
    entry = {"reference_radiance_w_m2_sr_nm": 1e-9, "snr": 1e5}
    with pytest.raises(Exception, match="too high for so small") as found:
        SensorSpec.model_validate(document(bands={"b1": entry, "b2": entry}))
    assert "/noise/bands/b1/snr" in str(found.value)
    tiny = {"reference_radiance_w_m2_sr_nm": 0.1, "snr": 1e-9}
    with pytest.raises(Exception, match="greater than or equal"):
        SensorSpec.model_validate(document(bands={"b1": tiny, "b2": tiny}))
    noise = ratio_noise_from_spec(SensorSpec.model_validate(document()))
    with pytest.raises(InvalidSignalError, match=r"noise\.bands"):
        simulate_ratio_dn(np.full((1, 1, 2), 1e15), noise, np.ones(2), 1)


def test_ac1_a_sensor_states_its_noise_instead_of_an_aperture() -> None:
    spec = SensorSpec.model_validate(document())
    assert spec.optics.aperture_diameter_mm is None
    assert spec.has_digital_numbers


@pytest.mark.parametrize(
    ("change", "path", "said"),
    [
        ({"optics": {"aperture_diameter_mm": 10}}, "optics.aperture_diameter_mm", "instead"),
        ({"detector": {"prnu_relative_std": 0.01}}, "detector.prnu_relative_std", "must be 0"),
    ],
)
def test_ac1_what_cannot_go_with_noise_is_named(change: dict, path: str, said: str) -> None:
    with pytest.raises(Exception, match=said) as found:
        SensorSpec.model_validate({**document(), **change})
    assert path.split(".")[-1] in str(found.value)


def test_ac1_every_band_needs_its_noise() -> None:
    entry = {"reference_radiance_w_m2_sr_nm": 0.1, "snr": 200}
    with pytest.raises(Exception, match="missing: b2"):
        SensorSpec.model_validate(document(bands={"b1": entry}))
    with pytest.raises(Exception, match="not a band of this sensor"):
        SensorSpec.model_validate(document(bands={"b1": entry, "b2": entry, "b3": entry}))
    broken = document()
    broken["noise"]["digital_numbers"]["offset_dn"] = 70_000
    with pytest.raises(Exception, match="largest 16-bit DN"):
        SensorSpec.model_validate(broken)


def test_ac6_noise_none_is_the_same_document_as_no_noise() -> None:
    plain = {k: v for k, v in document().items() if k != "noise"}
    absent = SensorSpec.model_validate(plain)
    none = SensorSpec.model_validate({**plain, "noise": "none"})
    assert none == absent
    assert hashed_form(none, INPUT_HASH) == hashed_form(absent, INPUT_HASH)
    assert "noise" not in hashed_form(absent, INPUT_HASH)
    with pytest.raises(InvalidInstrumentParameterError, match="states no noise"):
        ratio_noise_from_spec(absent)


def test_the_numbers_do_not_depend_on_the_tiles() -> None:
    noise = ratio_noise_from_spec(SensorSpec.model_validate(document()))
    radiance = np.random.default_rng(3).uniform(0.01, 0.2, (5, 600, 2))
    per_radiance = np.array([2.0, 3.0])
    whole, _ = simulate_ratio_dn(radiance, noise, per_radiance, 9)
    tile, _ = simulate_ratio_dn(
        radiance[2:4, 256:600], noise, per_radiance, 9, row_start=2, column_start=256
    )
    assert np.array_equal(tile, whole[2:4, 256:600])


def test_bad_radiance_is_refused() -> None:
    noise = ratio_noise_from_spec(SensorSpec.model_validate(document()))
    for value in (-0.1, np.inf):
        with pytest.raises(InvalidSignalError):
            simulate_ratio_dn(np.full((1, 1, 2), value), noise, np.ones(2), 1)
