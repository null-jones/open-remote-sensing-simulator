"""CR-7: noise stated as a signal-to-noise ratio at a reference radiance."""

from typing import Any

import numpy as np
import pytest

from orss.errors import InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument import RatioNoise, ratio_noise_from_spec, simulate_ratio_dn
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
    noise = ratio_noise_from_spec(load_preset("sensor", "sentinel2a_msi"))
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


def test_ac5_the_presets_hold_the_published_figures() -> None:
    """Spot checks against the sources named in the presets, and Legion without noise."""
    s2a = ratio_noise_from_spec(load_preset("sensor", "sentinel2a_msi"))
    # sorted by centre: b01 first, b12 last (DQR October 2026, Table 8)
    assert (s2a.snr[0], s2a.snr[-1]) == (1365, 165)
    assert s2a.reference_radiance_w_m2_sr_nm[[0, -1]] == pytest.approx([0.129, 0.0017], rel=1e-12)
    landsat = load_preset("sensor", "landsat8_oli")
    oli = landsat.noise
    assert oli is not None
    # Morfitt 2015: a / (a + b L) and L / sqrt(a + b L) from Table 3 agree with Table 4
    table3 = {
        "b01": (0.012, 0.00042, 40),
        "b04": (0.0071, 0.00011, 22),
        "b09": (0.00059, 1.4e-4, 6),
    }
    for band, (a, b, typical) in table3.items():
        entry = oli.bands[band]
        assert entry.reference_radiance_w_m2_sr_nm * 1000 == pytest.approx(typical, rel=1e-12)
        assert entry.fixed_share == pytest.approx(a / (a + b * typical), abs=0.001)
        assert entry.snr == pytest.approx(typical / np.sqrt(a + b * typical), rel=0.015)
    legion = load_preset("sensor", "worldview_legion")
    assert legion.noise is None
    assert not legion.has_digital_numbers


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
