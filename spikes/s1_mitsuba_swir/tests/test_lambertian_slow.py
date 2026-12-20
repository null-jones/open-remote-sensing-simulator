"""WP-0.2 acceptance criterion 7: reproduce criterion 2 (Lambertian plate, 24 bands, 400-2500 nm)
at a low sample count.

Oracle: the closed form L = rho E cos(theta) / pi, integrated exactly against each tabulated
SRF (s1lib.integrate_product), compared with Mitsuba's specfilm value film_j = integral R_j L.

Tolerance. The only Monte Carlo noise in this scene is wavelength-sampling noise. Measured in
s04a (outputs/04a_lambertian_scalar_spectral.csv, 32 seeds x 4096 spp x 32x32 px) the relative
standard error of a 4096-spp render is at most 2.42e-4 * sqrt(32) = 1.37e-3 per band. This test
renders K = 8 seeds x 512 spp x 32x32 px, i.e. the same number of samples per band as one
4096-spp render, so the per-band relative standard deviation of the 8-seed mean is about
1.4e-3 (worst band). The acceptance tolerance of 1 % is therefore > 7 standard deviations:
a correct renderer fails with probability < 1e-11 per band for any seed choice, while a bias
of 1 % or more is caught. Checked empirically: over 50 disjoint 8-seed sets (seeds 0-399) the worst band
error was 0.43 % and the largest estimated relative standard error 1.96e-3.

The test also asserts that the noise it measures stays below 3.5e-3 (2.5x the expected
worst-band value), so the tolerance stays justified if sampling changes. With 8 seeds the
standard-error estimate has 7 degrees of freedom; exceeding 2.5x the true value has
probability about 2e-7 per band. Finally a negative control shows the comparison has the
power to catch the classic D65 mistake.

Run: uv run --project spikes/s1_mitsuba_swir pytest spikes/s1_mitsuba_swir/tests -m slow
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import s04a_lambertian_plate as case4a  # noqa: E402
import s1lib  # noqa: E402

VARIANT = "scalar_spectral"
SEEDS = tuple(range(8))
SPP = 512
SIZE_PX = 32
REL_TOLERANCE = 0.01
MAX_EXPECTED_REL_STD_OF_MEAN = 3.5e-3  # 2.5x the measured worst band (1.4e-3)


@pytest.fixture(scope="module")
def plate_result() -> dict:
    mi.set_variant(VARIANT)
    bands = case4a.plate_bandset()
    scene = case4a.build_scene(bands, SIZE_PX)
    per_seed = np.array([s1lib.render_band_images(scene, SPP, seed).mean(axis=(0, 1)) for seed in SEEDS])
    mean, se = s1lib.seed_statistics(per_seed)
    return {"bands": bands, "expected": case4a.expected_film(bands, case4a.INCIDENCE_DEG), "mean": mean, "se": se}


@pytest.mark.slow
def test_wp02_ac7_lambertian_plate_matches_closed_form_in_every_band(plate_result: dict) -> None:
    bands = plate_result["bands"]
    rel_err = plate_result["mean"] / plate_result["expected"] - 1.0
    assert len(bands) >= 20
    assert np.sum(bands.centres_nm > 830.0) >= 3
    assert np.any(bands.centres_nm > 2000.0)
    assert bands.centres_nm.min() < 450.0 and bands.centres_nm.max() > 2450.0
    worst = int(np.argmax(np.abs(rel_err)))
    assert np.all(np.abs(rel_err) < REL_TOLERANCE), (
        f"band {bands.names[worst]} at {bands.centres_nm[worst]:.1f} nm off by {rel_err[worst]:+.3%}"
    )


@pytest.mark.slow
def test_wp02_ac7_measured_noise_justifies_tolerance(plate_result: dict) -> None:
    rel_std_of_mean = plate_result["se"] / plate_result["expected"]
    assert np.all(np.isfinite(rel_std_of_mean))
    assert np.all(rel_std_of_mean > 0.0), "zero spread across seeds: seeds are not independent"
    assert np.max(rel_std_of_mean) < MAX_EXPECTED_REL_STD_OF_MEAN


@pytest.mark.slow
def test_wp02_ac7_negative_control_d65_irradiance_is_detected() -> None:
    """Same plate, but irradiance given as a float (Mitsuba turns it into D65, zero beyond 830 nm).
    The check above must reject it; otherwise it has no power."""
    mi.set_variant(VARIANT)
    bands = case4a.plate_bandset()
    scene_dict = s1lib.plate_scene_dict(bands, s1lib.plate_reflectance_spectrum().to_mitsuba(), 1.0, case4a.INCIDENCE_DEG, 8, 8)
    film = s1lib.render_band_images(mi.load_dict(scene_dict), 64, seed=0).mean(axis=(0, 1))
    flat_one = s1lib.TabulatedSpectrum(np.array([300.0, 2600.0]), np.ones(2))
    cos_t = math.cos(math.radians(case4a.INCIDENCE_DEG))
    expected_if_e_is_one = (
        np.array([s1lib.integrate_product(s, [s1lib.plate_reflectance_spectrum(), flat_one]) for s in bands.srfs]) * cos_t / math.pi
    )
    rel_err = film / expected_if_e_is_one - 1.0
    beyond = bands.centres_nm > 830.0
    assert np.all(rel_err[beyond] == -1.0)  # exactly zero radiance: the silent failure mode
    assert not np.all(np.abs(rel_err) < REL_TOLERANCE)
