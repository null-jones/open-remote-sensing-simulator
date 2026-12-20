"""WP-0.2 acceptance criterion 7: reproduce criterion 2 (Lambertian plate, 24 bands, 400-2500 nm)
at a reduced sample count, with a statistical check that can detect sub-percent bias.

Oracle: the closed form L = rho E cos(theta) / pi, integrated exactly against each tabulated
SRF (s1lib.integrate_product), compared with Mitsuba's specfilm value film_j = integral R_j L.

Configuration: 32 hashed seeds x 512 spp x 32x32 px (1.7e7 samples, about 3 s on an M2).
Checks (tests/bandcheck.py): |relative error| < 1 % in every band (the acceptance criterion),
|z| < 5 in every band with the SE estimated from the 32 seeds, and the SE within 0.3-2.5x
the noise model scaled from the committed 4a run. The predicted relative SE of a band is
about 4-6e-4 (outputs/04a_lambertian_scalar_spectral.csv scaled by sqrt(8)), so a uniform
0.62 % error (a 0.5 deg incidence error) is about 11-15 SE and a 1 % error in one band is
about 20 SE. With 31 degrees of freedom and 5 independent band groups (RESULT.md, Q4a) the
probability that a correct renderer fails |z| < 5 is about 1e-4 per seed set. The margin
study s04a_test_margin.py (outputs/04a_test_margin.json) runs this exact configuration over
50 disjoint seed sets: all 50 pass; worst relative error 0.16 %, worst |z| 3.1, SE-to-model
ratio 0.56-1.72.

Negative controls go through the same comparison and must be rejected.

Run: uv run --project spikes/s1_mitsuba_swir pytest spikes/s1_mitsuba_swir/tests -m slow
"""

from __future__ import annotations

import math

import bandcheck
import mitsuba as mi
import numpy as np
import pytest

import s04a_lambertian_plate as case4a
import s1lib

VARIANT = "scalar_spectral"
BASE_SEED = 7001
N_SEEDS = 32
SPP = 512
SIZE_PX = 32


def render_per_seed(scene, seeds: list[int], spp: int) -> np.ndarray:
    return np.array([s1lib.render_band_images(scene, spp, seed).mean(axis=(0, 1)) for seed in seeds])


@pytest.fixture(scope="module")
def plate() -> dict:
    mi.set_variant(VARIANT)
    bands = case4a.plate_bandset()
    scene = case4a.build_scene(bands, SIZE_PX)
    seeds = s1lib.derive_seeds(BASE_SEED, N_SEEDS)
    return {
        "bands": bands,
        "scene": scene,
        "seeds": seeds,
        "per_seed": render_per_seed(scene, seeds, SPP),
        "expected": case4a.expected_film(bands, case4a.INCIDENCE_DEG),
        "model": bandcheck.model_rel_sigma_of_mean("04a_lambertian", N_SEEDS, SPP, SIZE_PX),
    }


@pytest.mark.slow
def test_wp02_ac7_band_set_spans_400_2500_nm(plate: dict) -> None:
    centres = plate["bands"].centres_nm
    assert len(centres) >= 20
    assert np.sum(centres > 830.0) >= 3
    assert np.any(centres > 2000.0)
    assert centres.min() < 450.0 and centres.max() > 2450.0


@pytest.mark.slow
def test_wp02_ac7_lambertian_plate_matches_closed_form_in_every_band(plate: dict) -> None:
    check = bandcheck.evaluate(plate["per_seed"], plate["seeds"], plate["expected"], plate["model"])
    assert check.passed, check.describe()


@pytest.mark.slow
def test_wp02_ac7_control_incidence_error_of_half_a_degree_is_rejected(plate: dict) -> None:
    """Oracle evaluated at 35.5 deg instead of 35 deg: -0.62 % in every band, inside the 1 % tolerance."""
    wrong = case4a.expected_film(plate["bands"], case4a.INCIDENCE_DEG + 0.5)
    check = bandcheck.evaluate(plate["per_seed"], plate["seeds"], wrong, plate["model"])
    assert np.all(check.rel_ok), "the control is meant to sit inside the 1 % tolerance"
    assert not check.passed
    assert not np.any(check.z_ok)


@pytest.mark.slow
def test_wp02_ac7_control_one_band_off_by_one_percent_is_rejected(plate: dict) -> None:
    """A 1.00 % error in a single band beyond 2000 nm must fail the check on its own."""
    j = int(np.flatnonzero(plate["bands"].centres_nm > 2000.0)[0])
    wrong = plate["expected"].copy()
    wrong[j] *= 1.0 / 1.01  # rendered is then 1.00 % above "expected" in band j only
    check = bandcheck.evaluate(plate["per_seed"], plate["seeds"], wrong, plate["model"])
    assert not check.passed
    assert np.flatnonzero(~check.z_ok).tolist() == [j]


@pytest.mark.slow
def test_wp02_ac7_control_repeated_seeds_are_rejected(plate: dict) -> None:
    """Seeds (s0 x 7, s1): the spread collapses, so the SE lower bound and the seed check must fire."""
    seeds = [plate["seeds"][0]] * 7 + [plate["seeds"][1]]
    rows = np.array([plate["per_seed"][0]] * 7 + [plate["per_seed"][1]])
    check = bandcheck.evaluate(rows, seeds, plate["expected"], plate["model"])
    assert not check.seeds_ok
    assert not np.all(check.se_ok)
    assert not check.passed


@pytest.mark.slow
def test_wp02_ac7_control_d65_irradiance_is_rejected() -> None:
    """Same plate with irradiance given as a float (Mitsuba turns it into D65, zero beyond 830 nm).

    Bands whose whole response support lies above 830 nm receive exactly zero radiance whatever
    the seed, because their response is zero wherever D65 is non-zero."""
    mi.set_variant(VARIANT)
    bands = case4a.plate_bandset()
    rho = s1lib.plate_reflectance_spectrum()
    scene = mi.load_dict(s1lib.plate_scene_dict(bands, rho, 1.0, case4a.INCIDENCE_DEG, 8, 8))
    seeds = s1lib.derive_seeds(BASE_SEED + 1, bandcheck.MIN_SEEDS)
    per_seed = render_per_seed(scene, seeds, 64)
    flat_one = s1lib.TabulatedSpectrum(np.array([s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM]), np.ones(2))
    cos_t = math.cos(math.radians(case4a.INCIDENCE_DEG))
    expected_if_e_is_one = np.array([s1lib.integrate_product(s, [rho, flat_one]) for s in bands.srfs]) * cos_t / math.pi
    check = bandcheck.evaluate(per_seed, seeds, expected_if_e_is_one, None)
    beyond = np.array([srf.min_nm > 830.0 for srf in bands.srfs])
    assert beyond.sum() >= 15
    assert np.all(per_seed[:, beyond] == 0.0)
    assert not np.any(check.rel_ok[beyond])
    assert not check.passed
