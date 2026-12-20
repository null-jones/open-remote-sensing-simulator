"""WP-0.2 criterion 5 as an automated test: the closed spectral furnace (case 4b) agrees with the
per-wavelength closed form L_e / (1 - rho) and disagrees with the band-averaged prediction.

Configuration: cube furnace, 21 bands, 32 hashed seeds x 128 spp x 32x32 px (4.2e6 samples,
about 4 s on an M2). Predicted relative SE of a band is about 1.2e-3 (committed 4b run scaled
by sqrt(64)); the band-averaged ("coarse") prediction is 16-18 % away, i.e. about 130 SE.

Checks (tests/bandcheck.py): |relative error| < 1 %, |z| < 5 and SE within 0.3-2.5x the model,
against the per-wavelength oracle; and the same function must reject the coarse oracle in
every band with |z| > 50.

Run: uv run --project spikes/s1_mitsuba_swir pytest spikes/s1_mitsuba_swir/tests -m slow
"""

from __future__ import annotations

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import bandcheck
import s04b_furnace as case4b
import s1lib

VARIANT = "scalar_spectral"
BASE_SEED = 7101
N_SEEDS = 32
SPP = 128
SIZE_PX = 32


@pytest.fixture(scope="module")
def furnace() -> dict:
    mi.set_variant(VARIANT)
    bands = case4b.furnace_bandset()
    scene = case4b.build_scene(bands, SIZE_PX)
    seeds = s1lib.derive_seeds(BASE_SEED, N_SEEDS)
    per_seed = np.array([s1lib.render_band_images(scene, SPP, seed).mean(axis=(0, 1)) for seed in seeds])
    exact, coarse = case4b.expected_film(bands)
    model = bandcheck.model_rel_sigma_of_mean("04b_furnace", N_SEEDS, SPP, SIZE_PX)
    return {"seeds": seeds, "per_seed": per_seed, "exact": exact, "coarse": coarse, "model": model}


@pytest.mark.slow
def test_wp02_ac5_furnace_matches_per_wavelength_closed_form(furnace: dict) -> None:
    check = bandcheck.evaluate(furnace["per_seed"], furnace["seeds"], furnace["exact"], furnace["model"])
    assert check.passed, check.describe()


@pytest.mark.slow
def test_wp02_ac5_furnace_rejects_band_averaged_transport(furnace: dict) -> None:
    check = bandcheck.evaluate(furnace["per_seed"], furnace["seeds"], furnace["coarse"], None)
    assert not check.passed
    assert not np.any(check.rel_ok)
    assert np.all(np.abs(check.z) > 50.0), check.describe()
