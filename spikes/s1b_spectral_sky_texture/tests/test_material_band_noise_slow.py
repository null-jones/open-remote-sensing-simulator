"""WP-0.3b C1: band noise of mixed pixels. A single multi-channel ``specfilm`` render (hero wavelengths) against one
render per channel with a shared seed, on the B2 map (geometry split, ``stratified`` sampler, 1024 spp, sun only).

Oracles (no Mitsuba): ``w3b_noise_model``, a first-principles NumPy model of the film's wavelength sampling. One
wavelength number per camera sample; 4 lanes a quarter of the cumulative response apart, so 14 equal bands form 7
sample groups and each band uses 2 of them (bands j and j + 7 use the same two). It gives, for the same map and sampler,
- hero estimator: adjacent-band correlation -0.27, lag-7 -0.17, shape jitter 2.8 %, span residual 4.6e-2;
- ideal common-sample estimator (every band evaluated on every path): adjacent +0.74, lag-7 -0.21, jitter 0.37 %, span
  residual 1e-14.
Renders must reproduce these. Statistics are pooled over pixels and seeds; the 95 % CIs are block bootstraps over pixels and
seeds (w3b_lib.noise_metrics). Measured half-widths with 8 seeds (this test): adjacent <= 0.02, lag-7 <= 0.04.

Assertions and the margins they use:
- hero adjacent correlation is negative: CI upper bound < -0.15 (measured -0.27, CI upper bound -0.26);
- hero adjacent and lag-7 agree with the hero model within 0.06 and 0.12 (about 3 and 3.5 combined half-widths of render
  and model CIs; measured differences 0.002 and 0.018);
- one render per channel with a shared seed: adjacent within 0.06 of the common-sample prediction (+0.74) and lag-7 within
  0.12 of it (-0.21; measured differences 0.012 and 0.020), and its adjacent correlation is positive (> +0.5), the opposite sign of the hero render;
- residual of the rendered spectrum from the span of the six material spectra: the shared-seed renders are at least 10 times
  smaller than the hero renders (measured about 60 times: 7.6e-4 against 4.7e-2; the shared-seed value is float32 and
  filter-weight rounding, not noise);
- one-render relative SD at least 3 times smaller (measured about 6 times) and shape jitter at least 3 times smaller (7 times).
Same seed, different emitter: two renders agree per pixel and band to 1e-5 (measured 4e-7), against 0.41 RMS for a different seed.
Seeds: hashed from the bases below, independent of every committed run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import b_material_checks as B  # noqa: E402
import s1lib  # noqa: E402
import w3b_lib as W  # noqa: E402
import w3b_noise_model as NM  # noqa: E402

N_SEEDS, SPP = 8, 1024
BASE_RENDER, BASE_BOOT, BASE_MODEL = 4421, 4422, 4423


@pytest.fixture(scope="module")
def noise() -> dict:
    mi.set_variant("scalar_spectral")
    case, bs, spectra, exp, x_mat = W.case_setup("B2")
    seeds = s1lib.derive_seeds(BASE_RENDER, N_SEEDS)
    rng = np.random.default_rng(np.random.SeedSequence(BASE_BOOT))
    hero = W.render_hero(B.build_scene("geometry", case, bs, spectra, sampler="stratified"), seeds, SPP)
    chan = W.render_per_channel(case, bs, spectra, "stratified", seeds, SPP)
    model_hero, model_ideal, _, _ = NM.simulate(case, "stratified", SPP, 16, np.random.default_rng(np.random.SeedSequence(BASE_MODEL)))
    return {
        "hero": W.noise_metrics(hero, exp, x_mat, rng),
        "chan": W.noise_metrics(chan, exp, x_mat, rng),
        "model_hero": W.noise_metrics(model_hero, exp, x_mat, rng),
        "model_ideal": W.noise_metrics(model_ideal, exp, x_mat, rng),
    }


def _halfwidth(ci: list[float]) -> float:
    return 0.5 * (ci[1] - ci[0])


@pytest.mark.slow
def test_wp03b_hero_render_mixed_pixel_adjacent_band_noise_is_anticorrelated_as_modelled(noise: dict) -> None:
    h, m = noise["hero"], noise["model_hero"]
    assert h["corr_adjacent_ci95"][1] < -0.15, h["corr_adjacent_ci95"]
    assert _halfwidth(h["corr_adjacent_ci95"]) < 0.03 and _halfwidth(h["corr_lag7_ci95"]) < 0.08
    assert abs(h["corr_adjacent"] - m["corr_adjacent"]) < 0.06
    assert abs(h["corr_lag7"] - m["corr_lag7"]) < 0.12


@pytest.mark.slow
def test_wp03b_one_render_per_channel_with_shared_seed_matches_common_sample_prediction(noise: dict) -> None:
    c, ideal, h = noise["chan"], noise["model_ideal"], noise["hero"]
    assert _halfwidth(c["corr_adjacent_ci95"]) < 0.03 and _halfwidth(c["corr_lag7_ci95"]) < 0.08
    assert abs(c["corr_adjacent"] - ideal["corr_adjacent"]) < 0.06
    assert abs(c["corr_lag7"] - ideal["corr_lag7"]) < 0.12
    assert c["corr_adjacent"] > 0.5 > 0.0 > h["corr_adjacent"]  # opposite sign to the hero render
    assert math.isclose(ideal["corr_adjacent"], 0.74, abs_tol=0.03)  # the model's own value, so a model change is noticed


@pytest.mark.slow
def test_wp03b_shared_seed_spectra_lie_in_span_of_material_spectra_10x_closer_than_hero(noise: dict) -> None:
    h, c = noise["hero"], noise["chan"]
    assert h["span_residual_rms_rel_median"] > 10.0 * c["span_residual_rms_rel_median"], (h, c)
    assert h["rel_sd_one_render_median"] > 3.0 * c["rel_sd_one_render_median"]
    assert h["shape_jitter_median"] > 3.0 * c["shape_jitter_median"]
    # the ideal estimator is in the span to machine precision; the render's 1e-3 level is float32 and filter rounding
    assert noise["model_ideal"]["span_residual_rms_rel_median"] < 1e-10
    assert c["span_residual_rms_rel_median"] < 5e-3


@pytest.mark.slow
def test_wp03b_same_seed_different_emitter_gives_identical_samples() -> None:
    mi.set_variant("scalar_spectral")
    case, bs, spectra, _, _ = W.case_setup("B2")
    seed, other = s1lib.derive_seeds(BASE_RENDER + 1, 2)
    old = B.SUN_ZENITH_DEG
    try:
        a = s1lib.render_band_images(B.build_scene("geometry", case, bs, spectra), 64, seed)
        B.SUN_ZENITH_DEG = 10.0
        b = s1lib.render_band_images(B.build_scene("geometry", case, bs, spectra), 64, seed)
        b2 = s1lib.render_band_images(B.build_scene("geometry", case, bs, spectra), 64, other)
    finally:
        B.SUN_ZENITH_DEG = old
    want = math.cos(math.radians(10.0)) / math.cos(math.radians(old))
    assert np.max(np.abs(b / a / want - 1.0)) < 1e-5  # float32 round-off only
    assert np.sqrt(np.mean((b2 / a / want - 1.0) ** 2)) > 0.1  # a different seed gives different samples: the control has power
