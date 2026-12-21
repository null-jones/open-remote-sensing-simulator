"""Q2 (shared noise), Q3a (unbiased, mixed pixels), Q4 (agrees with the spectral variant). One session fixture renders the B2 scene by both
methods with the same 24 hashed seeds at 128 spp (CPU)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import crn
import q2_noise as Q2
import s1lib

pytestmark = pytest.mark.slow


def test_q2_mixture_residual_is_float_level_for_monochrome_and_percent_level_for_hero_wavelengths(mixed_pixel_runs):
    """Q2. Oracle: the span of the six pure-material band spectra G (exact quadrature, not a render). A pixel spectrum whose bands share the
    same sub-pixel samples is G w for some w, so the least-squares residual of every single render is float32 level (< 1e-5, expected
    ~1e-8); the spectral variant's is percent level (> 1e-2; S1b's 'band-to-band jitter')."""
    g = Q2.material_band_matrix(mixed_pixel_runs["bs"], mixed_pixel_runs["spectra"])
    mono = Q2.mixture_residual(mixed_pixel_runs["bands"], g)
    assert mono["mixture_residual_max"] < 1e-5
    assert mixed_pixel_runs["spectral_stats"]["mixture_residual_median"] > 1e-2


def test_q2_correlations_have_the_sign_of_the_mixture_not_of_the_sampler(mixed_pixel_runs):
    """Q2. Adjacent-band noise correlation: S1b's hero-wavelength render gives -0.27 (|z| of the difference from +0.7 is huge); the
    monochrome method gives a positive value (> 0.5), because its noise is a single mixture-fraction error. Bootstrap 95% CI half-width must
    be < 0.1 to make the sign statement meaningful. Also: one-render noise SD is lower than the spectral variant's at equal spp."""
    st = Q2.stats_from_bands(mixed_pixel_runs["bands"], mixed_pixel_runs["expected_bands"], n_boot=200)
    sp = mixed_pixel_runs["spectral_stats"]
    assert st["corr_adjacent"] > 0.5
    lo, hi = st["corr_adjacent_ci95"]
    assert hi - lo < 0.2
    assert sp["corr_adjacent"] < 0
    assert st["median_rel_sd_one_render"] < 0.5 * sp["median_rel_sd_one_render"]


def test_q2_pure_pixel_has_no_noise_at_all():
    """Q2: a pixel with one material has no sub-pixel randomness; with shared paths its single-render spectrum equals the exact one to float32."""
    bs = crn.bandset()
    grid = crn.grid_nm(bs)
    amat = crn.assembly_matrix(bs, grid, s1lib.solar_like_irradiance_spectrum())
    nodes = np.nonzero(np.abs(amat).sum(axis=0) > 0)[0]
    scene, params, case, present = crn.mixed_pixel_scene("B1")
    sp = crn.library()
    cube = crn.render_cube(scene, params, present, sp, grid, 32, 123, nodes)
    bands = np.einsum("jn,nhw->hwj", amat[:, nodes], cube.astype(np.float64))
    exp = crn.B.expected_image(case, bs, sp)
    # tolerance 5e-4: the assembly interpolates K linearly between 5 nm nodes, which is exact for piecewise-linear rho on the same knots,
    # but the sun spectrum E enters the oracle's quadrature exactly and ours through the same operator, so the residual is float32 plus
    # the quadrature of hat functions (<1e-6); 5e-4 leaves a wide margin and still fails for any decorrelated noise (percent level).
    assert np.max(np.abs(bands / exp - 1)) < 5e-4


def test_q3a_every_wavelength_and_band_mean_matches_the_area_weighted_mixture(mixed_pixel_runs):
    """Q3a. Oracle: material fractions from texel/pixel overlap areas (b_material_checks.material_fractions) times tabulated rho_k(l); no render.
    |z| < 5 for each of the 250 wavelengths (SE from 24 independent seeds; z are strongly correlated across wavelengths because the noise is
    common) and image-mean relative error < 1.5% (MC SE ~0.3% at this size)."""
    run = mixed_pixel_runs
    n = run["n_seeds"]
    m = run["node_means"].mean(0)
    se = run["node_means"].std(0, ddof=1) / math.sqrt(n)
    exp = np.array([crn.mixed_expected_at(run["case"], run["spectra"], w).mean() for w in run["nodes_nm"]])
    z = (m - exp) / se
    assert np.max(np.abs(z)) < 5
    assert np.max(np.abs(m / exp - 1)) < 0.015
    bm = run["bands"].mean(axis=(1, 2))
    bz = (bm.mean(0) - run["expected_bands"].mean(axis=(0, 1))) / (bm.std(0, ddof=1) / math.sqrt(n))
    assert np.max(np.abs(bz)) < 5


def test_q4_band_values_agree_with_the_spectral_variant_within_combined_uncertainty(mixed_pixel_runs):
    """Q4. Same scene, same seeds, 14 bands: monochrome transfer values assembled with E(l) vs S1b's scalar_spectral specfilm film.
    Per pixel and band z = (m1 - m2) / sqrt(se1^2 + se2^2) with SEs from 24 seeds each: RMS in [0.8, 1.25] (t_23 expects 1.02; the
    spectral variant's noise is heavy-tailed, so the bound is loose) and < 1% of 3584 values beyond |z| = 4; image means per band within 1.5%."""
    run = mixed_pixel_runs
    n = run["n_seeds"]
    m1 = run["bands"].mean(0)
    se1 = run["bands"].std(0, ddof=1) / math.sqrt(n)
    m2, se2 = run["spectral"]["band_mean"].astype(np.float64), run["spectral"]["band_se"].astype(np.float64)
    z = (m1 - m2) / np.sqrt(se1**2 + se2**2)
    assert 0.8 < math.sqrt(np.mean(z**2)) < 1.25
    assert np.mean(np.abs(z) > 4) < 0.01
    assert np.max(np.abs(m1.mean(axis=(0, 1)) / m2.mean(axis=(0, 1)) - 1)) < 0.015


def test_q2_noise_statistics_match_the_ideal_common_sample_estimator(mixed_pixel_runs):
    """Q2 (reviewer's criterion b, c). Oracle: ``common_sample_prediction`` -- multinomial covariance of the material fractions from the texel
    coverage and the exact material band spectra; no render. Measured adjacent and lag-7 correlations within 0.05 of it (bootstrap CI
    half-width ~0.02 at 24 seeds x 256 px) and the one-render noise SD within 15% (SE of a median over 6144 values ~ 1%)."""
    run = mixed_pixel_runs
    pred = Q2.common_sample_prediction(run["case"], run["bs"], run["spectra"], run["spp"])
    st = Q2.stats_from_bands(run["bands"], run["expected_bands"], n_boot=50)
    assert abs(st["corr_adjacent"] - pred["corr_adjacent"]) < 0.05
    assert abs(st["corr_lag7"] - pred["corr_lag7"]) < 0.05
    assert st["median_rel_sd_one_render"] == pytest.approx(pred["median_rel_sd_one_render"], rel=0.15, abs=0)
