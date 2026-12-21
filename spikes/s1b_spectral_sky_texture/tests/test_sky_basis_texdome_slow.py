"""WP-0.3, ADR-0001 framing: a unit-radiance sky basis function rendered with stock C++ plugins only
(one hemispherical mesh, an ``area`` emitter with a 1-channel ``bitmap`` radiance; a5_sky_basis.py)
reproduces the plate's geometric factor G = integral g mu d omega in every band from 420 to 2480 nm.

Cases: ``zenith_open`` (g = 1 + 1.5 mu, G = 2 pi exactly) and ``cs_hz_well`` (circumsolar cusp of
5 deg around a sun at 40 deg zenith plus a horizon band, seen through the 45 deg cone of a black
well: the hardest case, with occlusion cutting through the aureole).

Expected film_j = (G / pi) integral R_j rho d lambda, with G from the discretised oracle (what the
dome represents; within 7.6e-4 of the continuous G, a5 output) and from the continuous oracle.

Tolerance (outputs/a5_texdome_scalar_spectral.json): per-sample relative SD sigma_1 = 2.05 (zenith_open)
and 5.79 (cs_hz_well). zenith_open renders 16 hashed seeds x 256 spp x 256 px = 1 048 576 samples, so
its worst-band relative SE is about sigma_1 / 1024 = 2.0e-3. cs_hz_well (WP-0.3b: tightened from 3 % to 1 %)
renders 32 seeds x 1024 spp x 256 px = 8 388 608 samples, so its worst-band relative SE is about
sigma_1 / 2897 = 2.0e-3 (measured 2.2e-3). Assertions:
- |z| < 5 against the discretised oracle in every band (S1/ADR-0001 rule, SE from independent hashed
  seeds, t_15 or t_31);
- |relative error| < 1 % against the continuous oracle in every band for both cases (4.5 to 5 SE of the worst
  band; measured 0.37 % for cs_hz_well, 0.29 % against the discretised oracle, max |z| 1.3);
- noise guard: measured worst-band relative SE below 2.5x the value above;
- negative control: the same render is > 10 SE away from the prediction for a sun at 50 deg
  zenith (outside the well's cone) and, for zenith_open, from an isotropic sky (G = pi);
- what the test resolves (cs_hz_well): a bias of G common to all bands, measured by the band-averaged
  relative error against the discretised oracle, whose SE is 1.0e-3 (measured; the 14 bands carry about 7 independent noises):
  the render is within 5 SE of it (measured +0.04 %) and the predictions scaled by 0.99 and 1.01 are rejected at |z| > 5 (10 SE). A 1 % error in
  G is therefore resolved; a 1 % error in one band only is resolved at the per-band 1 % limit (5 SE).
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import a5_sky_basis as A5  # noqa: E402
import s1lib  # noqa: E402

N_SEEDS_SPP = {"zenith_open": (16, 256), "cs_hz_well": (32, 1024)}
TEST_BASE_SEED = 4242
EXPECTED_REL_SE = {"zenith_open": 2.05 / math.sqrt(16 * 256 * 256), "cs_hz_well": 5.79 / math.sqrt(32 * 1024 * 256)}
CONT_TOL = {"zenith_open": 0.01, "cs_hz_well": 0.01}


@functools.cache
def _render_case(case: str) -> dict:
    mi.set_variant("scalar_spectral")
    basis, geometry = case.rsplit("_", 1)
    bs = s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0)
    scene = A5.build_scene("texdome", basis, geometry, bs)
    n_seeds, spp = N_SEEDS_SPP[case]
    per_seed = np.array(
        [s1lib.render_band_images(scene, spp, s).reshape(-1, len(bs)).mean(axis=0) for s in s1lib.derive_seeds(TEST_BASE_SEED, n_seeds)]
    )
    rho = s1lib.plate_reflectance_spectrum()
    rho_int = np.array([s1lib.integrate_product(srf, [rho]) for srf in bs.srfs])
    g_disc = A5.g_texdome_discretised(basis, geometry)
    g_cont = A5.g_continuous(basis, geometry)
    sun = A5.SUN_ZENITH_DEG
    try:
        A5.SUN_ZENITH_DEG = 50.0
        g_wrong_sun = A5.g_continuous(basis, geometry)
    finally:
        A5.SUN_ZENITH_DEG = sun
    return {
        "case": case,
        "per_seed": per_seed,
        "exp_disc": g_disc / math.pi * rho_int,
        "cmp": s1lib.compare_bands(per_seed, g_disc / math.pi * rho_int),
        "exp_cont": g_cont / math.pi * rho_int,
        "exp_wrong_sun": g_wrong_sun / math.pi * rho_int,
        "exp_iso": math.pi * (1.0 - A5.mu_min(geometry) ** 2) / math.pi * rho_int,
    }


@pytest.fixture(scope="module", params=["zenith_open", "cs_hz_well"])
def result(request: pytest.FixtureRequest) -> dict:
    return _render_case(request.param)


@pytest.mark.slow
def test_wp03_a5_texdome_matches_discretised_oracle(result: dict) -> None:
    assert np.all(np.abs(result["cmp"]["z"]) < 5.0), result["cmp"]["z"]


@pytest.mark.slow
def test_wp03_a5_texdome_matches_continuous_sky(result: dict) -> None:
    rel = result["cmp"]["mean"] / result["exp_cont"] - 1.0
    assert np.all(np.abs(rel) < CONT_TOL[result["case"]]), rel


@pytest.mark.slow
def test_wp03_a5_texdome_noise_guard(result: dict) -> None:
    worst = float(np.max(result["cmp"]["rel_se"]))
    assert 0.0 < worst < 2.5 * EXPECTED_REL_SE[result["case"]], worst


@pytest.mark.slow
def test_wp03_a5_texdome_negative_controls(result: dict) -> None:
    mean, se = result["cmp"]["mean"], result["cmp"]["se"]
    if result["case"] == "zenith_open":
        assert np.all(np.abs(mean - result["exp_iso"]) > 10.0 * se)
    else:
        assert np.all(np.abs(mean - result["exp_wrong_sun"]) > 10.0 * se)


@pytest.mark.slow
def test_wp03b_a5_texdome_resolves_one_percent_error_in_g() -> None:
    """Band-averaged relative error (all bands share G, so a bias in G is common to them): within 5 SE of the
    discretised oracle, and the oracle scaled by 0.99 or 1.01 is rejected at |z| > 5."""
    result = _render_case("cs_hz_well")
    per_seed_rel = (result["per_seed"] / result["exp_disc"]).mean(axis=1)  # one number per seed
    mean, se = float(per_seed_rel.mean()), float(per_seed_rel.std(ddof=1) / math.sqrt(len(per_seed_rel)))
    assert abs(mean - 1.0) < 5.0 * se, (mean, se)
    assert se < 2.0e-3, se  # resolution: 1 % is more than 5 SE
    for scale in (0.99, 1.01):
        assert abs(mean - scale) > 5.0 * se, (mean, se, scale)
