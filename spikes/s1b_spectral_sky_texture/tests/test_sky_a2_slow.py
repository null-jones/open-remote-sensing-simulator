"""WP-0.3 check A2 at a low sample count: the Python-registered tabulated sky emitter
(``sky.register_tabulated_sky_emitter``) reproduces the closed-form plate irradiance of a
zenith-dependent sky, per band, in 14 bands from 420 to 2480 nm (10 beyond 830 nm).

Sky: L(theta, lambda) = L0(lambda) (1 + a(lambda) cos theta).
- separable:      a = 1.5
- non-separable:  a = 2.0 - 2.6 (lambda - 400) / 2100   (+2.0 at 400 nm, -0.6 at 2500 nm)
Closed form: E = pi L0 (1 + 2a/3); a Lambertian plate of reflectance rho reflects
L_r = rho E / pi, so film_j = integral R_j rho L0 (1 + 2a/3) d lambda (exact quadrature).

Tolerance. The test renders 16 seeds x 256 spp x 16 x 16 px (1 048 576 samples per case). The full
run (outputs/a_pyemitter_scalar_spectral.csv, 32 seeds x 256 spp, 2 097 152 samples) measured a
worst-band relative standard error of 1.16e-3 over both A2 cases; scaled by sqrt(2) to this test's
sample count the worst band has a relative SD of the mean of about 1.64e-3.
- Main assertion: every band within 1 % of the closed form. 1 % is 6.1 x 1.64e-3, so a correct
  emitter fails with probability < 1e-9 per band, while a 1 % bias fails.
- Each band also within 5 measured standard errors (z-test; with 16 seeds the SE estimate has 15
  degrees of freedom, P(|t_15| > 5) = 1.6e-4 per band).
- Noise guard: the measured relative SE must stay below 2.5 x EXPECTED_WORST_REL_SE, so the
  tolerance stays justified if the sampling code changes (the guard trips if, e.g., the
  emitter's pdf stops matching its sampling and the estimator becomes much noisier).
- Negative controls (the comparison has power): the rendered values must be > 10 SE away
  from (i) an isotropic sky with the same L0 (ignores the angular term) in every band where
  |2a/3| > 5 %, and, for the non-separable case, (ii) a sky whose a is the spectral mean of a(lambda).

Run: uv run --project spikes/s1b_spectral_sky_texture pytest spikes/s1b_spectral_sky_texture/tests -m slow
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import a_sky_checks as A  # noqa: E402
import s1lib  # noqa: E402
import sky as S  # noqa: E402

N_SEEDS = 16
SPP = 256
REF_WORST_REL_SE = 1.16e-3  # outputs/a_pyemitter_scalar_spectral.csv, worst band of A2_sep and A2_nonsep
EXPECTED_WORST_REL_SE = REF_WORST_REL_SE * 2.0**0.5  # sqrt(2 097 152 / 1 048 576)
REL_TOLERANCE = 0.01


@pytest.fixture(scope="module", params=["A2_sep", "A2_nonsep"])
def a2_result(request: pytest.FixtureRequest) -> dict:
    # seed_offset: hashed seeds from base A.BASE_SEED + 777, independent of the committed runs
    res = A.run("pyemitter", "scalar_spectral", N_SEEDS, SPP, [request.param], seed_offset=777)[request.param]
    return {"case": request.param, **res}


def _alt_prediction(case_name: str, kind: str) -> np.ndarray:
    """Film values a *wrong* sky model would give (negative controls)."""
    bs = A.bands()
    rho = s1lib.plate_reflectance_spectrum()
    l0 = S.sky_base_radiance_spectrum()
    a = S.sky_anisotropy_spectrum("separable" if case_name == "A2_sep" else "non_separable")
    out = []
    for srf in bs.srfs:
        if kind == "isotropic":
            out.append(s1lib.integrate_product(srf, [rho, l0]))
        elif kind == "mean_a":
            mean_a = float(np.mean(a.values))
            out.append(s1lib.integrate_product(srf, [rho, l0]) * (1.0 + 2.0 * mean_a / 3.0))
    return np.array(out)


@pytest.mark.slow
def test_wp03_a2_python_sky_matches_closed_form_per_band(a2_result: dict) -> None:
    bands = a2_result["bands"]
    assert len(bands) == 14
    assert sum(b["centre_nm"] > 830.0 for b in bands) >= 10
    for b in bands:
        assert abs(b["rel_err_continuous"]) < REL_TOLERANCE, b
        assert abs(b["z_continuous"]) < 5.0, b


@pytest.mark.slow
def test_wp03_a2_noise_is_as_measured(a2_result: dict) -> None:
    worst = max(b["rel_se"] for b in a2_result["bands"])
    assert worst < 2.5 * EXPECTED_WORST_REL_SE, worst
    assert worst > 0.0


@pytest.mark.slow
def test_wp03_a2_negative_controls_are_rejected(a2_result: dict) -> None:
    bands = a2_result["bands"]
    rendered = np.array([b["rendered"] for b in bands])
    se = np.array([b["se"] for b in bands])
    a = S.sky_anisotropy_spectrum("separable" if a2_result["case"] == "A2_sep" else "non_separable")
    centres = np.array([b["centre_nm"] for b in bands])
    two_a_over_3 = 2.0 / 3.0 * np.interp(centres, a.wavelength_nm, a.values)
    iso = _alt_prediction(a2_result["case"], "isotropic")
    informative = np.abs(two_a_over_3) > 0.05
    assert informative.sum() >= 10
    assert np.all(np.abs(rendered - iso)[informative] > 10.0 * se[informative])
    if a2_result["case"] == "A2_nonsep":
        mean_a = _alt_prediction(a2_result["case"], "mean_a")
        far = np.abs(rendered - mean_a) > 10.0 * se
        assert far.sum() >= 10, far
    assert math.isfinite(float(rendered.sum()))
