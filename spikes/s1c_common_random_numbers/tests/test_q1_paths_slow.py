"""Q1: identical light paths across wavelengths (monochrome-equivalent CPU variant ``scalar_rgb``, channel 0)."""

from __future__ import annotations

import numpy as np
import pytest

import crn
import q1_paths as Q1
import s1lib

pytestmark = pytest.mark.slow
SEEDS = s1lib.derive_seeds(20270401, 64)


@pytest.mark.parametrize("case", ["B2", "B3"])
def test_q1a_single_bounce_every_pixel_is_one_linear_mixture(case):
    """Q1a. Oracle: the algebra of the model itself, pixel(l) = sum_k w_pk rho_k(l) (linear in the six reflectances).

    8 wavelengths fit the weights per pixel (float64 least squares), 4 others are predicted. Tolerance 5e-6 relative: float32
    accumulation of 64 samples gives ~1e-7 per value and the 6-column fit amplifies it by the condition number (< 20). The control
    (a different seed per wavelength) must fail by orders of magnitude, so the test cannot pass trivially."""
    r = Q1.q1a(case, "independent", 64, SEEDS[0])
    assert r["same_seed"]["predict_max_rel_residual"] < 5e-6
    assert r["different_seeds"]["predict_max_rel_residual"] > 0.1


def test_q1b_default_russian_roulette_breaks_sharing_and_rr_depth_beyond_max_depth_restores_it():
    """Q1b. Oracle: along the line rho_left = r, rho_right = 0.6 r a path contributes r^k, so with fixed paths the pixel is a polynomial of
    degree max_depth - 1 in r (Chebyshev fit on 17 values, 5 held out). Default rr_depth 5 gives >= 1% residual; rr_depth 100 < 5e-6."""
    on = Q1.groove_line("sun", 5, 9, "independent", "scale", 64, SEEDS[1])
    off = Q1.groove_line("sun", 100, 9, "independent", "scale", 64, SEEDS[1])
    assert on["heldout_max_rel_residual"] > 5e-3
    assert off["heldout_max_rel_residual"] < 5e-6


@pytest.mark.parametrize(
    "emitter,sampler,blend",
    [("constant", "independent", None), ("sun+sky", "independent", None), ("sun", "stratified", None), ("sun", "independent", 0.7)],
)
def test_q1b_other_random_number_consumers_do_not_depend_on_reflectance(emitter, sampler, blend):
    """Q1b: constant emitter (MIS between BSDF and emitter sampling), two emitters (emitter selection), the stratified sampler and
    blendbsdf with a constant brightness weight all keep paths shared (same polynomial test, < 5e-6)."""
    r = Q1.groove_line(emitter, 100, 9, sampler, "scale", 64, SEEDS[2], blend=blend)
    assert r["heldout_max_rel_residual"] < 5e-6


def test_q1b_exact_zero_reflectance_does_not_shift_the_sampler():
    """Q1b: the integrator stops a path whose throughput is exactly 0 (path.cpp: ``throughput_max != 0``), which could change how many random
    numbers a pixel consumes; measured: it does not (reason not established: see RESULT.md). Check that the pixel for
    rho_left = 0 (and 1e-6) still lies on the polynomial of the rho > 0 renders (residual / image max < 5e-5; extrapolation error ~6e-6)."""
    r = Q1.groove_line("sun", 100, 9, "independent", "left", 64, SEEDS[3], extra_test=(1e-6, 0.0))
    assert r["extra_t_0_max_abs_residual_over_image_max"] < 5e-5
    assert r["extra_t_1e-06_max_abs_residual_over_image_max"] < 5e-5


def test_q1_reflectance_update_in_place_reaches_every_material():
    """Guard for the in-place update: shapes with identical BSDF properties are merged by Mitsuba (see RESULT.md), which would make
    one traverse key control several faces. The helper scenes use distinct initial values, so every material has its own key."""
    _scene, params, _case, present = crn.mixed_pixel_scene("B2")
    keys = {crn.reflectance_key(params, k) for k in present}
    assert len(keys) == 6
    sc, p = crn.groove_scene("sun")
    assert any(k.startswith("face_l.") for k in p.keys()) and any(k.startswith("face_r.") for k in p.keys())  # noqa: SIM118
    assert np.isfinite(crn.render(sc, 4, 1)).all()
