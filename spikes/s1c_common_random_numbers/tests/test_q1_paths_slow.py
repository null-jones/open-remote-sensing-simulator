"""Q1: identical light paths across wavelengths (monochrome-equivalent CPU variant ``scalar_rgb``, channel 0)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from conftest import run_spike_script

import crn
import q1_paths as Q1
import q1c_zero as Q1C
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


def test_q1b_exact_zero_reflectance_decorrelates_scalar_rgb_and_the_keep_alive_channel_fixes_it():
    """Q1c / review finding 1 (replaces the vacuous earlier zero-reflectance test, whose pixels were deterministic).

    Noisy scene: V-groove under a ``constant`` sky, rho_right 0.6, roulette off (rr_depth 100 > max_depth 9), 32 spp, 4 hashed seeds
    (``SeedSequence``, base 20270502). Reference: rho_left = 1e-6, which shares its paths with every positive reflectance. On the right face
    (noisy interreflection sum, relative noise ~0.34):
    - **documented negative result:** rho_left exactly 0 on ``scalar_rgb`` stops paths early (``throughput_max == 0``), shifts the per-pixel sampler
      stream and decorrelates the render: RMS relative difference > 0.05 (observed 0.21-0.26, noise level 0.34); control rho_left 1e-5 shares: < 1e-4;
    - **fix:** RGB with a keep-alive channel (channel 2 = 0.5 for every material) keeps throughput positive; channel 0 (true zero) then matches the
      reference to < 1e-5 (observed 2.4-3.0e-6, which is the physical effect of 1e-6 left reflectance);
    - packing: a material that is zero in *every* packed channel fails like the plain zero render; one zero channel among positive channels is harmless
      (max over channels keeps the path alive): < 1e-5.
    """
    r = Q1C.measure("scalar_rgb")
    for row in r["rows"]:
        assert row["zero_vs_ref_rms_rel"] > 0.05
        assert row["positive_vs_ref_max_rel"] < 1e-4
        assert row["keepalive_ch0_vs_ref_max_rel"] < 1e-5
        assert row["packed_all_zero_left_vs_ref_rms_rel"] > 0.05
        assert row["packed_one_zero_channel_ch0_vs_ref_rms_rel"] < 1e-5


def test_q1b_exact_zero_reflectance_is_harmless_in_the_wavefront_variant(tmp_path):
    """Q1c: in ``metal_ad_mono`` every sample has its own random stream, so a zero reflectance does not shift anything: RMS relative difference
    to the 1e-6 reference < 1e-5 (observed 9e-7, float32). Own process (one Mitsuba variant per process); skipped when Metal is unavailable."""
    probe = subprocess.run(
        [sys.executable, "-c", "import mitsuba as mi; mi.set_variant('metal_ad_mono')"], capture_output=True, check=False
    )
    if probe.returncode != 0:
        pytest.skip("metal_ad_mono is not available on this machine")
    run_spike_script(["q1c_zero.py", "metal_ad_mono"], tmp_path)
    rows = json.loads((tmp_path / "q1c_zero_metal_ad_mono.json").read_text())["rows"]
    assert max(r["zero_vs_ref_rms_rel"] for r in rows) < 1e-5


def test_q1_reflectance_update_in_place_reaches_every_material():
    """Guard for the in-place update: shapes with identical BSDF properties are merged by Mitsuba (see RESULT.md), which would make
    one traverse key control several faces. The helper scenes use distinct initial values, so every material has its own key."""
    _scene, params, _case, present = crn.mixed_pixel_scene("B2")
    keys = {crn.reflectance_key(params, k) for k in present}
    assert len(keys) == 6
    sc, p = crn.groove_scene("sun")
    assert any(k.startswith("face_l.") for k in p.keys()) and any(k.startswith("face_r.") for k in p.keys())  # noqa: SIM118
    assert np.isfinite(crn.render(sc, 4, 1)).all()
