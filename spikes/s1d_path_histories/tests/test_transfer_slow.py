"""Histories against oracles: closed forms, radiosity, brute force, geometry and Mitsuba.

Every Monte Carlo comparison asserts |z| < 5 with a standard error from independent renders
(seeds hashed with SeedSequence) and an absolute tolerance that a wrong weight would exceed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import common as C
import scenes as S
import tracer as T
from transfer import render_blocks

pytestmark = pytest.mark.slow


def test_plate_units():
    """K_dir = rho cos(zenith)/pi per unit irradiance normal to the beam; K_sky per unit radiance
    of the basis: iso rho, 1 + 1.5 mu gives 2 rho. Deterministic for sun and iso (1e-5: float32);
    the zenith basis has Monte Carlo noise of about 3e-4 at 1024 samples x 64 pixels."""
    shapes = {"plate": {"type": "rectangle", "to_world": S._transform().scale([50, 50, 1])}}
    scene = S.build(shapes, [0], S.lambert(1), 1)
    sun = T.sun_direction(35.0, 20.0)
    t = T.trace(scene, T.Camera(8, 8, 1.0, 10.0), sun, (S.iso, S.zenith), 1024, 3, C.generator(1))
    k = t.histories.expand(np.array([[0.4]])).mean(axis=1)[:, 0]
    assert k[0] == pytest.approx(0.4 * math.cos(math.radians(35.0)) / math.pi, rel=1e-5, abs=0)
    assert k[1] == pytest.approx(0.4, rel=1e-5, abs=0)
    assert k[2] == pytest.approx(0.8, rel=3e-3, abs=0)


def test_leaf_sheet_reflectance_and_transmittance():
    """R = rho + tau^2 r / (1 - rho r) for a sheet over a floor: both leaf symbols and their
    interreflection. Ignoring transmission would be wrong by more than 20 %."""
    import q1_groove_and_units as Q

    leaf = Q.leaf_and_plate(n_seeds=8, spp=64)["leaf_sheet"]
    assert np.abs(leaf["z"]).max() < 5
    assert np.abs(leaf["rel_err"]).max() < 0.02


def test_v_groove_against_radiosity():
    """S1c's independent 2-D radiosity solution, rho up to 0.9, sun and constant sky."""
    import q1_groove_and_units as Q

    result = Q.groove(n_seeds=8, spp=128, max_depth=30)
    for emitter in ("sun", "constant"):
        assert result[emitter]["max_abs_z"] < 5
        assert np.abs(result[emitter]["image_mean_rel_err"]).max() < 0.01


def test_box_city_against_mitsuba():
    """Sun and four sky bases against Mitsuba's path. Image-mean tolerance 1 %: the standard
    error is below 0.2 %, and dropping the second bounce alone changes the image by several %."""
    import q1_unbiased as Q

    result = Q.box_city(n_seeds=8, spp=64)
    for name, channel in result["channels"].items():
        assert channel["pixel_z_rms"] < 1.3, name  # 8 seeds: Student t has RMS about 1.1
        assert np.abs(channel["image_mean_z"]).max() < 5, name
        assert np.abs(channel["image_mean_rel_diff"]).max() < 0.01, name


def test_agrees_with_s1c_on_mixed_pixels():
    import q1_unbiased as Q

    result = Q.s1c_mixed_pixel(n_seeds=8, spp=64)
    assert result["pixel_z_rms"] < 1.3
    assert np.abs(result["image_mean_z"]).max() < 5


def test_gloss_against_brute_force():
    """Diffuse + Schlick gloss. Treating the gloss surface as Lambertian is wrong by > 10 %."""
    import q5_gloss as Q

    result = Q.run(n_seeds=8, spp=256, depth=8)
    for name in ("sun", "constant_sky"):
        assert result[name]["column_z_max"] < 5.5  # 128 values with 14 degrees of freedom
        z = result[name]["image_mean_rel_diff"] / result[name]["image_mean_rel_se"]
        assert np.abs(z).max() < 5
        assert np.abs(result[name]["image_mean_rel_diff"]).max() < 0.03


def test_truth_labels_against_geometry():
    """Binomial fractions: max |z| over 4096 pixels below 5; image means below 1e-3."""
    import q6_truth as Q

    result = Q.run(res=64, spp=256)
    for name in ("box_abundance", "shadow_fraction", "mixed_pixel_abundance"):
        assert result[name]["max_z"] < 5, name
        assert abs(result[name]["mean"]) < 1e-3, name
    assert result["instance_wrong_pure_pixels"] == 0
    assert result["abundance_sum_error_max"] < 1e-9


def _boxes(n_materials=6):
    shapes, material, surfaces, _ = S.boxes(n_materials)
    return S.build(shapes, material, surfaces, n_materials), T.Camera(32, 32, 20.0, 100.0)


def test_exact_zero_reflectance_and_new_spectra_need_no_new_trace():
    """With ground and boxes black but material 1, only one-material paths of 1 survive; setting
    a reflectance to zero leaves no NaN and never raises the others. Same histories throughout."""
    scene, camera = _boxes()
    t = T.trace(scene, camera, S.SUN, (S.iso,), 16, 4, C.generator(2))
    table = np.full((6, 1), 0.5)
    full = t.histories.expand(table)
    table[0] = 0.0
    zero = t.histories.expand(table)
    assert np.all(np.isfinite(zero))
    assert np.all(zero <= full + 1e-6)
    assert zero.sum() < 0.9 * full.sum()
    np.testing.assert_array_equal(t.histories.expand(np.zeros((6, 1))), 0.0)
    # pure ground pixels are exactly black when the ground is black
    ground = t.truth.abundance.reshape(-1, 6)[:, 0] == 1
    assert ground.any()
    assert np.all(zero[0, ground] == 0)


def test_same_seed_same_result_and_tiles_cover_the_image():
    scene, camera = _boxes()
    table = S.spectra(6, 3)
    wavelength = np.array([500.0, 1000.0, 2000.0])

    def image():
        out = np.zeros((2, 32, 32, 3), np.float32)
        for b in render_blocks(
            scene, camera, S.SUN, (S.iso,), 8, 3, wavelength, table, seed=5, tile=20
        ):
            rows, cols = b.k_dir.shape[:2]
            out[0, b.row : b.row + rows, b.col : b.col + cols] = b.k_dir
            out[1, b.row : b.row + rows, b.col : b.col + cols] = b.k_sky[0]
        return out

    a = image()
    np.testing.assert_array_equal(a, image())
    assert a.min() >= 0
    assert np.all(a[1].max(axis=-1) > 0)  # every pixel of every tile was written
