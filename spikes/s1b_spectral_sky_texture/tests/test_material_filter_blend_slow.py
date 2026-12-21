"""WP-0.3b C8 and C9: index-map filtering and ``blendbsdf`` brightness weights.

C8. Bilinear filtering of an index map invents mixtures of non-adjacent materials. On the B2 map (a random label per
texel, 3.75 texels per pixel) with the ``chain`` and ``bitplane`` trees, 16 hashed seeds x 256 spp x 256 px:
- nearest filtering: image-mean error per band < 1 % (measured about 0.45 %; the relative SE of an image mean here is about
  3e-3) and |z| < 5;
- bilinear filtering: the image-mean error in some band exceeds 5 % (measured 8-10 % for this map, 9.6-9.7 % averaged over
  four label draws in outputs/w3b_renders_bilinear.json) and its per-pixel errors exceed 50 % somewhere; the difference between
  the two exceeds 4 % (at least 13 SE).
Oracle: the same area-weighted mixture ``b_material_checks.expected_image`` for both.

C9. ``blendbsdf`` weights. Under a flat ``constant`` sky an open plate with ``blendbsdf(weight w, black, diffuse rho)`` has
film_j = min(w, 1) rho int R_j (closed form: E = pi L, the blend is (1 - w) 0 + w rho; ``blendbsdf`` clips w to [0, 1]).
- w = 0.5 gives 0.5, w = 1 gives 1, and w = 1.5 gives 1 (the unblended material), not 1.5: it is > 10 SE from 1.5 x
  and within 1 % and 5 SE of 1 x. The ``material.brightness_blend`` helper refuses a map above 1.
- Brightness above 1 goes into the spectrum: weight 0.6 over 1.5 rho gives 0.9 rho (product <= 1).
- The B3 case (brightness x index, brightness s in [0.2, 1] per texel) through ``blendbsdf`` weights: ``geometry`` (1-channel face
  attribute) and ``chain`` (1-channel bitmap): image mean per band within 1 % and |z| < 5; per-pixel z RMS in [0.85, 1.35]
  (t_15: 1.07); a prediction that ignores the brightness (the B2 mixture) is rejected (z RMS > 5).
Tolerances as in test_material_b2_slow.py (16 seeds x 512 spp: worst band relative SE of an image mean about 2.2e-3, so 1 % is 4.5 SE).
Seeds: SeedSequence bases below.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import b_material_checks as B  # noqa: E402
import material as M  # noqa: E402
import s1lib  # noqa: E402
import w3b_lib as W  # noqa: E402

BASE_FILTER, BASE_BLEND, BASE_B3 = 4431, 4432, 4433


def _image_mean_stats(imgs: np.ndarray, exp: np.ndarray) -> dict:
    per_seed = imgs.mean(axis=(1, 2))
    c = s1lib.compare_bands(per_seed, exp.mean(axis=(0, 1)))
    mean, se = imgs.mean(axis=0), imgs.std(axis=0, ddof=1) / math.sqrt(imgs.shape[0])
    z = (mean - exp) / se
    return {
        "rel": c["rel_err"],
        "z": c["z"],
        "pixel_rel_max": float(np.max(np.abs(mean / exp - 1.0))),
        "pixel_z_rms": float(np.sqrt(np.mean(z**2))),
    }


@pytest.fixture(scope="module", params=["chain", "bitplane"])
def filtering(request: pytest.FixtureRequest) -> dict:
    mi.set_variant("scalar_spectral")
    bs = W.bands14()
    cases = B.b_cases()
    spectra = M.material_library(cases["B2"].n_materials)
    seeds = s1lib.derive_seeds(BASE_FILTER, 32)
    out = {}
    for name in ("B2", "B2_bilinear"):
        scene = B.build_scene(request.param, cases[name], bs, spectra)
        imgs = W.render_hero(scene, seeds, 256)
        out[name] = _image_mean_stats(imgs, B.expected_image(cases[name], bs, spectra))
    return out


@pytest.mark.slow
def test_wp03b_nearest_filtered_index_map_is_unbiased_at_image_and_pixel_scale(filtering: dict) -> None:
    n = filtering["B2"]
    assert np.all(np.abs(n["rel"]) < 0.01), n["rel"]
    assert np.all(np.abs(n["z"]) < 5.0), n["z"]
    assert 0.85 < n["pixel_z_rms"] < 1.30, n["pixel_z_rms"]


@pytest.mark.slow
def test_wp03b_bilinear_filtered_index_map_error_exceeds_nearest_by_4_percent(filtering: dict) -> None:
    n, b = filtering["B2"], filtering["B2_bilinear"]
    assert np.max(np.abs(b["rel"])) > 0.05, b["rel"]
    assert np.max(np.abs(b["rel"])) - np.max(np.abs(n["rel"])) > 0.04
    assert b["pixel_rel_max"] > 0.3, b["pixel_rel_max"]
    assert b["pixel_z_rms"] > 2.5, b["pixel_z_rms"]  # well outside t_31 (1.03)


def _blend_scene(bs, weight: float, spectrum: s1lib.TabulatedSpectrum):
    bsdf = {
        "type": "blendbsdf",
        "weight": weight,
        "bsdf_0": M.BLACK_DIFFUSE,
        "bsdf_1": {"type": "diffuse", "reflectance": spectrum.to_mitsuba()},
    }
    d = W.plate_scene_dict(bs, bsdf=bsdf)
    d["sky"] = {"type": "constant", "radiance": s1lib.flat_spectrum(1.0).to_mitsuba()}
    return mi.load_dict(d)


@pytest.fixture(scope="module")
def blend() -> dict:
    mi.set_variant("scalar_spectral")
    bs = W.bands14()
    rho = s1lib.plate_reflectance_spectrum()
    rho_int = W.rho_integrals(bs)
    seeds = s1lib.derive_seeds(BASE_BLEND, 16)
    out = {"rho_int": rho_int}
    for w in (0.5, 1.0, 1.5):
        out[w] = s1lib.compare_bands(W.band_means(_blend_scene(bs, w, rho), seeds, 256), min(w, 1.0) * rho_int)
    boosted = s1lib.TabulatedSpectrum(rho.wavelength_nm, 1.5 * rho.values)
    assert float(np.max(boosted.values)) <= 1.0
    out["boosted"] = s1lib.compare_bands(W.band_means(_blend_scene(bs, 0.6, boosted), seeds, 256), 0.9 * rho_int)
    return out


@pytest.mark.slow
@pytest.mark.parametrize(("w", "w_eff"), [(0.5, 0.5), (1.0, 1.0), (1.5, 1.0)])
def test_wp03b_blendbsdf_weight_is_clipped_to_one(blend: dict, w: float, w_eff: float) -> None:
    c = blend[w]
    assert np.all(np.abs(c["rel_err"]) < 0.01), c["rel_err"]  # expected value min(w, 1) rho int R
    assert np.all(np.abs(c["z"]) < 5.0), c["z"]
    if w > 1.0:  # the weight 1.5 does NOT give 1.5 x: rejected at > 10 SE
        assert np.all(np.abs(c["mean"] - w * blend["rho_int"]) > 10.0 * c["se"])


@pytest.mark.slow
def test_wp03b_brightness_above_one_goes_into_the_spectrum(blend: dict) -> None:
    c = blend["boosted"]
    assert np.all(np.abs(c["rel_err"]) < 0.01), c["rel_err"]
    assert np.all(np.abs(c["z"]) < 5.0), c["z"]
    brightness = np.array([[0.5, 1.5]])
    with pytest.raises(ValueError, match="clips"):
        M.brightness_blend(M.BLACK_DIFFUSE, brightness)


@pytest.fixture(scope="module", params=["geometry", "chain"])
def b3(request: pytest.FixtureRequest) -> dict:
    mi.set_variant("scalar_spectral")
    bs = W.bands14()
    case = B.b_cases()["B3"]
    spectra = M.material_library(case.n_materials)
    imgs = W.render_hero(B.build_scene(request.param, case, bs, spectra), s1lib.derive_seeds(BASE_B3, 16), 512)
    ignoring_brightness = B.MapCase("B2", case.index_map, None, case.n_materials)
    return {
        "imgs": imgs,
        "exp": B.expected_image(case, bs, spectra),
        "exp_no_brightness": B.expected_image(ignoring_brightness, bs, spectra),
    }


@pytest.mark.slow
def test_wp03b_b3_brightness_times_index_through_blendbsdf(b3: dict) -> None:
    st = _image_mean_stats(b3["imgs"], b3["exp"])
    assert np.all(np.abs(st["rel"]) < 0.01), st["rel"]
    assert np.all(np.abs(st["z"]) < 5.0), st["z"]
    assert 0.85 < st["pixel_z_rms"] < 1.35, st["pixel_z_rms"]
    wrong = _image_mean_stats(b3["imgs"], b3["exp_no_brightness"])
    assert wrong["pixel_z_rms"] > 5.0, wrong["pixel_z_rms"]
