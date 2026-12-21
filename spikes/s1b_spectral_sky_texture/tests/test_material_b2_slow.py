"""WP-0.3 check B2 at a low sample count: pixels that straddle several material regions give
the area-weighted mean of the region radiances, per band (linear sub-pixel mixing).

Scene (b_material_checks.py, case B2): a 60 x 60 texel map with a random label in [0, 6) per
texel over a 16 x 16 px orthographic view (3.75 texels per pixel, so texel edges cut pixels at
fractional positions; every pixel mixes several materials). Sun only. Mechanisms tested:
- ``geometry``: one triangle mesh per material (texel quads), stock C++ only;
- ``bitplane``: a balanced ``blendbsdf`` tree driven by nearest-filtered 1-channel bit-plane bitmaps;
- ``pytexture``: the Python-registered ``orss_spectral_index`` texture.

Oracle: film_pj = (cos 35 deg / pi) sum_k f_pk integral R_j rho_k E dl, where f_pk is the exact
area fraction of pixel p covered by texels of material k (products of 1-D interval overlaps).

Tolerances (from outputs/b_geometry_scalar_spectral.csv, 16 seeds x 1024 spp; this test uses
16 seeds x 512 spp, half the samples, so SEs are sqrt(2) = 1.41x larger):
- Image mean per band (average over the 256 pixels): the full run's worst-band relative SE was
  1.52e-3; here about 2.2e-3. Assert |rel err| < 1 % (4.6 SE) and |z| < 5.
- Per pixel: relative SE is ~2 % per pixel and band here, so a 1 % per-pixel test is not
  possible at this sample count. Instead the per-pixel z-scores (t with 15 dof) are tested as a
  distribution: RMS(z) over the 3584 pixel-bands must lie in [0.85, 1.35] (t_15 has RMS 1.074;
  the committed 16-seed runs measured 1.04-1.09 over all bands and 1.02-1.22 per band, outputs/b_*_{scalar,metal_ad}_spectral) and at most 1 % of them may exceed |z| = 4 (t_15: 0.12 %).
- Negative control: the same statistics computed against the *point-sampled* prediction (the
  material under the pixel centre, i.e. no mixing) must fail badly (RMS z > 5), showing that the
  test can tell linear mixing from point sampling.

Run: uv run --project spikes/s1b_spectral_sky_texture pytest spikes/s1b_spectral_sky_texture/tests -m slow
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import b_material_checks as B  # noqa: E402
import material as M  # noqa: E402
import s1lib  # noqa: E402

N_SEEDS = 16
TEST_BASE_SEED = 777  # numpy SeedSequence base; independent of every committed run's seeds
SPP = 512
REF_IMAGE_MEAN_REL_SE = 1.52e-3  # worst band, outputs/b_geometry_scalar_spectral.csv case B2 (16 x 1024 spp)


def _render(mechanism: str) -> dict:
    mi.set_variant("scalar_spectral")
    if mechanism == "pytexture":
        M.register_spectral_index_texture()
    case = B.b_cases()["B2"]
    bs = s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0)
    spectra = M.material_library(case.n_materials)
    scene = B.build_scene(mechanism, case, bs, spectra)
    imgs = np.array([s1lib.render_band_images(scene, SPP, seed) for seed in s1lib.derive_seeds(TEST_BASE_SEED, N_SEEDS)])
    return {"imgs": imgs, "expected": B.expected_image(case, bs, spectra), "case": case, "bands": bs, "spectra": spectra}


@pytest.fixture(scope="module", params=["geometry", "bitplane", "pytexture"])
def b2(request: pytest.FixtureRequest) -> dict:
    return _render(request.param)


def _point_sampled_prediction(case: B.MapCase, bs: s1lib.BandSet, spectra: list) -> np.ndarray:
    """Radiance of the material under each pixel centre (no sub-pixel mixing)."""
    n = B.IMAGE_PX
    t = case.index_map.shape[0]
    centres = (np.arange(n) + 0.5) / n * 2.0 - 1.0  # x of columns; rows run from y = +1 down
    cols = np.floor((centres + 1.0) / 2.0 * t).astype(int)
    rows = np.floor((centres[::-1] + 1.0) / 2.0 * t).astype(int)
    k = case.index_map[rows[:, None], cols[None, :]]
    e_sun = s1lib.solar_like_irradiance_spectrum()
    c = math.cos(math.radians(B.SUN_ZENITH_DEG)) / math.pi
    per_material = np.array([[c * s1lib.integrate_product(srf, [rho, e_sun]) for srf in bs.srfs] for rho in spectra])
    return per_material[k]


@pytest.mark.slow
def test_wp03_b2_every_pixel_is_mixed(b2: dict) -> None:
    frac = B.material_fractions(b2["case"])
    assert np.allclose(frac.sum(axis=2), 1.0)
    assert np.all(frac.max(axis=2) < 0.999)  # no pixel is covered by a single material


@pytest.mark.slow
def test_wp03_b2_image_mean_matches_area_weighted_mixing(b2: dict) -> None:
    imgs, exp = b2["imgs"], b2["expected"]
    per_seed = imgs.mean(axis=(1, 2))  # (seeds, bands)
    mean = per_seed.mean(axis=0)
    se = per_seed.std(axis=0, ddof=1) / math.sqrt(N_SEEDS)
    e = exp.mean(axis=(0, 1))
    rel = mean / e - 1.0
    assert np.all(np.abs(rel) < 0.01), rel
    assert np.all(np.abs((mean - e) / se) < 5.0)
    assert np.max(se / mean) < 2.5 * math.sqrt(2.0) * REF_IMAGE_MEAN_REL_SE  # noise guard


@pytest.mark.slow
def test_wp03_b2_per_pixel_linear_mixing(b2: dict) -> None:
    imgs, exp = b2["imgs"], b2["expected"]
    mean = imgs.mean(axis=0)
    se = imgs.std(axis=0, ddof=1) / math.sqrt(N_SEEDS)
    z = (mean - exp) / se
    rms = float(np.sqrt(np.mean(z**2)))
    assert 0.85 < rms < 1.35, rms
    assert float(np.mean(np.abs(z) > 4.0)) < 0.01


@pytest.mark.slow
def test_wp03_b2_negative_control_point_sampling_is_rejected(b2: dict) -> None:
    imgs = b2["imgs"]
    mean = imgs.mean(axis=0)
    se = imgs.std(axis=0, ddof=1) / math.sqrt(N_SEEDS)
    wrong = _point_sampled_prediction(b2["case"], b2["bands"], b2["spectra"])
    rms_wrong = float(np.sqrt(np.mean(((mean - wrong) / se) ** 2)))
    assert rms_wrong > 5.0, rms_wrong
