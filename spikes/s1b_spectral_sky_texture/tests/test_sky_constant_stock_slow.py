"""WP-0.3b C4 and the stock-emitter limits: what ``constant``, ``envmap`` and ``sunsky`` do.

1. ``constant`` with a flat radiance of 1 lights a horizontal open Lambertian plate exactly: film_j = rho * int R_j
   (K_sky,iso = rho). Oracle: closed form E = pi L, L_r = rho E / pi, so the ratio film_j / (rho int R_j) is 1.
2. A plate tilted by 60 degrees with no ground: ``constant`` lights from the whole sphere, so the ratio is still
   1.0, while the dome's isotropic basis (upper hemisphere only) has the closed form (1 + cos 60 deg) / 2 = 0.75
   (the view factor of a tilted plane to the upper hemisphere). The textured dome with g = 1 reproduces 0.75, which
   checks the closed form independently of the claim about ``constant``.
3. ``envmap`` (white RGB bitmap) renders exactly 0 in bands beyond 850 nm and ``sunsky`` exactly 0 beyond 740 nm
   (4 nm bands centred at 900, 1650 nm and, for sunsky, 760 nm), against a positive control (the same scenes are
   non-zero at 550 nm: 1.05 and 0.41 measured, and ``constant`` is 1.0 within 1 % at the same bands, so a zero is
   not a broken scene). The exact-zero assertions need no tolerance: the emitter's value is 0 there.

Tolerances. Render noise: 16 hashed seeds x 256 spp x 256 px (1 048 576 samples); the committed iso_open run
(outputs/a5_constant_scalar_spectral.json) has a per-sample relative SD of about 2.0, so the worst band's relative SE is
about 2.0 / 1024 = 2e-3. Ratios to a closed form are asserted within 1 % (5 SE) and |z| < 5 (SE from the 16 seeds,
t_15: P(|t| > 5) = 1.6e-4 per band). Differences between 1.0 and 0.75 (25 %) are > 100 SE: asserted > 10 SE. Zeros are exact.
Seeds: numpy SeedSequence bases below, independent of every committed run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import s1lib  # noqa: E402
import w3b_lib as W  # noqa: E402

N_SEEDS, SPP = 16, 256
BASE_TILT, BASE_STOCK = 4401, 4402


def _tilt(beta_deg: float):
    return mi.ScalarTransform4f().rotate([1, 0, 0], beta_deg) @ mi.ScalarTransform4f().scale([10.0, 10.0, 1.0])


def _constant_scene(bs, to_world=None):
    d = W.plate_scene_dict(bs, to_world=to_world)
    d["sky"] = {"type": "constant", "radiance": s1lib.flat_spectrum(1.0).to_mitsuba()}
    return mi.load_dict(d)


@pytest.fixture(scope="module")
def tilt_results() -> dict:
    mi.set_variant("scalar_spectral")
    bs = W.bands14()
    rho_int = W.rho_integrals(bs)
    seeds = s1lib.derive_seeds(BASE_TILT, N_SEEDS)
    out = {"rho_int": rho_int}
    for beta in (0.0, 60.0):
        out[f"constant_{beta:.0f}"] = s1lib.compare_bands(W.band_means(_constant_scene(bs, _tilt(beta)), seeds, SPP), rho_int)
    out["dome_60"] = s1lib.compare_bands(
        W.band_means(W.texdome_scene(bs, "iso", "open", 1.0e3, to_world=_tilt(60.0)), seeds, SPP), 0.75 * rho_int
    )
    return out


@pytest.mark.slow
def test_wp03b_constant_open_horizontal_plate_transfer_equals_reflectance(tilt_results: dict) -> None:
    c = tilt_results["constant_0"]
    assert np.all(np.abs(c["rel_err"]) < 0.01), c["rel_err"]
    assert np.all(np.abs(c["z"]) < 5.0), c["z"]


@pytest.mark.slow
def test_wp03b_constant_on_tilted_plate_is_full_sphere_not_dome_isotropic_basis(tilt_results: dict) -> None:
    rho_int = tilt_results["rho_int"]
    c = tilt_results["constant_60"]
    # constant lights a tilted plate from the lower hemisphere too: ratio 1.0, as on the horizontal plate
    assert np.all(np.abs(c["rel_err"]) < 0.01), c["rel_err"]
    assert np.all(np.abs(c["z"]) < 5.0), c["z"]
    # the dome's isotropic basis: (1 + cos 60 deg) / 2 = 0.75 in closed form; constant differs from it by 25 % (> 10 SE)
    dome_iso = (1.0 + math.cos(math.radians(60.0))) / 2.0
    assert dome_iso == pytest.approx(0.75, rel=1e-12, abs=0)
    assert np.all(np.abs(c["mean"] - dome_iso * rho_int) > 10.0 * c["se"])
    assert np.all(np.abs(c["mean"] / rho_int - dome_iso) > 0.2)


@pytest.mark.slow
def test_wp03b_dome_isotropic_basis_on_tilted_plate_matches_closed_form(tilt_results: dict) -> None:
    c = tilt_results["dome_60"]
    assert np.all(np.abs(c["rel_err"]) < 0.01), c["rel_err"]
    assert np.all(np.abs(c["z"]) < 5.0), c["z"]


def _narrow_bands(centres_nm: list[float]) -> s1lib.BandSet:
    srfs = tuple(s1lib.gaussian_srf(c, 4.0) for c in centres_nm)
    return s1lib.BandSet(tuple(f"band_{i:03d}" for i in range(len(srfs))), np.array(centres_nm), np.full(len(srfs), 4.0), srfs)


def _stock_ratio(emitter: dict, centres_nm: list[float], seed: int) -> np.ndarray:
    """film_j / (rho int R_j) for a flat rho = 0.5 plate under the emitter; 8 x 8 px, 2 m x 2 m view, 1024 spp."""
    bs = _narrow_bands(centres_nm)
    wl = s1lib.regular_grid_nm(s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM, 5.0)
    rho = s1lib.TabulatedSpectrum(wl, np.full_like(wl, 0.5))
    d = W.plate_scene_dict(bs, bsdf={"type": "diffuse", "reflectance": rho.to_mitsuba()}, half_m=1.0, px=8)
    d["sky"] = emitter
    img = np.array(mi.render(mi.load_dict(d), spp=1024, seed=seed), dtype=np.float64)
    srf_int = np.array([s1lib.srf_integral_nm(s) for s in bs.srfs])
    return img.reshape(-1, len(centres_nm)).mean(axis=0) / (0.5 * srf_int)


@pytest.mark.slow
def test_wp03b_envmap_is_exactly_zero_beyond_850nm_and_sunsky_beyond_740nm() -> None:
    mi.set_variant("scalar_spectral")
    seed = s1lib.derive_seeds(BASE_STOCK, 1)[0]
    envmap = {"type": "envmap", "bitmap": mi.Bitmap(np.ones((16, 32, 3), dtype=np.float32))}
    sunsky = {"type": "sunsky", "sun_direction": [0.5, 0.0, 0.866]}
    constant = {"type": "constant", "radiance": s1lib.flat_spectrum(1.0).to_mitsuba()}
    far = [900.0, 1650.0]
    r_env = _stock_ratio(envmap, [550.0, *far], seed)
    assert r_env[0] > 0.5, r_env  # positive control: a visible band is lit
    assert np.all(r_env[1:] == 0.0), r_env  # exact zero beyond the D65 limit (830 nm)
    r_sun = _stock_ratio(sunsky, [550.0, 760.0, *far], seed)
    assert r_sun[0] > 0.1, r_sun  # positive control (measured 0.41 for this sun position)
    assert np.all(r_sun[1:] == 0.0), r_sun  # exact zero beyond sunsky's 720 nm table
    # the same bands under `constant` are lit: the zeros come from the emitter, not from the scene
    r_const = _stock_ratio(constant, [760.0, *far], seed)
    assert np.all(np.abs(r_const - 1.0) < 0.01), r_const  # flat rho and flat L leave no wavelength noise: measured 0.99986 in every band
