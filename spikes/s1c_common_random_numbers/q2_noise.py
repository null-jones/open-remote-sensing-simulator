"""Q2 (noise sharing) and Q3a (per-wavelength image mean vs the area-weighted mixture) for the mixed-pixel scenes.

Usage: python q2_noise.py VARIANT MAP N_SEEDS SPP [--sampler independent|stratified]

For each seed, every transfer-grid node (5 nm) the band response touches is rendered (same seed at every wavelength);
the 14 band values are assembled as in ADR-0001 with the S1b sun spectrum E(lambda) as the (outside-the-renderer) source:
band_pj = sum_i A_ji K_p(lambda_i), A from ``crn.assembly_matrix`` with weight E (this is S1b's film quantity, so
the numbers are directly comparable). Statistics are S1b b5's: relative error e = x / x_expected - 1 per pixel, band, seed.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

import crn
import s1lib

BASE_SEED = 20270402


def material_band_matrix(bs, spectra) -> np.ndarray:
    """G[j, k] = (cos/pi) integral R_j rho_k E dl, exact (S1's piecewise-polynomial quadrature): the 14-band spectrum of pure material k."""
    e_sun = s1lib.solar_like_irradiance_spectrum()
    return np.array([[crn.COS_SUN_OVER_PI * s1lib.integrate_product(srf, [rho, e_sun]) for rho in spectra] for srf in bs.srfs])


def mixture_residual(bands: np.ndarray, g: np.ndarray) -> dict:
    """How far is each single-render pixel spectrum from *some* mixture of the 6 materials?

    Least-squares fit of every (seed, pixel) spectrum (14 bands) to the columns of G (14 x 6), no constraints; residual
    RMS over bands divided by the spectrum's RMS. A spectrum whose bands share the same sub-pixel samples is exactly a
    mixture (residual at float32 level) however large its error in the mixture *fractions* is; with decorrelated bands it is not.
    Also reports the SD of the fitted fractions' sum minus the true sum (the geometric noise that no renderer can avoid at this spp).
    """
    flat = bands.reshape(-1, bands.shape[-1]).T  # (14, K*H*W)
    w, *_ = np.linalg.lstsq(g, flat, rcond=None)
    res = flat - g @ w
    rel = np.sqrt(np.mean(res**2, axis=0)) / np.sqrt(np.mean(flat**2, axis=0))
    return {"mixture_residual_median": float(np.median(rel)), "mixture_residual_max": float(np.max(rel))}


def stats_from_bands(bands: np.ndarray, expected: np.ndarray, n_boot: int = 1000, g: np.ndarray | None = None) -> dict:
    """bands (K, H, W, N) per-seed band values; expected (H, W, N). S1b b5 definitions plus bootstrap CIs (over seeds)."""
    k, _h, _w, n = bands.shape
    e = bands / expected[None] - 1.0
    sd_one = e.std(axis=0, ddof=1)

    def corr(ee: np.ndarray, lag: int) -> float:
        flat = ee.reshape(-1, n)
        flat = flat - flat.mean(axis=0)
        sd = flat.std(axis=0)
        ok = (sd[: n - lag] > 0) & (sd[lag:] > 0)
        if not ok.any():
            return float("nan")
        c = (flat[:, : n - lag] * flat[:, lag:]).mean(axis=0) / (sd[: n - lag] * sd[lag:])
        return float(np.mean(c[ok]))

    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 99]))
    boots = {1: [], 7: [], 13: []}
    for _ in range(n_boot):
        idx = rng.integers(0, k, k)
        for lag in boots:
            boots[lag].append(corr(e[idx], lag))
    out = {
        "n_seeds": k,
        "median_rel_sd_one_render": float(np.median(sd_one)),
        "median_spectral_shape_jitter": float(np.median(e.std(axis=3))),
    }
    if g is not None:
        out.update(mixture_residual(bands, g))
    for lag, name in ((1, "adjacent"), (7, "lag7"), (13, "far_lag13")):
        c = corr(e, lag)
        lo, hi = np.nanpercentile(boots[lag], [2.5, 97.5])
        out[f"corr_{name}"] = c
        out[f"corr_{name}_ci95"] = [float(lo), float(hi)]
    return out


def common_sample_prediction(case, bs, spectra, spp: int) -> dict:
    """Prediction (no render) of the statistics of an *ideal common-sample estimator* for the mixed-pixel scene.

    With independent uniform sub-pixel positions the number of samples n_k of pixel p that land on material k is multinomial(spp, f_p),
    so the fraction estimate has covariance (diag f_p - f_p f_p^T) / spp, f_p = true area fractions from texel/pixel overlap (b_material_checks).
    Every band is the same linear mixture, band_j = G_j . fhat_p with G (14 x 6) the pure-material band values (exact quadrature), so
    e_pj = G_j . (fhat - f) / (G_j . f) has covariance C_p = D (G S_p G^T) D, D = diag(1 / (G f_p)).
    Returns the pooled adjacent / lag-7 / lag-13 correlation as the measurement defines it (per band, over pixels; band means removed,
    which are ~0 here), the median per-band SD of e and the median band-to-band shape jitter sqrt(E[(e - mean_j e)^2]).
    """
    g = material_band_matrix(bs, spectra)
    f = crn.B.material_fractions(case).reshape(-1, g.shape[1])
    n = g.shape[0]
    cov_sum = np.zeros((n, n))
    var_one, jit = [], []
    centre = np.eye(n) - np.ones((n, n)) / n
    for fp in f:
        s = (np.diag(fp) - np.outer(fp, fp)) / spp
        d = 1.0 / (g @ fp)
        c = (d[:, None] * (g @ s @ g.T)) * d[None, :]
        cov_sum += c
        var_one.append(np.sqrt(np.diag(c)))
        jit.append(np.sqrt(max(np.trace(centre @ c @ centre) / n, 0.0)))
    cov = cov_sum / len(f)
    sd = np.sqrt(np.diag(cov))
    out = {
        "spp": spp,
        "median_rel_sd_one_render": float(np.median(np.array(var_one))),
        "median_spectral_shape_jitter": float(np.median(jit)),
    }
    for lag, name in ((1, "adjacent"), (7, "lag7"), (13, "far_lag13")):
        out[f"corr_{name}"] = float(np.mean([cov[j, j + lag] / (sd[j] * sd[j + lag]) for j in range(n - lag)]))
    return out


def run(variant: str, map_name: str, n_seeds: int, spp: int, sampler: str, n_bands: int = 14) -> dict:
    crn.set_variant(variant)
    bs = crn.bandset(n_bands)
    grid = crn.grid_nm(bs)
    e_sun = s1lib.solar_like_irradiance_spectrum()
    amat = crn.assembly_matrix(bs, grid, e_sun)  # (14, n_grid), includes E(lambda)
    nodes = np.nonzero(np.abs(amat).sum(axis=0) > 0)[0]
    scene, params, case, present = crn.mixed_pixel_scene(map_name, sampler)
    sp = crn.library()
    exp_bands = crn.B.expected_image(case, bs, sp)  # (H, W, 14), S1b's oracle: area fractions x exact band integrals (E_sun included)
    seeds = s1lib.derive_seeds(BASE_SEED, n_seeds)
    mean_img = np.zeros((n_seeds, len(nodes)))
    bands = np.zeros((n_seeds, crn.IMAGE_PX, crn.IMAGE_PX, len(bs)))
    t0 = time.perf_counter()
    cube_first = None
    for si, seed in enumerate(seeds):
        cube = crn.render_cube(scene, params, present, sp, grid, spp, seed, nodes)  # (n_nodes, H, W)
        mean_img[si] = cube.mean(axis=(1, 2))
        bands[si] = np.einsum("jn,nhw->hwj", amat[:, nodes], cube.astype(np.float64))
        if cube_first is None:
            cube_first = cube
    wall = time.perf_counter() - t0
    st = stats_from_bands(bands, exp_bands, g=material_band_matrix(bs, sp))
    # Q3a: per-wavelength image mean vs the area-weighted mixture (oracle from texel coverage and the tabulated spectra)
    exp_wl = np.array([crn.mixed_expected_at(case, sp, grid[i]).mean() for i in nodes])
    m = mean_img.mean(axis=0)
    se = mean_img.std(axis=0, ddof=1) / math.sqrt(n_seeds)
    z = (m - exp_wl) / se
    # per-pixel, per-wavelength z at a subset of wavelengths
    pix_z = None
    # band-level image mean
    bm = bands.mean(axis=(1, 2))
    bz = (bm.mean(0) - exp_bands.mean(axis=(0, 1))) / (bm.std(0, ddof=1) / math.sqrt(n_seeds))
    st.update(
        {
            "variant": variant,
            "map": map_name,
            "sampler": sampler,
            "spp": spp,
            "n_nodes": len(nodes),
            "base_seed": BASE_SEED,
            "seeds": seeds,
            "wall_s": wall,
            "wavelength_image_mean_max_abs_rel_err": float(np.max(np.abs(m / exp_wl - 1))),
            "wavelength_image_mean_max_abs_z": float(np.max(np.abs(z))),
            "wavelength_image_mean_z_rms": float(np.sqrt(np.mean(z**2))),
            "band_image_mean_max_abs_rel_err": float(np.max(np.abs(bm.mean(0) / exp_bands.mean(axis=(0, 1)) - 1))),
            "band_image_mean_max_abs_z": float(np.max(np.abs(bz))),
            "pure_pixel_note": None,
        }
    )
    del pix_z
    if n_bands == 14:  # per-pixel band arrays only for the 14-band runs (Q4 uses them); the 64-band arrays would be 180 kB each
        np.savez_compressed(
            s1lib.OUTPUT_DIR / f"q2_{variant}_{map_name}_{sampler}_{spp}{'' if n_bands == 14 else f'_{n_bands}bands'}.npz",
            grid_nm=grid[nodes],
            wavelength_image_mean_expected=exp_wl,
            wavelength_image_mean_measured=m,
            wavelength_image_mean_se=se,
            band_mean=bands.mean(0).astype(np.float32),
            band_se=(bands.std(0, ddof=1) / math.sqrt(n_seeds)).astype(np.float32),
            band_expected=exp_bands.astype(np.float32),
        )
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("map")
    ap.add_argument("n_seeds", type=int)
    ap.add_argument("spp", type=int)
    ap.add_argument("--sampler", default="independent")
    ap.add_argument("--n-bands", type=int, default=14)
    a = ap.parse_args()
    s1lib.OUTPUT_DIR.mkdir(exist_ok=True)
    st = run(a.variant, a.map, a.n_seeds, a.spp, a.sampler, a.n_bands)
    print({k: v for k, v in st.items() if k != "seeds"})
    tag = "" if a.n_bands == 14 else f"_{a.n_bands}bands"
    s1lib.write_json(f"q2_{a.variant}_{a.map}_{a.sampler}_{a.spp}{tag}.json", st)


if __name__ == "__main__":
    main()
