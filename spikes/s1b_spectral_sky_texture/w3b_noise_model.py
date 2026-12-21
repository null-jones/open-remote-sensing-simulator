"""WP-0.3b C1: first-principles NumPy model (no Mitsuba) of specfilm hero-wavelength sampling on the
B1/B2 maps, against an ideal common-sample estimator that evaluates every band on every path.

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/w3b_noise_model.py [N_SEEDS]

Model of the film's wavelength sampling (Mitsuba 3.9.1 ``specfilm`` with 14 equal, non-overlapping
bands): each camera sample draws a sub-pixel position and ONE wavelength number u in [0, 1); the 4
lanes sit at u + l/4 (mod 1) of the cumulative response, so lane l falls in band
floor(14 ((u + l/4) mod 1)) and adds X[material at the sub-pixel position, band] to that band only.
Bands j and j+7 are 1/2 of the cumulative response apart, so they are hit by the same two
(of the seven) sample groups and share the sub-pixel positions of those groups.
The ideal estimator evaluates all bands at every sample position (common samples).
Samplers: ``independent`` (iid positions and u) and a ``stratified`` model (jittered grid for the
position; a stratified u over the samples of a pixel, as a permuted jittered 1-D sequence).

Reported (per map, sampler, estimator): per-pixel z RMS against the exact area-weighted mixture
(expectation check of the model), one-render relative SD, adjacent and lag-7 band correlation with a
95% bootstrap CI (over pixels and seeds), shape jitter, and the RMS relative residual of a pixel's
spectrum from the span of the six material spectra. Seeds: numpy SeedSequence(BASE_SEED).
"""

from __future__ import annotations

import math
import sys

import numpy as np

import b_material_checks as B
import material as M
import s1lib

BASE_SEED = 20263101
N_BANDS = 14
BS = s1lib.even_bandset(N_BANDS, 420.0, 2480.0, fwhm_nm=20.0)


def per_material(spectra: list) -> np.ndarray:
    e_sun = s1lib.solar_like_irradiance_spectrum()
    c = math.cos(math.radians(B.SUN_ZENITH_DEG)) / math.pi
    return np.array([[c * s1lib.integrate_product(srf, [rho, e_sun]) for srf in BS.srfs] for rho in spectra])  # (K, N)


def simulate(case: B.MapCase, sampler: str, spp: int, n_seeds: int, rng: np.random.Generator):
    spectra = M.material_library(case.n_materials)
    x_mat = per_material(spectra)
    exp = B.expected_image(case, BS, spectra)  # (16, 16, 14), film row 0 = top
    t, n = case.index_map.shape[0], B.IMAGE_PX
    root = round(math.sqrt(spp))
    hero = np.zeros((n_seeds, n, n, N_BANDS))
    ideal = np.zeros_like(hero)
    pr, pc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    for s in range(n_seeds):
        if sampler == "independent":
            sx, sy, u = rng.random((n, n, spp)), rng.random((n, n, spp)), rng.random((n, n, spp))
        else:
            gi, gj = np.meshgrid(np.arange(root), np.arange(root), indexing="ij")
            sx = (gi.ravel()[None, None, :] + rng.random((n, n, spp))) / root
            sy = (gj.ravel()[None, None, :] + rng.random((n, n, spp))) / root
            perm = rng.permuted(np.broadcast_to(np.arange(spp), (n, n, spp)), axis=2)
            u = (perm + rng.random((n, n, spp))) / spp
        x = -1.0 + 2.0 * (pc[..., None] + sx) / n
        y = 1.0 - 2.0 * (pr[..., None] + sy) / n
        col = np.minimum(((x + 1) / 2 * t).astype(int), t - 1)
        row = np.minimum(((y + 1) / 2 * t).astype(int), t - 1)
        k = case.index_map[row, col]
        ideal[s] = x_mat[k].mean(axis=2)
        pix = (pr * n + pc)[..., None]
        acc = np.zeros(n * n * N_BANDS)
        for lane in range(4):
            b = np.minimum((N_BANDS * ((u + lane / 4.0) % 1.0)).astype(int), N_BANDS - 1)
            np.add.at(acc, (pix * N_BANDS + b).ravel(), x_mat[k, b].ravel())
        hero[s] = acc.reshape(n, n, N_BANDS) * N_BANDS / (4.0 * spp)
    return hero, ideal, exp, x_mat


def lags(e: np.ndarray) -> tuple[float, float, np.ndarray]:
    flat = e.reshape(-1, N_BANDS)
    flat = flat - flat.mean(axis=0)
    cm = np.corrcoef(flat, rowvar=False)
    l1 = np.mean([cm[j, j + 1] for j in range(N_BANDS - 1)])
    l7p = np.array([cm[j, j + 7] for j in range(N_BANDS - 7)])
    return float(l1), float(l7p.mean()), l7p


def metrics(imgs: np.ndarray, exp: np.ndarray, x_mat: np.ndarray, spp: int, rng: np.random.Generator) -> dict:
    k = imgs.shape[0]
    e = imgs / exp[None] - 1.0
    sd_one = e.std(axis=0, ddof=1)
    l1, l7, l7p = lags(e)
    ep = e.reshape(k, -1, N_BANDS)
    boots = []
    for _ in range(300):
        pi = rng.integers(0, ep.shape[1], ep.shape[1])
        si = rng.integers(0, k, k)
        a, b, _ = lags(ep[si][:, pi])
        boots.append((a, b))
    boots = np.array(boots)
    a_mat = x_mat.T
    proj = a_mat @ np.linalg.pinv(a_mat)
    v = imgs.reshape(-1, N_BANDS)
    res = (v - v @ proj.T) / np.broadcast_to(exp[None], imgs.shape).reshape(-1, N_BANDS)
    se = imgs.std(axis=0, ddof=1) / math.sqrt(k)
    z = np.where(se > 0, (imgs.mean(axis=0) - exp) / np.where(se > 0, se, 1.0), 0.0)
    degenerate = bool(np.median(sd_one) < 1e-9)  # zero-variance estimator (pure pixels, common samples): correlations undefined
    return {
        "degenerate_zero_variance": degenerate,
        "image_mean_max_abs_rel_err": float(np.max(np.abs(imgs.mean(axis=(0, 1, 2)) / exp.mean(axis=(0, 1)) - 1.0))),
        "pixel_z_rms": float(np.sqrt(np.mean(z**2))),
        "median_rel_sd_one_render": float(np.median(sd_one)),
        "corr_adjacent": None if degenerate else l1,
        "corr_adjacent_ci95": None if degenerate else np.percentile(boots[:, 0], [2.5, 97.5]).tolist(),
        "corr_lag7": None if degenerate else l7,
        "corr_lag7_ci95": None if degenerate else np.percentile(boots[:, 1], [2.5, 97.5]).tolist(),
        "corr_lag7_pairs": None if degenerate else np.round(l7p, 3).tolist(),
        "shape_jitter_median": float(np.median((e - e.mean(axis=3, keepdims=True)).std(axis=3))),
        "span_residual_rms_rel_median": float(np.median(np.sqrt(np.mean(res**2, axis=1)))),
    }


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    ss = np.random.SeedSequence(BASE_SEED)
    children = ss.spawn(16)
    cases = B.b_cases()
    p = 1.0 / 7.0
    out = {"multinomial_pure_pixel_adjacent_corr": -2 * p / (1 - 2 * p), "rows": []}
    print(f"multinomial pure-pixel adjacent correlation, p = 1/7: {out['multinomial_pure_pixel_adjacent_corr']:.3f}")
    i = 0
    for name in ("B1", "B2"):
        for sampler in ("independent", "stratified"):
            for spp in (256, 1024):
                rng = np.random.default_rng(children[i])
                i += 1
                hero, ideal, exp, x_mat = simulate(cases[name], sampler, spp, n_seeds, rng)
                row = {"map": name, "sampler": sampler, "spp": spp, "n_seeds": n_seeds, "spawn_index": i - 1}
                for label, imgs in (("hero", hero), ("ideal_common_sample", ideal)):
                    row[label] = metrics(imgs, exp, x_mat, spp, rng)
                out["rows"].append(row)
                for label in ("hero", "ideal_common_sample"):
                    m = row[label]
                    if m["degenerate_zero_variance"]:
                        print(
                            f"{name} {sampler:11s} {spp:5d} spp {label:20s}: zero variance (every sample of a pure pixel gives the same spectrum)"
                        )
                        continue
                    print(
                        f"{name} {sampler:11s} {spp:5d} spp {label:20s}: z rms {m['pixel_z_rms']:.2f} | rel SD {m['median_rel_sd_one_render']:.4f} | "
                        f"adj {m['corr_adjacent']:+.2f} [{m['corr_adjacent_ci95'][0]:+.2f},{m['corr_adjacent_ci95'][1]:+.2f}] "
                        f"lag7 {m['corr_lag7']:+.2f} [{m['corr_lag7_ci95'][0]:+.2f},{m['corr_lag7_ci95'][1]:+.2f}] | "
                        f"jitter {m['shape_jitter_median']:.4f} | span residual {m['span_residual_rms_rel_median']:.1e}",
                        flush=True,
                    )
    out.update(
        {
            "script": "w3b_noise_model.py",
            "seed_base": BASE_SEED,
            "seed_sequence_spawn": "SeedSequence(seed_base).spawn(16), child i per row",
            "model_note": __doc__,
        }
    )
    s1lib.write_json("w3b_noise_model.json", out)


if __name__ == "__main__":
    main()
