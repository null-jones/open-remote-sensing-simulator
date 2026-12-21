"""B5: is the sub-pixel mixture exact per band, and how does mixed-pixel noise behave across bands?

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/b5_mixed_pixel_noise.py [N_SEEDS] [SPP]

Scenes: the B1 map (every pixel one material) and the B2 map (every pixel a mixture of up to 25
partial texels of 6 materials) from b_material_checks.py, rendered by geometry split (all four
mechanisms give the same estimator, see RESULT.md B), with the ``independent`` and the
``stratified`` sampler. Sun only, 14 bands, 16 x 16 px.

Per pixel p, band j and seed s, the relative error is e = x / x_expected - 1. Reported:
- exactness: image-mean relative error per band and its z (expectation = area-weighted mixture);
  per-pixel z RMS (t_{K-1} with K seeds);
- noise level: median over pixels and bands of the across-seed SD of e (one render), and
  c = that SD x sqrt(spp / N_bands), the coefficient of the sqrt(N/spp) law of S1;
- band coupling: the correlation of e between bands j and j+1 (adjacent) and between j and j+7
  (the bands that share a hero-wavelength draw), over pixels and seeds, averaged over j;
- spectral jitter: per pixel and seed, the SD over bands of e minus its band mean (how much a
  single render's spectrum deviates in *shape* from the true mixture), median over pixels and seeds.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import b_material_checks as B
import material as M
import s1lib

BASE_SEED = 20261270


def run_case(map_name: str, sampler: str, n_seeds: int, spp: int) -> dict:
    case = B.b_cases()[map_name]
    bs = s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0)
    spectra = M.material_library(case.n_materials)
    scene = B.build_scene("geometry", case, bs, spectra, sampler=sampler)
    exp = B.expected_image(case, bs, spectra)
    seeds = s1lib.derive_seeds(BASE_SEED, n_seeds)
    imgs = np.array([s1lib.render_band_images(scene, spp, s) for s in seeds])  # (K, H, W, N)
    e = imgs / exp[None] - 1.0
    k = n_seeds
    mean = imgs.mean(axis=0)
    se = imgs.std(axis=0, ddof=1) / math.sqrt(k)
    z = (mean - exp) / se
    per_seed_img_mean = imgs.mean(axis=(1, 2))
    c = s1lib.compare_bands(per_seed_img_mean, exp.mean(axis=(0, 1)))
    sd_one = e.std(axis=0, ddof=1)  # (H, W, N) across-seed SD of a single render
    n_bands = len(bs)
    flat = e.reshape(k * e.shape[1] * e.shape[2], n_bands)
    flat = flat - flat.mean(axis=0)

    def corr(lag: int) -> float:
        vals = [np.corrcoef(flat[:, j], flat[:, j + lag])[0, 1] for j in range(n_bands - lag)]
        return float(np.mean(vals))

    shape_jitter = (e - e.mean(axis=3, keepdims=True)).std(axis=3)  # (K, H, W)
    return {
        "map": map_name,
        "sampler": sampler,
        "spp": spp,
        "n_seeds": k,
        "image_mean_max_abs_rel_err": float(np.max(np.abs(c["rel_err"]))),
        "image_mean_max_abs_z": float(np.max(np.abs(c["z"]))),
        "pixel_z_rms": float(np.sqrt(np.mean(z**2))),
        "pixel_z_max": float(np.max(np.abs(z))),
        "median_rel_sd_one_render": float(np.median(sd_one)),
        "c_coefficient": float(np.median(sd_one) * math.sqrt(spp / n_bands)),
        "corr_adjacent_bands": corr(1),
        "corr_hero_partner_bands_lag7": corr(7),
        "median_spectral_shape_jitter": float(np.median(shape_jitter)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n_seeds", type=int, nargs="?", default=16)
    ap.add_argument("spp", type=int, nargs="?", default=1024)
    args = ap.parse_args()
    import mitsuba as mi

    mi.set_variant("scalar_spectral")
    rows = []
    for spp in (256, args.spp):
        for map_name in ("B1", "B2"):
            for sampler in ("independent", "stratified"):
                r = run_case(map_name, sampler, args.n_seeds, spp)
                rows.append(r)
                print(
                    f"{map_name} {sampler:11s} {spp:5d} spp | image-mean max|rel| {r['image_mean_max_abs_rel_err']:.1e} max|z| {r['image_mean_max_abs_z']:.2f} | "
                    f"pixel z rms {r['pixel_z_rms']:.2f} | one-render rel SD {r['median_rel_sd_one_render']:.4f} (c {r['c_coefficient']:.3f}) | "
                    f"corr adj {r['corr_adjacent_bands']:+.2f} lag7 {r['corr_hero_partner_bands_lag7']:+.2f} | shape jitter {r['median_spectral_shape_jitter']:.4f}",
                    flush=True,
                )
    # The 16-seed B1/stratified/256-spp run gave one band at |z| = 5.2. Recheck it with 64 seeds from
    # four different base seeds: a persistent bias would show in every set.
    global BASE_SEED
    main_base = BASE_SEED
    recheck = []
    for base in (main_base, 1, 2, 3):
        BASE_SEED = base
        r = run_case("B1", "stratified", 64, 256)
        recheck.append(
            {
                "base_seed": base,
                "n_seeds": 64,
                "image_mean_max_abs_rel_err": r["image_mean_max_abs_rel_err"],
                "image_mean_max_abs_z": r["image_mean_max_abs_z"],
                "pixel_z_rms": r["pixel_z_rms"],
            }
        )
        print(
            f"recheck B1 stratified 256 spp, 64 seeds, base {base}: max|rel| {r['image_mean_max_abs_rel_err']:.1e} max|z| {r['image_mean_max_abs_z']:.2f}",
            flush=True,
        )
    BASE_SEED = main_base
    s1lib.write_json(
        "b5_mixed_pixel_noise.json",
        {
            "recheck_B1_stratified_256spp": recheck,
            "script": "b5_mixed_pixel_noise.py",
            "args": vars(args),
            "seed_base": BASE_SEED,
            "seeds": s1lib.derive_seeds(BASE_SEED, args.n_seeds),
            "environment": s1lib.environment_info(),
            "rows": rows,
        },
    )
    keys = list(rows[0].keys())
    s1lib.write_csv("b5_mixed_pixel_noise.csv", keys, [[r[k] for k in keys] for r in rows])


if __name__ == "__main__":
    main()
