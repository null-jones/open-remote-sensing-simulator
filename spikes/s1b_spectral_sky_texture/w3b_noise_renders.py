"""WP-0.3b C1: mixed-pixel band noise by render. Hero (one multi-channel specfilm render) against one render
per channel with a shared seed (stock Mitsuba), B2 map, geometry split, ``stratified`` sampler, 1024 spp.
Also: two renders with the same seed and different emitters agree per pixel and band.

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/w3b_noise_renders.py [N_SEEDS]

Output: outputs/w3b_noise_renders.json. Seeds: s1lib.derive_seeds(BASE_SEED, N_SEEDS) (numpy SeedSequence hash).
Comparison with the NumPy model: outputs/w3b_noise_model.json.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

import b_material_checks as B
import s1lib
import w3b_lib as W

BASE_SEED = 20263102
SPP = 1024


def same_seed_other_emitter(case, bs, spectra, spp: int = 64) -> dict:
    """Two renders with the same seed and different sun zenith: per pixel and band the ratio is cos10/cos35."""
    old = B.SUN_ZENITH_DEG
    seed, other = s1lib.derive_seeds(BASE_SEED + 7, 2)
    try:
        a = s1lib.render_band_images(B.build_scene("geometry", case, bs, spectra), spp, seed)
        B.SUN_ZENITH_DEG = 10.0
        b = s1lib.render_band_images(B.build_scene("geometry", case, bs, spectra), spp, seed)
        b2 = s1lib.render_band_images(B.build_scene("geometry", case, bs, spectra), spp, other)
    finally:
        B.SUN_ZENITH_DEG = old
    want = math.cos(math.radians(10.0)) / math.cos(math.radians(B.SUN_ZENITH_DEG))
    return {
        "spp": spp,
        "same_seed_max_abs_rel_dev_of_ratio": float(np.max(np.abs(b / a / want - 1.0))),
        "other_seed_rms_rel_dev_of_ratio": float(np.sqrt(np.mean((b2 / a / want - 1.0) ** 2))),
        "seeds": [seed, other],
    }


def main() -> None:
    import mitsuba as mi

    mi.set_variant("scalar_spectral")
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    case, bs, spectra, exp, x_mat = W.case_setup("B2")
    seeds = s1lib.derive_seeds(BASE_SEED, n_seeds)
    rng = np.random.default_rng(np.random.SeedSequence(BASE_SEED + 1))
    out = {
        "script": "w3b_noise_renders.py",
        "seed_base": BASE_SEED,
        "seeds": seeds,
        "spp": SPP,
        "n_seeds": n_seeds,
        "environment": s1lib.environment_info(),
        "rows": [],
    }
    for sampler in ("stratified", "independent"):
        t0 = time.perf_counter()
        hero = W.render_hero(B.build_scene("geometry", case, bs, spectra, sampler=sampler), seeds, SPP)
        t_hero = time.perf_counter() - t0
        t0 = time.perf_counter()
        chan = W.render_per_channel(case, bs, spectra, sampler, seeds, SPP)
        t_chan = time.perf_counter() - t0
        for label, imgs, dt in (("hero_one_multichannel_render", hero, t_hero), ("one_render_per_channel_shared_seed", chan, t_chan)):
            m = W.noise_metrics(imgs, exp, x_mat, rng)
            m.update({"sampler": sampler, "estimator": label, "wall_s": dt})
            out["rows"].append(m)
            print(
                f"B2 {sampler:11s} {SPP} spp {label:36s}: rel SD {m['rel_sd_one_render_median']:.4f} | adj {m['corr_adjacent']:+.2f} "
                f"[{m['corr_adjacent_ci95'][0]:+.2f},{m['corr_adjacent_ci95'][1]:+.2f}] lag7 {m['corr_lag7']:+.2f} [{m['corr_lag7_ci95'][0]:+.2f},{m['corr_lag7_ci95'][1]:+.2f}] | "
                f"jitter {m['shape_jitter_median']:.4f} | span residual {m['span_residual_rms_rel_median']:.1e} | image-mean max|rel| {m['image_mean_max_abs_rel_err']:.1e} [{dt:.0f} s]",
                flush=True,
            )
    out["same_seed_other_emitter"] = same_seed_other_emitter(case, bs, spectra)
    print(out["same_seed_other_emitter"])
    s1lib.write_json("w3b_noise_renders.json", out)


if __name__ == "__main__":
    main()
