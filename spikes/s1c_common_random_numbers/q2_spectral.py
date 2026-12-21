"""Q2/Q4 reference: the same mixed-pixel scene and statistics with S1b's hero-wavelength ``scalar_spectral`` render.

Usage: python q2_spectral.py MAP N_SEEDS SPP [--sampler independent|stratified]
S1b's scene (b_material_checks.build_scene, geometry split, solar-like sun spectrum, specfilm with 14 bands). Same seeds
(``BASE_SEED`` of q2_noise) and the same statistics function, so the rows are comparable with q2_noise.py.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

import crn
import q2_noise as Q
import s1lib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("n_seeds", type=int)
    ap.add_argument("spp", type=int)
    ap.add_argument("--sampler", default="independent")
    ap.add_argument("--n-bands", type=int, default=14)
    a = ap.parse_args()
    import mitsuba as mi

    mi.set_variant("scalar_spectral")
    mi.set_log_level(mi.LogLevel.Error)
    tag = "" if a.n_bands == 14 else f"_{a.n_bands}bands"
    bs = crn.bandset(a.n_bands)
    sp = crn.library()
    case = crn.B.b_cases()[a.map]
    scene = crn.B.build_scene("geometry", case, bs, sp, sampler=a.sampler)
    exp = crn.B.expected_image(case, bs, sp)
    seeds = s1lib.derive_seeds(Q.BASE_SEED, a.n_seeds)
    t0 = time.perf_counter()
    imgs = np.array([s1lib.render_band_images(scene, a.spp, s) for s in seeds])
    wall = time.perf_counter() - t0
    st = Q.stats_from_bands(imgs, exp, g=Q.material_band_matrix(bs, sp))
    mean = imgs.mean(0)
    se = imgs.std(0, ddof=1) / math.sqrt(a.n_seeds)
    bm = imgs.mean(axis=(1, 2))
    bz = (bm.mean(0) - exp.mean(axis=(0, 1))) / (bm.std(0, ddof=1) / math.sqrt(a.n_seeds))
    st.update(
        {
            "variant": "scalar_spectral",
            "map": a.map,
            "sampler": a.sampler,
            "spp": a.spp,
            "base_seed": Q.BASE_SEED,
            "seeds": seeds,
            "wall_s": wall,
            "band_image_mean_max_abs_rel_err": float(np.max(np.abs(bm.mean(0) / exp.mean(axis=(0, 1)) - 1))),
            "band_image_mean_max_abs_z": float(np.max(np.abs(bz))),
            "pixel_z_rms": float(np.sqrt(np.mean(((mean - exp) / se) ** 2))),
        }
    )
    print({k: v for k, v in st.items() if k != "seeds"})
    s1lib.OUTPUT_DIR.mkdir(exist_ok=True)
    s1lib.write_json(f"q2_scalar_spectral_{a.map}_{a.sampler}_{a.spp}{tag}.json", st)
    if a.n_bands == 14:  # per-pixel band arrays only for the 14-band runs (Q4 uses them); the 64-band arrays would be 180 kB each
        np.savez_compressed(
            s1lib.OUTPUT_DIR / f"q2_scalar_spectral_{a.map}_{a.sampler}_{a.spp}{tag}.npz",
            band_mean=mean.astype(np.float32),
            band_se=se.astype(np.float32),
            band_expected=exp.astype(np.float32),
        )


if __name__ == "__main__":
    main()
