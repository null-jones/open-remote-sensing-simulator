"""B4: time and memory of each spatially-varying-material mechanism against the number of spectra K.

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/b4_scaling.py VARIANT [--timeout-s 600]

Each (mechanism, K) runs in a fresh subprocess (``--one``) so that peak RSS is attributable.
Scene: the B-case plate and sun, a 256 x 256 texel map with a random label in [0, K) per texel
(numpy PCG64, seed 11), a 64 x 64 px film, 14 bands, 4 renders (seeds 0-3) at 16 spp.

Reported: scene load time, mean render time per 16-spp frame, us per sample, peak RSS of the
process (ru_maxrss, which on macOS is in bytes), and a correctness check: per-pixel z-scores
against the closed form, using the scatter of the 4 seeds. With 4 seeds the per-pixel z follows a
Student t with 3 degrees of freedom; its RMS is undefined, so we report the median |z|, whose
expectation is 0.765 for t_3 (and 0.674 for a normal): a median |z| near 0.7-0.8 means unbiased,
a bias of several SE pushes it well above 1.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import s1lib

MECHANISMS = ["chain", "bitplane", "geometry", "pytexture"]
K_VALUES = [4, 32, 256, 1024]
MAP_TEXELS = 256
IMAGE_PX = 64
SPP = 16
N_SEEDS = 4
BASE_SEED = 20261240  # numpy SeedSequence base for render seeds


def one(mechanism: str, k: int, variant: str) -> dict:
    import drjit as dr  # noqa: F401
    import mitsuba as mi

    import b_material_checks as B
    import material as M

    mi.set_variant(variant)
    B.IMAGE_PX = IMAGE_PX
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if mechanism == "pytexture":
        M.register_spectral_index_texture()
    rng = np.random.default_rng(11)
    idx = rng.integers(0, k, size=(MAP_TEXELS, MAP_TEXELS))
    case = B.MapCase(f"scale_{k}", idx, None, k)
    spectra = M.material_library(k)
    bs = s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0)
    t0 = time.perf_counter()
    scene = B.build_scene(mechanism, case, bs, spectra)
    load_s = time.perf_counter() - t0
    rss_loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    first_s = None
    if variant.startswith("metal"):
        t = time.perf_counter()
        mi.render(scene, spp=SPP, seed=s1lib.derive_seeds(BASE_SEED + 1, 1)[0])
        first_s = time.perf_counter() - t
    imgs = []
    cpu0 = resource.getrusage(resource.RUSAGE_SELF)
    t1 = time.perf_counter()
    for seed in s1lib.derive_seeds(BASE_SEED, N_SEEDS):
        imgs.append(s1lib.render_band_images(scene, SPP, seed))
    render_s = (time.perf_counter() - t1) / N_SEEDS
    cpu1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu_per_wall = ((cpu1.ru_utime - cpu0.ru_utime) + (cpu1.ru_stime - cpu0.ru_stime)) / (render_s * N_SEEDS)
    rss_end = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    imgs = np.array(imgs)
    exp = B.expected_image(case, bs, spectra)
    mean = imgs.mean(axis=0)
    se = imgs.std(axis=0, ddof=1) / math.sqrt(N_SEEDS)
    z = (mean - exp) / se
    return {
        "mechanism": mechanism,
        "n_spectra": k,
        "variant": variant,
        "load_s": load_s,
        "first_render_s_incl_compile": first_s,
        "render_s_per_frame": render_s,
        "us_per_sample": 1e6 * render_s / (SPP * IMAGE_PX * IMAGE_PX),
        "cpu_s_per_wall_s": cpu_per_wall,
        "peak_rss_mb_after_import": rss0 / 2**20,
        "peak_rss_mb_after_load": rss_loaded / 2**20,
        "peak_rss_mb_end": rss_end / 2**20,
        "pixel_median_abs_z": float(np.median(np.abs(z))),
        "image_mean_rel_err_max": float(np.max(np.abs(mean.mean(axis=(0, 1)) / exp.mean(axis=(0, 1)) - 1.0))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant")
    ap.add_argument("--one", nargs=2, metavar=("MECHANISM", "K"))
    ap.add_argument("--timeout-s", type=float, default=600.0)
    args = ap.parse_args()
    if args.one:
        print("RESULT " + json.dumps(one(args.one[0], int(args.one[1]), args.variant)), flush=True)
        return
    rows = []
    for mech in MECHANISMS:
        for k in K_VALUES:
            cmd = [sys.executable, str(Path(__file__).resolve()), args.variant, "--one", mech, str(k)]
            t = time.perf_counter()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout_s, cwd=Path(__file__).resolve().parent)
                line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
                if line:
                    r = json.loads(line[7:])
                    r["status"] = "ok"
                else:
                    err = [ln for ln in (p.stderr or "").splitlines() if ln.strip() and "jitc_llvm" not in ln]
                    r = {"mechanism": mech, "n_spectra": k, "variant": args.variant, "status": "error", "error": " | ".join(err[-3:])}
            except subprocess.TimeoutExpired:
                r = {"mechanism": mech, "n_spectra": k, "variant": args.variant, "status": f"timeout after {args.timeout_s:.0f} s"}
            r["wall_s"] = time.perf_counter() - t
            rows.append(r)
            print(json.dumps(r), flush=True)
    s1lib.write_json(
        f"b4_scaling_{args.variant}.json",
        {
            "script": "b4_scaling.py",
            "settings": {"map_texels": MAP_TEXELS, "image_px": IMAGE_PX, "spp": SPP, "n_seeds": N_SEEDS, "map_seed": 11, "bands": 14},
            "environment_note": "measured while no other renders ran",
            "rows": rows,
        },
    )
    keys = [
        "mechanism",
        "n_spectra",
        "status",
        "load_s",
        "first_render_s_incl_compile",
        "render_s_per_frame",
        "us_per_sample",
        "cpu_s_per_wall_s",
        "peak_rss_mb_end",
        "pixel_median_abs_z",
        "image_mean_rel_err_max",
    ]
    s1lib.write_csv(f"b4_scaling_{args.variant}.csv", keys, [[r.get(k_, "") for k_ in keys] for r in rows])


if __name__ == "__main__":
    main()
