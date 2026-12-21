"""WP-0.3b C5: cost of the geometry split against the number of texels, CPU (scalar_spectral).

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/w3b_texel_scaling.py [--one N]

Each size runs in a fresh subprocess so that peak RSS is attributable. Scene: the B-case plate and sun, an
N x N map with a random label in [0, 32) per texel (numpy PCG64 seed 11), one mesh per material (32 meshes,
2 N^2 triangles), 64 x 64 px film, 14 bands, one warm-up render and 4 timed renders of 16 spp (seeds hashed from
BASE_SEED). Reported: scene load time, peak RSS after import and after load, us per sample, and the per-texel costs.
Output: outputs/w3b_texel_scaling.json. Timings were taken while other agents used the machine (noted in the JSON).
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import s1lib

SIZES = (128, 256, 512, 1024)
K = 32
BASE_SEED = 20263160


def one(n: int) -> dict:
    import mitsuba as mi

    import b_material_checks as B
    import material as M

    mi.set_variant("scalar_spectral")
    B.IMAGE_PX = 64
    bs = s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    idx = np.random.default_rng(11).integers(0, K, size=(n, n))
    case = B.MapCase(f"t{n}", idx, None, K)
    spectra = M.material_library(K)
    t0 = time.perf_counter()
    scene = B.build_scene("geometry", case, bs, spectra)
    load_s = time.perf_counter() - t0
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    seeds = s1lib.derive_seeds(BASE_SEED, 5)
    t1 = time.perf_counter()
    s1lib.render_band_images(scene, 16, seeds[0])
    first_s = time.perf_counter() - t1
    t1 = time.perf_counter()
    for s in seeds[1:]:
        s1lib.render_band_images(scene, 16, s)
    us = 1e6 * (time.perf_counter() - t1) / 4 / (16 * 64 * 64)
    rss2 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return {
        "texels_per_side": n,
        "texels": n * n,
        "triangles": 2 * n * n,
        "load_s": load_s,
        "first_render_s": first_s,
        "us_per_sample": us,
        "rss_mb_after_import": rss0,
        "rss_mb_after_load": rss1,
        "rss_mb_end": rss2,
        "load_us_per_texel": 1e6 * load_s / (n * n),
        "rss_bytes_per_texel": (rss1 - rss0) * 2**20 / (n * n),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--one", type=int)
    args = ap.parse_args()
    if args.one:
        print("RESULT " + json.dumps(one(args.one)), flush=True)
        return
    rows = []
    for n in SIZES:
        p = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--one", str(n)],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parent,
            timeout=1800,
        )
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
        if line is None:
            raise SystemExit(f"size {n} failed: {p.stderr[-500:]}")
        r = json.loads(line[7:])
        rows.append(r)
        print(
            f"{n:5d}^2 texels ({r['triangles']:8d} tri): load {r['load_s']:6.2f} s ({r['load_us_per_texel']:.1f} us/texel), RSS {r['rss_mb_after_import']:.0f} -> {r['rss_mb_after_load']:.0f} MB "
            f"({r['rss_bytes_per_texel']:.0f} B/texel), first render {r['first_render_s']:.2f} s, {r['us_per_sample']:.3f} us/sample",
            flush=True,
        )
    s1lib.write_json(
        "w3b_texel_scaling.json",
        {
            "script": "w3b_texel_scaling.py",
            "settings": {
                "K": K,
                "image_px": 64,
                "spp": 16,
                "map_seed": 11,
                "base_seed": BASE_SEED,
                "seeds": s1lib.derive_seeds(BASE_SEED, 5),
            },
            "machine": "Apple M2, scalar_spectral, mitsuba 3.9.1",
            "note": "timed while other agents shared the machine",
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
