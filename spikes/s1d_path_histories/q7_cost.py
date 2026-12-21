"""Q7: cost at 421 wavelengths, sun plus four sky bases, 64 samples per pixel.

Usage: python q7_cost.py            (runs every configuration in its own process)
       python q7_cost.py CONFIG PX
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc

import numpy as np

import common as C
import scenes as S
import tracer as T
from reference import Reference
from transfer import expand_block, tiles

SPP, TILE, N_WL = 64, 128, 421


def configuration(name: str, px: int):
    """(scene, camera, depth, spectra, trace options)."""
    if name == "boxes":
        shapes, material, surfaces, _ = S.boxes()
        scene = S.build(shapes, material, surfaces, 6)
        return scene, T.Camera(px, px, 20.0, 100.0), 4, S.spectra(6), {}
    import q4_depth as Q

    species = 30 if name == "canopy30" else 1
    scene, _ = Q.build(species=species)
    x = np.linspace(0, 1, N_WL)
    base = np.array([np.interp(x, [0, 0.5, 1], row[::-1]) for row in Q.SPECTRA])
    table = np.vstack([base[:1], np.tile(base[1:], (species, 1))])
    proxy = np.clip(table.max(1) * np.r_[1.0, np.full(len(table) - 1, 2.0)], 0, 1)
    return scene, T.Camera(px, px, 5.0, 100.0), 60, table, {"roulette": (5, proxy)}


def run(name: str, px: int, max_tiles: int | None = None) -> dict:
    C.setup()
    scene, camera, depth, table, options = configuration(name, px)
    wavelength = np.linspace(400, 2500, N_WL)
    T.trace(scene, camera, S.SUN, S.BASES, 4, depth, C.generator(0), (0, 0, 32, 32), **options)
    todo = list(tiles(camera, TILE))
    if max_tiles:  # evenly spread sample of tiles, scaled up
        todo = [todo[i] for i in np.linspace(0, len(todo) - 1, max_tiles).astype(int)]
    trace_s = shade_s = 0.0
    table_bytes, pairs, records = 0, 0, 0
    tracemalloc.start()
    for row, col, rows, cols in todo:
        rng = np.random.default_rng(np.random.SeedSequence([1, row, col]))
        start = time.perf_counter()
        t = T.trace(
            scene, camera, S.SUN, S.BASES, SPP, depth, rng, (row, col, rows, cols),
            spp_per_batch=16, **options,
        )  # fmt: skip
        mid = time.perf_counter()
        expand_block(t.histories, rows, cols, row, col, wavelength, table)
        trace_s += mid - start
        shade_s += time.perf_counter() - mid
        table_bytes = max(table_bytes, t.histories.nbytes)
        pairs += t.histories.n_pairs
        records += t.histories.n_records
    _, peak = tracemalloc.get_traced_memory()
    scale = len(list(tiles(camera, TILE))) / len(todo)
    return {
        "scene": name,
        "px": px,
        "depth": depth,
        "tiles_timed": len(todo),
        "extrapolated": scale != 1,
        "trace_s": trace_s * scale,
        "shade_s": shade_s * scale,
        "pairs_per_record": pairs / records,
        "largest_tile_table_MB": table_bytes / 1e6,
        "peak_numpy_MB": peak / 1e6,
        "process_max_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "output_cube_MB": px * px * N_WL * (1 + len(S.BASES)) * 4 / 1e6,
        "load_average_1_min": os.getloadavg()[0],
    }


def mitsuba_per_wavelength() -> dict:
    """One Mitsuba render of one wavelength and one channel of the box scene at 256^2."""
    C.setup()
    shapes, material, _, _ = S.boxes()
    ref = Reference(shapes, material, T.Camera(256, 256, 20.0, 100.0), 4, sun=S.SUN)
    rho = S.spectra(6)[:, 200]
    ref.render(rho, SPP, 0)
    ref.render(rho, SPP, 1)
    start = time.perf_counter()
    for seed in range(10):
        ref.render(rho * (1 - 0.01 * seed), SPP, seed)
    return {"scene": "boxes", "seconds_per_wavelength_channel": (time.perf_counter() - start) / 10}


def cpu_scalar_rate() -> dict:
    """Ray queries per second without LLVM: Mitsuba's scalar variant, one ray per Python call."""
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    scene = mi.load_dict({"type": "scene", "a": {"type": "cube"}})
    ray = mi.Ray3f([0, 0, 5], [0, 0, -1])
    start = time.perf_counter()
    for _ in range(100_000):
        scene.ray_intersect(ray)
    return {"scalar_python_rays_per_s": 100_000 / (time.perf_counter() - start)}


def main() -> None:
    def child(*args):
        out = subprocess.run(
            [sys.executable, __file__, *args], check=True, capture_output=True, text=True
        )
        return json.loads(out.stdout.splitlines()[-1])

    rows = []
    for name, px, sample in (
        ("boxes", 256, None), ("boxes", 1024, None),
        ("canopy", 256, None), ("canopy", 1024, 4),
        ("canopy30", 256, None),
    ):  # fmt: skip
        repeats = 3 if px == 256 else 1
        results = [child(name, str(px), str(sample or 0)) for _ in range(repeats)]
        best = min(results, key=lambda r: r["trace_s"] + r["shade_s"])
        best["total_s_each_repeat"] = [r["trace_s"] + r["shade_s"] for r in results]
        rows.append(best)
    C.save(
        "q7_cost",
        {
            "spp": SPP,
            "tile": TILE,
            "wavelengths": N_WL,
            "sky_bases": len(S.BASES),
            "histories": rows,
            "mitsuba": child("mitsuba"),
            "cpu": child("cpu", "-"),
        },
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "mitsuba":
        print(json.dumps(mitsuba_per_wavelength()))
    elif sys.argv[1] == "cpu":
        print(json.dumps(cpu_scalar_rate()))
    else:
        print(json.dumps(run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) or None)))
