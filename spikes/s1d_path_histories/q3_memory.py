"""Q3: memory and time with 30 and 300 materials, and unbiasedness at 300.

Usage: python q3_memory.py
"""

from __future__ import annotations

import time

import numpy as np

import common as C
import scenes as S
import tracer as T
from histories import dense_bytes
from reference import Reference

PATCHES = {6: 1, 30: 6, 300: 18}  # ground strips per side


def scene_with(n_materials: int):
    shapes, material, surfaces, _ = S.boxes(n_materials, ground_patches=PATCHES[n_materials])
    return shapes, material, surfaces


def measure(n_materials: int, depth: int, res: int = 128, spp: int = 64) -> dict:
    shapes, material, surfaces = scene_with(n_materials)
    camera = T.Camera(res, res, 20.0, 100.0)
    scene = S.build(shapes, material, surfaces, n_materials)
    table = S.spectra(n_materials)
    T.trace(scene, camera, S.SUN, S.BASES, 4, depth, C.generator(0))  # compile
    start = time.perf_counter()
    t = T.trace(scene, camera, S.SUN, S.BASES, spp, depth, C.generator(1), spp_per_batch=16)
    trace_s = time.perf_counter() - start
    start = time.perf_counter()
    cube = t.histories.expand(table)
    shade_s = time.perf_counter() - start
    h = t.histories
    return {
        "materials": n_materials,
        "materials_seen": int((t.truth.abundance.sum((0, 1)) > 0).sum()),
        "depth": depth,
        "res": res,
        "spp": spp,
        "records": h.n_records,
        "distinct_histories": h.n_histories,
        "pairs": h.n_pairs,
        "pairs_per_pixel": h.n_pairs / res**2,
        "table_MB": h.nbytes / 1e6,
        "peak_MB": h.peak_bytes / 1e6,
        "dense_buffer_MB": dense_bytes(res**2, n_materials, depth, len(cube)) / 1e6,
        "cube_MB": cube.nbytes / 1e6,
        "trace_s": trace_s,
        "shade_s": shade_s,
    }


def unbiased_300(n_seeds: int = 16, spp: int = 128, res: int = 64, depth: int = 4) -> dict:
    shapes, material, surfaces = scene_with(300)
    camera = T.Camera(res, res, 20.0, 100.0)
    scene = S.build(shapes, material, surfaces, 300)
    table = S.spectra(300)[:, [30, 200, 400]]
    ref = Reference(shapes, material, camera, depth, sun=S.SUN)
    hist = []
    for seed in C.seeds(808, n_seeds):
        t = T.trace(scene, camera, S.SUN, (), spp, depth, C.generator(seed))
        hist.append(t.histories.expand(table)[0].reshape(res, res, 3))
    mitsuba = [
        np.stack([ref.render(table[:, w], spp, seed) for w in range(3)], -1)
        for seed in C.seeds(909, n_seeds)
    ]
    return C.compare(np.array(hist, np.float64), np.array(mitsuba))


if __name__ == "__main__":
    C.setup()
    rows = [measure(m, d) for m in (6, 30, 300) for d in (4, 8)]
    C.save("q3_memory", {"measurements": rows, "unbiased_300_materials": unbiased_300()})
