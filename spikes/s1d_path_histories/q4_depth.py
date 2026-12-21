"""Q4: depth. A dense canopy of bi-Lambertian leaves (near-infrared albedo 0.95).

Usage: python q4_depth.py
"""

from __future__ import annotations

import time

import numpy as np

import common as C
import scenes as S
import tracer as T

# near infrared, red, green: soil, leaf reflectance, leaf transmittance
SPECTRA = np.array([[0.30, 0.10, 0.12], [0.50, 0.05, 0.12], [0.45, 0.01, 0.08]])
LAI = 5.0
RES = 64
# roulette survival per symbol: the largest factor the symbol multiplies a path by (leaf: 2 rho)
PROXY = np.clip(SPECTRA.max(1) * np.array([1.0, 2.0, 2.0]), 0, 1)


def build(lai: float = LAI, species: int = 1):
    """species > 1 splits the leaves into that many meshes, each with its own two symbols."""
    if species == 1:
        shapes, material, surfaces, camera = S.canopy(lai)
        return S.build(shapes, material, surfaces, 3), camera
    shapes = {"soil": {"type": "rectangle", "to_world": S._transform().scale([30, 30, 1])}}
    surfaces = [T.Surface(T.LAMBERT, 0)]
    for k in range(species):
        name = f"leaves{k:03d}"
        mesh = S.leaf_mesh(int(lai * 30**2 / 0.1**2 / species), 30.0, 2.0, 0.1, seed=100 + k)
        shapes[name] = _renamed(mesh, name)
        surfaces.append(T.Surface(T.LEAF, 1 + 2 * k, 2 + 2 * k))
    scene = S.build(shapes, list(range(species + 1)), surfaces, 1 + 2 * species)
    return scene, T.Camera(RES, RES, 5.0, 100.0)


def _renamed(mesh, name):
    mesh.set_id(name)
    return mesh


def measure(scene, camera, depth, spp=64, roulette=None, table=SPECTRA, seed=1) -> dict:
    start = time.perf_counter()
    t = T.trace(
        scene, camera, S.SUN, (S.iso,), spp, depth, C.generator(seed),
        spp_per_batch=16, roulette=roulette,
    )  # fmt: skip
    trace_s = time.perf_counter() - start
    start = time.perf_counter()
    cube = t.histories.expand(table)
    shade_s = time.perf_counter() - start
    h = t.histories
    return {
        "depth": depth,
        "roulette": roulette is not None,
        "truncated_fraction": t.truncated_fraction,
        "mean_vertices_per_path": float(sum(t.alive_fraction[1:])),
        "records": h.n_records,
        "distinct_histories": h.n_histories,
        "pairs": h.n_pairs,
        "table_MB": h.nbytes / 1e6,
        "peak_MB": h.peak_bytes / 1e6,
        "trace_s": trace_s,
        "shade_s": shade_s,
        "image_mean_sun_sky": cube.mean(1, dtype=np.float64),
    }


if __name__ == "__main__":
    C.setup()
    scene, camera = build()
    measure(scene, camera, 4, spp=4)  # compile
    reference = measure(scene, camera, 120, seed=1)
    rows = []
    for depth in (5, 10, 20, 40, 60):
        row = measure(scene, camera, depth, seed=1)  # same seed: paths are prefixes
        row["missing_fraction_vs_depth_120"] = (
            1 - row["image_mean_sun_sky"] / reference["image_mean_sun_sky"]
        )
        rows.append(row)
    rows.append(reference)
    roulette = [measure(scene, camera, 60, roulette=(5, PROXY), seed=2)]
    many, camera_m = build(species=30)
    table = np.vstack([SPECTRA[:1], np.tile(SPECTRA[1:], (30, 1))])
    species = [measure(many, camera_m, d, table=table) for d in (10, 40, 60)]
    C.save(
        "q4_depth",
        {
            "lai": LAI,
            "res": RES,
            "spp": 64,
            "triangles": int(2 * LAI * 30**2 / 0.1**2),
            "wavelengths_nir_red_green": SPECTRA,
            "one_species": rows,
            "one_species_roulette": roulette,
            "thirty_species": species,
        },
    )
