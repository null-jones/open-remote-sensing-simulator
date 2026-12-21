"""Q1: histories against Mitsuba's ``path`` (independent seeds) and against S1c, sun and sky."""

from __future__ import annotations

import numpy as np

import common as C
import scenes as S
import tracer as T
from reference import Reference

WAVELENGTHS = [30, 200, 400]
CHANNELS = ["sun", "iso", "zenith", "sunward", "circumsolar"]
MAX_DEPTH = 4


def history_runs(scene, camera, table, seeds, spp, sky=S.BASES, max_depth=MAX_DEPTH):
    """(n_channels, n_seeds, rows, cols, n_wavelengths)."""
    out = []
    for seed in seeds:
        t = T.trace(scene, camera, S.SUN, sky, spp, max_depth, C.generator(seed))
        cube = t.histories.expand(table)
        out.append(cube.reshape(len(cube), camera.rows, camera.cols, -1))
    return np.moveaxis(np.array(out, np.float64), 1, 0)


def box_city(n_seeds: int = 16, spp: int = 128) -> dict:
    shapes, material, surfaces, camera = S.boxes()
    table = S.spectra(6)[:, WAVELENGTHS]
    scene = S.build(shapes, material, surfaces, 6)
    hist = history_runs(scene, camera, table, C.seeds(101, n_seeds), spp)
    refs = [Reference(shapes, material, camera, MAX_DEPTH, sun=S.SUN)]
    refs += [Reference(shapes, material, camera, MAX_DEPTH, basis=g) for g in S.BASES]
    results = {}
    for c, (name, ref) in enumerate(zip(CHANNELS, refs, strict=True)):
        images = np.array(
            [
                np.stack([ref.render(table[:, w], spp, seed) for w in range(len(WAVELENGTHS))], -1)
                for seed in C.seeds(202 + c, n_seeds)
            ]
        )
        results[name] = C.compare(hist[c], images)
    return {"spp": spp, "max_depth": MAX_DEPTH, "channels": results}


def s1c_mixed_pixel(n_seeds: int = 24, spp: int = 128) -> dict:
    """S1c's own mixed-pixel scene and method (common seed per wavelength) against histories."""
    import crn  # S1c

    case = crn.B.b_cases()["B2"]
    shapes, material = {}, []
    for k in range(case.n_materials):
        mesh = crn.M.texel_quads_mesh(
            f"mat_{k:03d}",
            case.index_map,
            k,
            1.0,
            crn.uniform_bsdf(0.4 + 0.01 * k),
            case.brightness,
        )
        if mesh is not None:
            shapes[f"mat_{k:03d}"] = mesh
            material.append(k)
    n = case.n_materials
    scene = S.build(shapes, material, S.lambert(n), n)
    camera = T.Camera(crn.IMAGE_PX, crn.IMAGE_PX, 1.0, 5.0)
    sun = T.sun_direction(crn.SUN_ZENITH_DEG, 0.0)
    wavelengths = [550.0, 1000.0, 2200.0]
    library = crn.library()
    table = np.array([crn.rho_at(library, w) for w in wavelengths]).T
    ref_scene, params, _, present = crn.mixed_pixel_scene("B2")
    s1c = np.array(
        [
            np.moveaxis(
                crn.render_wavelengths(ref_scene, params, present, library, wavelengths, spp, seed),
                0,
                -1,
            )
            for seed in C.seeds(303, n_seeds)
        ]
    )
    hist = []
    for seed in C.seeds(304, n_seeds):
        t = T.trace(scene, camera, sun, (), spp, 2, C.generator(seed))
        hist.append(t.histories.expand(table)[0].reshape(camera.rows, camera.cols, -1))
    # the sun's azimuth does not matter: the plate is flat
    oracle = np.stack([crn.mixed_expected_at(case, library, w) for w in wavelengths], -1)
    hist = np.array(hist, np.float64)
    result = C.compare(hist, s1c)
    result["history_vs_area_fraction_oracle_rel_rms"] = float(
        np.sqrt(np.mean((hist.mean(0) - oracle) ** 2)) / oracle.mean()
    )
    return result


if __name__ == "__main__":
    C.setup()
    C.save("q1_box_city", box_city())
    C.save("q1_s1c_mixed_pixel", s1c_mixed_pixel())
