"""Q1: was the 3.2 standard error difference of one image mean chance or bias?

The orchestrator's repeat of the reviewer's measurement (70 boxes, 6 materials, 4 vertices,
direct sun at 35 degrees) and the reviewer's own scene, with far more independent renders.
Usage: python q1_bias.py [N_SEEDS] [SPP] [RES]
"""

from __future__ import annotations

import sys

import numpy as np

import common as C
import scenes as S
import tracer as T
from reference import Reference

SCENES = {  # name: (boxes arguments, sun vector before normalising)
    "orchestrator": (
        {"n_boxes": 70, "seed": 20261221},
        (np.sin(np.deg2rad(35)), -0.45, np.cos(np.deg2rad(35))),
    ),
    "reviewer": ({}, tuple(S.SUN)),
}


def run(name: str, n_seeds: int, spp: int, res: int) -> dict:
    arguments, sun = SCENES[name]
    sun = np.array(sun) / np.linalg.norm(sun)
    shapes, material, surfaces, _ = S.boxes(**arguments)
    camera = T.Camera(res, res, 20.0, 100.0)
    lam = np.linspace(0, 1, 421)
    table = np.array(
        [0.05 + 0.9 * (0.5 + 0.5 * np.sin((2 + 3 * m) * lam * 3 + m)) ** 2 * 0.9 for m in range(6)]
    )[:, [30, 200, 400]]
    scene = S.build(shapes, material, surfaces, 6)
    ref = Reference(shapes, material, camera, 4, sun=sun)
    hist = np.zeros((n_seeds, 3))
    mitsuba = np.zeros((n_seeds, 3))
    for i, (a, b) in enumerate(zip(C.seeds(606, n_seeds), C.seeds(707, n_seeds), strict=True)):
        t = T.trace(scene, camera, sun, (), spp, 4, C.generator(a))
        hist[i] = t.histories.expand(table)[0].mean(0, dtype=np.float64)
        mitsuba[i] = [ref.render(table[:, w], spp, b).mean() for w in range(3)]
    diff = hist.mean(0) - mitsuba.mean(0)
    se = np.sqrt(hist.var(0, ddof=1) / n_seeds + mitsuba.var(0, ddof=1) / n_seeds)
    return {
        "n_seeds": n_seeds,
        "spp": spp,
        "res": res,
        "wavelength_index": [30, 200, 400],
        "image_mean_rel_diff": diff / mitsuba.mean(0),
        "image_mean_rel_se": se / mitsuba.mean(0),
        "z": diff / se,
    }


if __name__ == "__main__":
    C.setup()
    n, spp, res = (int(x) for x in [*sys.argv[1:], "512", "64", "128"][:3])
    C.save("q1_bias", {name: run(name, n, spp, res) for name in SCENES})
