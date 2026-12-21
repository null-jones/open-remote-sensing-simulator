"""Timing with detailed geometry: a mesh of 500,000 triangles instanced 300 times.

The mesh is a bumpy closed surface (a stand-in for a third-party model). The same layout with a
2,000-triangle version of the mesh separates the cost of detail from the cost of the layout.
Usage: python q9_instances.py
"""

from __future__ import annotations

import resource
import time

import numpy as np

import common as C
import scenes as S
import tracer as T
from geometry import Geometry

N_INSTANCES, RES, SPP, DEPTH = 300, 256, 64, 4


def bumpy_mesh(rings: int, sectors: int):
    """2 * rings * sectors triangles: a unit sphere with a rippled radius."""
    import mitsuba as mi

    theta = np.linspace(0.02, np.pi - 0.02, rings + 1)[:, None]
    phi = np.linspace(0, 2 * np.pi, sectors + 1)[None, :]
    r = 1 + 0.25 * np.sin(17 * theta) * np.sin(23 * phi)
    vertices = np.stack(
        [
            r * np.sin(theta) * np.cos(phi),
            r * np.sin(theta) * np.sin(phi),
            r * np.cos(theta) * np.ones_like(phi),
        ],
        -1,
    )
    index = np.arange((rings + 1) * (sectors + 1)).reshape(rings + 1, sectors + 1)
    a, b, c, d = index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]
    faces = np.stack([np.stack([a, b, c], -1), np.stack([a, c, d], -1)])
    mesh = mi.Mesh("mesh", vertices.size // 3, faces.size // 3)
    params = mi.traverse(mesh)
    params["vertex_positions"] = mi.Float(np.ascontiguousarray(vertices.ravel(), np.float32))
    params["faces"] = mi.UInt32(np.ascontiguousarray(faces.ravel(), np.uint32))
    params.update()
    return mesh


def build(rings: int, sectors: int) -> T.Scene:
    import mitsuba as mi

    rng = np.random.default_rng(np.random.SeedSequence(21))
    transforms = []
    for _ in range(N_INSTANCES):
        x, y = rng.uniform(-20, 20, 2)
        size = rng.uniform(0.5, 1.5)
        transforms.append(
            mi.ScalarTransform4f()
            .translate([x, y, size])
            .rotate([0, 0, 1], rng.uniform(0, 360))
            .scale([size] * 3)
        )
    shapes = {"ground": {"type": "rectangle", "to_world": S._transform().scale([60, 60, 1])}}
    geometry = Geometry(shapes, ("tree", bumpy_mesh(rings, sectors), transforms))
    return T.Scene(geometry, S.lambert(2), np.array([0, 1]), 2, n_shapes=2 + N_INSTANCES)


def measure(rings: int, sectors: int) -> dict:
    start = time.perf_counter()
    scene = build(rings, sectors)
    camera = T.Camera(RES, RES, 20.0, 100.0)
    T.trace(scene, camera, S.SUN, S.BASES, 1, DEPTH, C.generator(0))
    build_s = time.perf_counter() - start
    times = []
    for repeat in range(3):
        start = time.perf_counter()
        t = T.trace(scene, camera, S.SUN, S.BASES, SPP, DEPTH, C.generator(1), spp_per_batch=16)
        times.append(time.perf_counter() - start)
        del repeat
    seen = np.unique(t.truth.instance)
    return {
        "triangles_per_mesh": 2 * rings * sectors,
        "instances": N_INSTANCES,
        "build_and_first_trace_s": build_s,
        "trace_s_each_repeat": times,
        "records": t.histories.n_records,
        "distinct_histories": t.histories.n_histories,
        "instances_visible": int(np.sum(seen >= 2)),
        "process_max_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "load_average": __import__("os").getloadavg()[0],
    }


if __name__ == "__main__":
    C.setup()
    small = measure(25, 40)
    C.save(
        "q9_instances",
        {
            "res": RES,
            "spp": SPP,
            "depth": DEPTH,
            "small_mesh": small,
            "large_mesh": measure(500, 500),
        },
    )
