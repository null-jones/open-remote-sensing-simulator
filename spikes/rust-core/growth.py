"""How single parts grow: layers, triangles, objects, and which NumPy calls block other threads.

    python spikes/rust-core/growth.py WORK layers|triangles|objects|locks

CPU seconds (``time.process_time``), one thread. Prints JSON.
"""

from __future__ import annotations

import json
import resource
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scenes


def cpu(function, *args) -> float:
    start = time.process_time()
    function(*args)
    return time.process_time() - start


def compiled_ground(work: Path, name: str):
    from orss.scene.layered import compile_scene
    from orss.services.specs.crosscheck import load_run_bundle

    bundle = load_run_bundle(scenes.run_file(name, work, 128, 128, 16))
    return compile_scene(bundle.expanded_scene).surface(0)


def layers(work: Path) -> dict:
    """Microseconds a point for the first k layers of the worn ground, and of each alone."""
    out: dict = {}
    n = 1 << 18
    for name, half in (("worn_car_park", 25.0), ("lawn", 12.0)):
        surface = compiled_ground(work, name)
        points = np.random.default_rng(5).uniform(-half, half, (n, 2))
        surface.weights(points)  # build and keep the shapes near these points
        total = len(surface._fields)
        rows = []
        for k in sorted({0, total // 4, total // 2, 3 * total // 4, total}):
            part = replace(surface, _fields=surface._fields[:k], _paints=surface._paints[: k + 1])
            part.weights(points)
            seconds = min(cpu(part.weights, points) for _ in range(3))
            rows.append({"layers": k, "us_per_point": round(1e6 * seconds / n, 2)})
        fields = {}
        for label, field in zip(surface.layer_names, surface._fields, strict=False):
            seconds = min(cpu(field.evaluate, points) for _ in range(2))
            fields[label] = [type(field).__name__, round(1e6 * seconds / n, 3)]
        # the size of the batch: a surface seen by few hits costs more for each
        batch = {}
        for size in (16, 64, 256, 1024, 4096, 1 << 14, 1 << 18):
            some = points[:size]
            surface.weights(some)
            repeat = max(1, 4096 // size)
            seconds = cpu(
                lambda s=some, r=repeat, g=surface: [g.weights(s) for _ in range(r)],
            )
            batch[size] = round(1e6 * seconds / (repeat * size), 2)
        out[name] = {
            "materials": len(surface.indices), "first_k": rows, "alone_us": fields,
            "us_per_point_by_batch": batch,
        }  # fmt: skip
    return out


def triangles(work: Path) -> list:
    """Embree with instances written out: one library tree, placed n times."""
    from orss.render import intersect
    from orss.render.geometry import Geometry, Instance, transform_matrix
    from orss.render.meshio import load_mesh

    folder = scenes.library() / "vegetation/broadleaf_tree_small"
    path = max(folder.rglob("*.gl*"), key=lambda p: p.stat().st_size)
    mesh = load_mesh(path.read_bytes(), path.name, lambda n: (path.parent / n).read_bytes())
    rng = np.random.default_rng(3)
    rows = []
    for target in (0, 4_000_000, 12_000_000):
        n = max(1, target // len(mesh.faces))
        side = 6.0 * np.sqrt(n)
        places = rng.uniform(-side / 2, side / 2, (n, 2))
        instances = [
            Instance(0, transform_matrix((*p, 0.0)), (0,) * len(mesh.slots), k + 1)
            for k, p in enumerate(places)
        ]
        before = _rss()
        t0 = time.process_time()
        geometry = Geometry([replace(mesh)], instances)
        inner = intersect.EmbreeIntersector(geometry)
        up = np.array([[0, 0, 1e5]], np.float32), np.array([[0, 0, 1]], np.float32)
        inner._scene.run(*up)
        build = time.process_time() - t0
        rays = 1 << 19
        origin = np.empty((rays, 3), np.float32)
        origin[:, :2] = rng.uniform(-side / 2, side / 2, (rays, 2))
        origin[:, 2] = 50.0
        down = rng.normal(0, 0.1, (rays, 3))
        down[:, 2] = -1
        down = (down / np.linalg.norm(down, axis=1)[:, None]).astype(np.float32)
        nearest = cpu(inner.intersect, origin, down)
        rows.append({
            "trees": n, "triangles_each": len(mesh.faces), "flat": geometry.n_triangles,
            "build_s": round(build, 2),
            "build_us_per_triangle": round(1e6 * build / geometry.n_triangles, 2),
            "peak_rss_growth_mb": round((_rss() - before) / 2**20),
            "ray_us": round(1e6 * nearest / rays, 3),
        })  # fmt: skip
        del geometry, inner
    return rows


def _rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def objects(work: Path) -> list:
    """A scene document with n boxes: read, check, compile."""
    import yaml

    from orss.render.scene import compile_scene
    from orss.scene.spec.models import SceneSpec

    rows = []
    for n in (500, 2000, 5000):
        document = yaml.safe_load((scenes.ROOT / "examples/scenes/vehicles.yaml").read_text())
        _, template = next(
            (k, v) for k, v in document["objects"].items() if v["geometry"]["type"] == "box"
        )
        document["objects"] = {
            f"box_{k:05d}": {
                **template,
                "transform": {"translation_m": [3.0 * (k % 100), 3.0 * (k // 100), 1.0]},
                "instance_id": k + 1,
            }
            for k in range(n)
        }
        text = yaml.safe_dump(document)
        t0 = time.process_time()
        loaded = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))  # noqa: S506
        t1 = time.process_time()
        spec = SceneSpec.model_validate(loaded)
        t2 = time.process_time()
        scene = compile_scene(spec)
        t3 = time.process_time()
        scene.geometry(np.zeros(3)).bounds()
        t4 = time.process_time()
        rows.append({
            "objects": n, "yaml_kb": round(len(text) / 1024), "read_s": round(t1 - t0, 2),
            "validate_s": round(t2 - t1, 2), "compile_s": round(t3 - t2, 2),
            "pack_s": round(t4 - t3, 2),
        })  # fmt: skip
    return rows


def locks(work: Path) -> dict:
    """Does a call let other Python threads run? A thread counts while the call works for a
    second or so; if it holds the interpreter's lock the count stands still."""
    from orss.render import intersect
    from orss.render.geometry import Geometry, Instance, box_mesh, transform_matrix

    n = 1 << 21
    rng = np.random.default_rng(0)
    x = rng.random(n)
    key = rng.integers(0, 1 << 62, n)
    pick = rng.integers(0, n, n)
    small = pick % 1000
    vectors = rng.random((n, 3))
    box = Geometry([box_mesh()], [Instance(0, transform_matrix(), (0,))])
    embree = intersect.EmbreeIntersector(box)
    origin = (vectors * (1, 1, 0) - (0.5, 0.5, -5)).astype(np.float32)
    down = np.tile(np.array([0, 0, -1], np.float32), (n, 1))
    calls = {
        "embree run": lambda: embree._scene.run(origin, down, output=1),
        "arithmetic": lambda: np.sin(x) * x,
        "fancy index x[i]": lambda: x[pick],
        "boolean index x[m]": lambda: x[x > 0.5],
        "argsort": lambda: np.argsort(key),
        "bincount": lambda: np.bincount(small, weights=x),
        "searchsorted": lambda: np.searchsorted(x[:1000], x),
        "einsum": lambda: np.einsum("ij,ij->i", vectors, vectors),
        "where": lambda: np.where(x > 0.5, x, 0.0),
        "concatenate": lambda: np.concatenate([x, x]),
    }
    out = {}
    for name, call in calls.items():
        ticks: list[float] = []
        stop = threading.Event()

        def count(ticks=ticks, stop=stop) -> None:
            while not stop.is_set():
                ticks.append(time.perf_counter())
                time.sleep(0)

        repeat = max(1, round(0.5 / max(cpu(call), 1e-3)))
        thread = threading.Thread(target=count)
        thread.start()
        inside = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            call()
            t1 = time.perf_counter()
            seen = sum(
                1 for t in ticks[-200000:] if t0 + 0.05 * (t1 - t0) < t < t1 - 0.05 * (t1 - t0)
            )
            inside.append(seen)
        stop.set()
        thread.join()
        out[name] = {"calls": repeat, "calls_with_ticks_inside": sum(i > 0 for i in inside),
                     "median_ticks": int(np.median(inside))}  # fmt: skip
    return out


if __name__ == "__main__":
    work, what = Path(sys.argv[1]).resolve(), sys.argv[2]
    print(json.dumps(globals()[what](work), indent=1))  # noqa: T201
