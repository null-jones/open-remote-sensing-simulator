"""Could Python have two-level instancing now? A probe: embreex as it is, with a loop above it.

    python spikes/rust-core/two_level.py WORK flat|boxes|mitsuba TREES

One Embree scene for each unique mesh and one of the instances' boxes. A ray walks through the
boxes in order; each box it meets names an instance, whose mesh is asked in its own frame. The
walk ends when the next box is farther than the best hit. Prints one JSON line.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scenes
from growth import _rss, cpu

from orss.render import intersect
from orss.render.geometry import Geometry, Instance, box_mesh, transform_matrix
from orss.render.meshio import load_mesh

SEED = 3


class BoxesIntersector:
    """Nearest hits with one Embree scene a mesh and one of boxes; not production code."""

    def __init__(self, geometry: Geometry) -> None:
        self.geometry = geometry
        self.inverse = np.linalg.inv(geometry.linear)
        self.meshes = [
            intersect._EmbreeMesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32))
            for m in geometry.meshes
        ]
        unit = box_mesh()
        low, high = unit.vertices.min(axis=0), unit.vertices.max(axis=0)
        corners, faces = [], []
        for k in range(len(geometry.instances)):
            mesh = geometry.meshes[geometry.mesh_of[k]]
            ends = np.array([mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)])
            box = np.array([(x, y, z) for x in ends[:, 0] for y in ends[:, 1] for z in ends[:, 2]])
            world = box @ geometry.linear[k].T + geometry.translation[k]
            # Different for each: the step past one box must not jump over a face in its plane.
            more = 0.01 + 0.1 * ((k * 0.6180339887) % 1.0)
            a, b = world.min(axis=0) - more, world.max(axis=0) + more
            faces.append(unit.faces + k * len(unit.vertices))
            corners.append(a + (unit.vertices - low) / (high - low) * (b - a))
        self.per_box = len(unit.faces)
        self.boxes = intersect._EmbreeMesh(
            np.concatenate(corners).astype(np.float32), np.concatenate(faces).astype(np.uint32)
        )
        every = np.concatenate(corners)
        self.size_m = float(np.linalg.norm(every.max(axis=0) - every.min(axis=0))) + 100.0
        self.rounds = 0

    def intersect(self, origin: np.ndarray, direction: np.ndarray) -> tuple:
        n = len(origin)
        best = np.full(n, np.inf)
        instance, face = np.full(n, -1), np.full(n, -1)
        rays = np.arange(n)
        # From behind the scene, so that boxes the ray starts in are met too.
        gone = np.full(n, -self.size_m)
        start = origin + gone[:, None] * direction.astype(np.float64)
        self.rounds = 0
        while len(rays):
            self.rounds += 1
            hit = self.boxes.intersect(start.astype(np.float32), direction[rays])
            at = gone[hit.index] + hit.t
            going = at < best[rays[hit.index]]
            index, t, at = hit.index[going], hit.t[going].astype(np.float64), at[going]
            which, ray = hit.face[going] // self.per_box, rays[index]
            # A box is met twice, going in and out; asking again gives the same hit.
            self._ask(ray, which, origin, direction, best, instance, face)
            point = start[index] + t[:, None] * direction[ray]
            step = 2.0**-18 * (1.0 + np.abs(point).max(axis=1))
            rays, start, gone = ray, point + step[:, None] * direction[ray], at + step
        return best, instance, face

    def _ask(self, ray, which, origin, direction, best, instance, face) -> None:
        mesh_of = self.geometry.mesh_of[which]
        for m in np.unique(mesh_of):
            some = mesh_of == m
            r, k = ray[some], which[some]
            o = np.einsum("nij,nj->ni", self.inverse[k], origin[r] - self.geometry.translation[k])
            d = np.einsum("nij,nj->ni", self.inverse[k], direction[r])
            found = self.meshes[m].intersect(o.astype(np.float32), d.astype(np.float32))
            closer = found.t < best[r[found.index]]
            at = found.index[closer]
            best[r[at]], instance[r[at]], face[r[at]] = found.t[closer], k[at], found.face[closer]


def main(work: Path, kind: str, trees: int) -> dict:
    folder = scenes.library() / "vegetation/broadleaf_tree_small"
    path = max(folder.rglob("*.gl*"), key=lambda p: p.stat().st_size)
    mesh = load_mesh(path.read_bytes(), path.name, lambda n: (path.parent / n).read_bytes())
    rng = np.random.default_rng(SEED)
    side = 6.0 * np.sqrt(trees)
    places = rng.uniform(-side / 2, side / 2, (trees, 2))
    geometry = Geometry(
        [mesh],
        [Instance(0, transform_matrix((*p, 0.0)), (0,) * len(mesh.slots), k + 1)
         for k, p in enumerate(places)],
    )  # fmt: skip
    n = 1 << 18
    down = rng.normal(0, 0.1, (n, 3))
    down[:, 2] = -1
    around = rng.normal(0, 1, (n, 3))
    around[:, 2] = np.abs(around[:, 2])
    sets = {}
    for name, d, height in (("camera", down, 50.0), ("bounce", around, 0.01)):
        o = np.column_stack([rng.uniform(-side / 2, side / 2, (n, 2)), np.full(n, height)])
        unit = d / np.linalg.norm(d, axis=1)[:, None]
        sets[name] = o.astype(np.float32), unit.astype(np.float32)
    before = _rss()
    made = []
    build = {
        "flat": intersect.EmbreeIntersector,
        "boxes": BoxesIntersector,
        "mitsuba": intersect.MitsubaIntersector,
    }[kind]

    def construct() -> None:
        made.append(build(geometry))
        made[0].intersect(*(a[:1000] for a in sets["camera"]))

    out: dict = {"kind": kind, "trees": trees, "triangles_placed": geometry.n_triangles}
    out["build_s"] = round(cpu(construct), 2)
    for name, (o, d) in sets.items():
        found: list = []
        seconds = cpu(lambda o=o, d=d, found=found: found.append(made[0].intersect(o, d)))
        t = np.full(n, np.inf)
        if kind == "boxes":
            t = found[0][0]
        else:
            t[found[0].index] = found[0].t
        out[name] = {"us_a_ray": round(1e6 * seconds / n, 3), "hits": int(np.isfinite(t).sum())}
        if kind == "boxes":
            out[name]["rounds"] = made[0].rounds
        np.save(work / f"two_level_{name}_{kind}_{trees}.npy", t)
        flat = work / f"two_level_{name}_flat_{trees}.npy"
        if kind != "flat" and flat.exists():
            other = np.load(flat)
            both = np.flatnonzero(np.isfinite(t) & np.isfinite(other))
            out[name]["hit_differs"] = int(np.sum(np.isfinite(t) != np.isfinite(other)))
            out[name]["distance_off_over_1mm"] = int(np.sum(np.abs(t[both] - other[both]) > 1e-3))
    out["peak_rss_growth_mb"] = round((_rss() - before) / 2**20)
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))))  # noqa: T201
