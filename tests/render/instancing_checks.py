"""Comparing the flattened and the instanced Embree routes ray by ray.

The two keep float32 numbers in different frames (an error of position of rounding size moves the
crossing of a grazing ray along the surface by that error over the cosine of incidence), so a ray that passes within rounding of an
edge may meet one triangle on one route and its neighbour (or nothing) on the other. Every such
ray must be explained by a float64 intersection with the triangles involved; anything else is a
fault. For rays that meet the same triangle on both, the hit points must agree within
``tolerance``: 2e-6 of the coordinates involved (float32 keeps about 6e-8, and a distance goes
through a few such operations), divided by the cosine of incidence (at least 0.01), since a
grazing ray slides along the surface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orss.render.geometry import Geometry
from orss.render.intersect import EmbreeIntersector, Hits, InstancedEmbreeIntersector
from orss.render.tracer import RAY_OFFSET


@dataclass
class Comparison:
    rays: int = 0
    both_hit: int = 0
    other_triangle: int = 0  # ties and edges
    only_one_hit: int = 0
    occlusion_differs: int = 0
    worst_point_m: float = 0.0

    @property
    def differing(self) -> int:
        return self.other_triangle + self.only_one_hit


def _full(hits: Hits, n: int):
    t = np.full(n, np.inf)
    instance, face = np.full(n, -1), np.full(n, -1)
    u, v = np.zeros(n), np.zeros(n)
    t[hits.index], instance[hits.index], face[hits.index] = hits.t, hits.instance, hits.face
    u[hits.index], v[hits.index] = hits.u, hits.v
    return t, instance, face, u, v


def _squash(geometry: Geometry, instance: np.ndarray) -> np.ndarray:
    """Largest over smallest stretch of each placement: how much faster its normals turn."""
    stretch = np.linalg.svd(geometry.linear, compute_uv=False)
    out: np.ndarray = (stretch[:, 0] / stretch[:, 2])[instance]
    return out


def _triangle(geometry: Geometry, instance: int, face: int) -> np.ndarray:
    mesh = geometry.meshes[geometry.mesh_of[instance]]
    p = mesh.vertices[mesh.faces[face]]
    return p @ geometry.linear[instance].T + geometry.translation[instance]


def _exact(triangle: np.ndarray, origin: np.ndarray, direction: np.ndarray):
    """``(t, edge, cosine)`` in float64: the distance to the triangle's plane, how far inside
    the triangle the crossing is (negative: outside), metres, and the cosine of incidence."""
    a, b, c = triangle
    normal = np.cross(b - a, c - a)
    area = np.linalg.norm(normal)
    if area == 0:
        return np.nan, 0.0, 0.0
    normal /= area
    cosine = float(normal @ direction)
    if cosine == 0:
        return np.nan, 0.0, 0.0
    t = float(normal @ (a - origin)) / cosine
    point = origin + t * direction
    inside = min(
        float(np.cross(normal, q - p) @ (point - p)) / np.linalg.norm(q - p)
        for p, q in ((a, b), (b, c), (c, a))
    )
    return t, inside, abs(cosine)


def _explained(geometry, origin, direction, hit_a, hit_b, scale: float) -> bool:
    """Is the disagreement a matter of rounding? ``hit_*`` are ``(instance, face)`` or None."""
    eps = 2e-6 * scale
    found = [
        None if h is None else _exact(_triangle(geometry, *h), origin, direction)
        for h in (hit_a, hit_b)
    ]
    # the crossing lies within rounding of an edge or of the ray's start, or the ray runs along
    # the surface
    grazed = [
        f is not None and (abs(f[1]) <= eps / max(f[2], 0.01) or f[2] <= 1e-3 or abs(f[0]) * f[2] <= eps)
        for f in found
    ]
    if any(grazed):
        return True
    if found[0] is None or found[1] is None:
        return False
    # two surfaces in the same place: coplanar faces, or a shared edge
    return abs(found[0][0] - found[1][0]) * max(found[0][2], 0.01) <= eps


def compare(geometry: Geometry, origin: np.ndarray, direction: np.ndarray) -> Comparison:
    """Trace both routes; raise ``AssertionError`` for anything rounding cannot explain."""
    flat = EmbreeIntersector(geometry)
    instanced = InstancedEmbreeIntersector(geometry)
    n = len(origin)
    hits_a, hits_b = flat.intersect(origin, direction), instanced.intersect(origin, direction)
    ta, ia, fa, ua, va = _full(hits_a, n)
    tb, ib, fb, ub, vb = _full(hits_b, n)
    out = Comparison(rays=n)
    o, d = origin.astype(np.float64), direction.astype(np.float64)
    reach = np.maximum(np.abs(geometry.translation).max(initial=0.0), np.abs(o).max(axis=1))
    both = (ia >= 0) & (ib >= 0)
    same = both & (ia == ib) & (fa == fb)
    out.both_hit = int(both.sum())
    out.other_triangle = int((both & ~same).sum())
    out.only_one_hit = int(((ia >= 0) != (ib >= 0)).sum())
    for i in np.flatnonzero((ia != ib) | (fa != fb)):
        scale = 10.0 + reach[i] + min(ta[i], tb[i])
        a = None if ia[i] < 0 else (ia[i], fa[i])
        b = None if ib[i] < 0 else (ib[i], fb[i])
        assert _explained(geometry, o[i], d[i], a, b, scale), (
            f"ray {i} {o[i]} {d[i]}: flat {a} at {ta[i]}, instanced {b} at {tb[i]}"
        )
    # the same triangle: the same point, and the same barycentric coordinates
    rows = np.flatnonzero(same)
    if rows.size:
        surfaces = [
            geometry.surface(ia[rows], fa[rows], u[rows], v[rows])
            for u, v in ((ua, va), (ub, vb))
        ]
        apart = np.linalg.norm(surfaces[0].point - surfaces[1].point, axis=1)
        cosine = np.abs(np.einsum("ij,ij->i", surfaces[0].geometric, d[rows]))
        allowed = 2e-6 * (10.0 + reach[rows] + ta[rows]) / np.maximum(cosine, 0.01)
        slide = np.abs(ta[rows] - tb[rows])
        for name, value in (("point", apart), ("distance", slide)):
            worst = int(np.argmax(value - allowed))
            assert value[worst] <= allowed[worst], (name, value[worst], allowed[worst])
        out.worst_point_m = float(apart.max())
        np.testing.assert_array_equal(surfaces[0].geometric, surfaces[1].geometric)
        # smooth normals follow the barycentric coordinates, which follow the point
        moved = np.maximum(np.abs(ua - ub), np.abs(va - vb))[rows]
        turned = np.abs(surfaces[0].shading - surfaces[1].shading).max(axis=1)
        squash = _squash(geometry, ia[rows])
        worst = int(np.argmax(turned - 4 * squash * moved))
        assert turned[worst] <= 1e-6 + 4 * squash[worst] * moved[worst], (turned[worst], moved[worst])
    occluded = [x.occluded(origin, direction) for x in (flat, instanced)]
    np.testing.assert_array_equal(occluded[0], ia >= 0)
    np.testing.assert_array_equal(occluded[1], ib >= 0)
    out.occlusion_differs = int((occluded[0] != occluded[1]).sum())
    return out


def spawned_rays(geometry: Geometry, origin, direction, rng: np.random.Generator):
    """Bounces from the first hits, started off the surface as the tracer starts them."""
    hits = InstancedEmbreeIntersector(geometry).intersect(origin, direction)
    surface = geometry.surface(hits.instance, hits.face, hits.u, hits.v)
    out = rng.normal(size=surface.point.shape)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    normal = surface.geometric.astype(np.float64)
    side = np.sign(np.sum(normal * out, axis=1, keepdims=True))
    offset = RAY_OFFSET * (1.0 + np.abs(surface.point).max(axis=1, keepdims=True))
    start = surface.point + offset * side * normal
    return start.astype(np.float32), out.astype(np.float32)
