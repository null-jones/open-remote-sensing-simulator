"""Dry insides of floating objects (WP-8.9c; docs/science/physics/water.md).

A water body fills everything below its level, so an open boat whose floor is under the water
would show water inside. A point ``p`` of the water surface is **dry** for a floating thing when
both hold:

1. ``p`` lies inside the thing's *waterline outline*: the plane at the water level cuts its
   triangles into segments, and the outline is the outer boundary of each set of segments that
   touch or cross (parts that overlap close each other's gaps, as the tubes and the transom of
   an inflatable do; a loose end inside the outline does no harm);
2. the vertical line down from ``p`` meets the thing itself, its floor or its hull.

The first keeps water over the parts of a hull that bulge out below the surface, the second
where the hull is open below (a hole through the bottom, or the pool of a ring of pontoons).
A dry point is not part of the water surface: rays pass it and meet what is below. A thing is
all floating objects of one ``instance_id``, so a boat of several grouped parts counts as one.

Both conditions are of geometry only, so there is no noise in them and they hold for a tilted,
scaled or copied hull alike.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from orss.render.geometry import TriangleMesh
from orss.render.intersect import Intersector, triangle_intersector
from orss.scene.surface.areas import InsideAreas

__all__ = ["DryHulls", "Hull", "dry_hulls", "waterline_outlines"]

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

#: ends of cut segments closer than this are one point, m
_WELD_M = 1e-5
#: a surface lower than this under the water level is under it, m
_UNDER_M = 1e-3
#: how far above the thing the rays of the check start, m
_ABOVE_M = 1.0
#: sample places along the longer side of the check of a thing
_SAMPLES = 160
#: share of the places that may show water or nothing before it is said
_SHARE = 0.01
#: segment pairs compared at a time
_PAIRS = 500_000
#: names given in a warning
_NAMED = 3


@dataclass(frozen=True, eq=False)
class Hull:
    """One floating thing: its waterline outline (world metres) and its triangles."""

    outline: InsideAreas
    low: FloatArray  # (2,) box of the outline
    high: FloatArray
    #: of the thing's triangles, relative to ``centre``
    intersector: Intersector
    centre: FloatArray  # (3,) world; z is the water level

    def covers(self, xy_m: FloatArray) -> BoolArray:
        """Which world places ``(n, 2)`` of the water surface are dry inside this hull."""
        out = np.all((xy_m >= self.low) & (xy_m <= self.high), axis=1)
        at = np.flatnonzero(out)
        if len(at):
            out[at] = self.outline.evaluate(xy_m[at]) > 0
            at = np.flatnonzero(out)
        if len(at):
            out[at] = np.isfinite(_down(self.intersector, xy_m[at] - self.centre[:2], 0.0))
        return out


@dataclass(frozen=True, eq=False)
class DryHulls:
    """The floating things of a scene with water."""

    hulls: tuple[Hull, ...]

    def covers(self, xy_m: FloatArray) -> BoolArray:
        """Which world places ``(n, 2)`` of the water surface are dry."""
        out = np.zeros(len(xy_m), bool)
        for hull in self.hulls:
            at = np.flatnonzero(~out)
            out[at] = hull.covers(xy_m[at])
        return out


def _down(intersector: Intersector, xy_m: FloatArray, top_m: float) -> FloatArray:
    """z of the first surface straight under ``(xy, top)``, NaN where there is none."""
    n = len(xy_m)
    origin = np.ascontiguousarray(np.column_stack([xy_m, np.full(n, top_m)]), np.float32)
    direction = np.ascontiguousarray(np.broadcast_to([0.0, 0.0, -1.0], (n, 3)), np.float32)
    found = intersector.intersect(origin, direction)
    z = np.full(n, np.nan)
    z[found.index] = origin[found.index, 2] - found.t
    return z


def _cut(triangles: FloatArray, level_m: float) -> FloatArray:
    """``(n, 2, 2)``: the segments in which the triangles ``(t, 3, 3)`` cross the level."""
    above = triangles[:, :, 2] > level_m
    count = above.sum(axis=1)
    crossing = (count > 0) & (count < 3)
    triangles, above, count = triangles[crossing], above[crossing], count[crossing]
    # the corner alone on its side first
    alone = np.where(count == 1, np.argmax(above, axis=1), np.argmin(above, axis=1))
    turn = (alone[:, None] + np.arange(3)) % 3
    t = np.take_along_axis(triangles, turn[:, :, None], axis=1)
    a = t[:, 0]
    ends = []
    for b in (t[:, 1], t[:, 2]):
        share = (level_m - a[:, 2]) / (b[:, 2] - a[:, 2])
        ends.append(a[:, :2] + share[:, None] * (b[:, :2] - a[:, :2]))
    return np.stack(ends, axis=1)


def _weld(points: FloatArray) -> tuple[FloatArray, NDArray[np.int64]]:
    """One point for each cluster of ``points`` within the weld, and each point's cluster."""
    n = len(points)
    pairs = cKDTree(points).query_pairs(_WELD_M, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    first = np.unique(label, return_index=True)[1]
    return points[first], label.astype(np.int64)


def _splits(segments: FloatArray) -> tuple[NDArray[np.int64], FloatArray]:
    """``(segment, share along it)`` of every place where another segment crosses it or ends
    on it."""
    a, b = segments[:, 0], segments[:, 1]
    low, high = np.minimum(a, b) - _WELD_M, np.maximum(a, b) + _WELD_M
    order = np.argsort(low[:, 0], kind="stable")
    last = np.searchsorted(low[order, 0], high[order, 0], side="right")
    counts = last - np.arange(len(order)) - 1
    total = np.concatenate([[0], np.cumsum(counts)])
    of: list[NDArray[np.int64]] = [np.empty(0, np.int64)]
    where: list[FloatArray] = [np.empty(0)]
    start = 0
    while start < len(order):
        stop = max(int(np.searchsorted(total, total[start] + _PAIRS)), start + 1)
        stop = min(stop, len(order))
        size = counts[start:stop]
        rank = np.repeat(np.arange(start, stop), size)
        step = np.arange(int(size.sum())) - np.repeat(np.cumsum(size) - size, size)
        i, j = order[rank], order[rank + 1 + step]
        start = stop
        near = (low[i, 1] <= high[j, 1]) & (low[j, 1] <= high[i, 1])
        i, j = i[near], j[near]
        for one, other in ((i, j), (j, i)):
            d = b[one] - a[one]
            length = np.hypot(d[:, 0], d[:, 1])
            # ends of the other that lie on this one
            for end in (a[other], b[other]):
                to = end - a[one]
                share = np.sum(to * d, axis=1) / length**2
                apart = np.abs(d[:, 0] * to[:, 1] - d[:, 1] * to[:, 0]) / length
                on = (apart <= _WELD_M) & (share > 0) & (share < 1)
                of.append(one[on])
                where.append(share[on])
            # where the two cross
            e = b[other] - a[other]
            to = a[other] - a[one]
            denominator = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                share = (to[:, 0] * e[:, 1] - to[:, 1] * e[:, 0]) / denominator
                along = (to[:, 0] * d[:, 1] - to[:, 1] * d[:, 0]) / denominator
            on = (denominator != 0) & (share > 0) & (share < 1) & (along > 0) & (along < 1)
            of.append(one[on])
            where.append(share[on])
    return np.concatenate(of), np.concatenate(where)


def waterline_outlines(segments: FloatArray) -> list[FloatArray]:
    """The outer boundary of each connected set of ``segments`` ``(n, 2, 2)``, as rings
    ``(m, 2)`` of corners; sets without area give none. The inside of a ring is the even-odd
    rule's, so loose ends on the way, walked there and back, add nothing."""
    if not len(segments):
        return []
    points, label = _weld(segments.reshape(-1, 2))
    ends = label.reshape(-1, 2)
    keep = ends[:, 0] != ends[:, 1]
    ends = ends[keep]
    if not len(ends):
        return []
    segments = points[ends]
    of, share = _splits(segments)
    cut_at = segments[of, 0] + share[:, None] * (segments[of, 1] - segments[of, 0])
    corners, label = _weld(np.concatenate([segments.reshape(-1, 2), cut_at]))
    # the points along each segment, in order
    segment = np.concatenate([np.repeat(np.arange(len(segments)), 2), of])
    at = np.concatenate([np.tile([0.0, 1.0], len(segments)), share])
    order = np.lexsort((at, segment))
    segment, node = segment[order], label[order]
    joined = segment[1:] == segment[:-1]
    edges = np.stack([node[:-1][joined], node[1:][joined]], axis=1)
    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
    if not len(edges):
        return []
    neighbours: list[list[int]] = [[] for _ in range(len(corners))]
    for i, j in edges.tolist():
        neighbours[i].append(j)
        neighbours[j].append(i)
    n = len(corners)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, component = connected_components(graph, directed=False)
    used = np.zeros(n, bool)
    used[edges] = True
    lowest = np.flatnonzero(used)[np.lexsort((corners[used, 0], corners[used, 1]))]
    starts = lowest[np.unique(component[lowest], return_index=True)[1]]
    rings = []
    for first in starts.tolist():
        ring = _outer(corners, neighbours, first, len(edges))
        x, y = ring[:, 0] - ring[0, 0], ring[:, 1] - ring[0, 1]
        area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))))
        if len(ring) >= 3 and area > _WELD_M:
            rings.append(ring)
    return rings


def _outer(
    corners: FloatArray, neighbours: list[list[int]], first: int, n_edges: int
) -> FloatArray:
    """The walk round the outside of the connected set of ``first``, its lowest corner: at each
    corner the next edge counter-clockwise from the one come by."""
    ring = [first]
    here, back = first, -np.pi / 2  # as if come from below
    second = None
    for _ in range(2 * n_edges + 2):
        to = neighbours[here]
        d = corners[to] - corners[here]
        angle = np.arctan2(d[:, 1], d[:, 0])
        offset = np.mod(angle - back, 2 * np.pi)
        offset[offset < 1e-12] = 2 * np.pi  # the way back last
        k = int(np.argmin(offset))
        there = to[k]
        if here == first:
            if second is None:
                second = there
            elif there == second:
                break
        back = float(np.arctan2(-d[k, 1], -d[k, 0]))
        here = there
        ring.append(here)
    if ring[-1] == first:
        ring.pop()
    return corners[ring]


def _areas(rings: Sequence[FloatArray]) -> InsideAreas:
    """The union of ``rings``, without holes."""
    return InsideAreas([([(float(x), float(y)) for x, y in ring], ()) for ring in rings])


def _hull_of(segments: FloatArray) -> InsideAreas | None:
    """The convex hull of the segments' ends, None where they are on one line."""
    points = segments.reshape(-1, 2)
    try:
        ring = points[ConvexHull(points).vertices]
    except (QhullError, ValueError):
        return None
    return _areas([ring])


def dry_hulls(
    meshes: Sequence[TriangleMesh],
    things: Mapping[str, Sequence[tuple[int, np.ndarray]]],
    level_m: float,
) -> tuple[DryHulls | None, list[str]]:
    """``(hulls, warnings)`` of the floating ``things``, ``{name: [(mesh, 3 x 4 matrix)]}``, in
    water at ``level_m``. A thing that does not reach across the level, or whose outline
    encloses nothing, keeps the water as it is."""
    hulls: list[Hull] = []
    said: dict[str, list[str]] = {}

    def say(name: str, what: str) -> None:
        said.setdefault(what, []).append(name)

    for name, parts in things.items():
        triangles = np.concatenate(
            [
                (meshes[mesh].vertices @ matrix[:, :3].T + matrix[:, 3])[meshes[mesh].faces]
                for mesh, matrix in parts
            ]
        )
        height = triangles[:, :, 2]
        if height.max() <= level_m:
            continue  # wholly under water: seen as anything is there
        if height.min() >= level_m:
            say(name, "does not reach down to the water, so there is no inside to keep dry")
            continue
        segments = _cut(triangles, level_m)
        rings = waterline_outlines(segments)
        low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
        centre = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, level_m])
        vertices = np.ascontiguousarray((triangles - centre).reshape(-1, 3), np.float32)
        faces = np.arange(len(vertices), dtype=np.uint32).reshape(-1, 3)
        intersector = triangle_intersector(vertices, faces)
        hull = None
        if rings:
            corners = np.concatenate(rings)
            hull = Hull(
                _areas(rings),
                corners.min(axis=0),
                corners.max(axis=0),
                intersector,
                centre,
            )
            hulls.append(hull)
        # what a look straight down finds: a floor under water that stays wet, or nothing
        cell = max(float((high - low)[:2].max()) / _SAMPLES, _WELD_M)
        x, y = (np.arange(low[k] + cell / 2, high[k], cell) for k in (0, 1))
        places = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        z = _down(intersector, places - centre[:2], float(high[2] - level_m) + _ABOVE_M)
        within = _hull_of(segments)
        among = np.zeros(len(places), bool) if within is None else within.evaluate(places) > 0
        dry = np.zeros(len(places), bool) if hull is None else hull.covers(places)
        if (among & (z < -_UNDER_M) & ~dry).sum() > _SHARE * among.sum():
            say(
                name,
                "shows water inside: its hull does not close round the inside at the water "
                "level (a hole in the mesh, or a rim under water)",
            )
        elif hull is not None:
            inside = hull.outline.evaluate(places) > 0
            if (inside & np.isnan(z)).sum() > _SHARE * inside.sum():
                say(name, "is open below inside its waterline, and water shows through there")
    warnings = []
    for what, names in said.items():
        more = f" and {len(names) - _NAMED} more" if len(names) > _NAMED else ""
        listed = ", ".join(repr(n) for n in names[:_NAMED])
        warnings.append(f"floating: {listed}{more} {what}")
    return (DryHulls(tuple(hulls)) if hulls else None), warnings
