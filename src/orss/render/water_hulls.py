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
all objects of an ``instance_id`` of which one floats, so a boat of several grouped parts counts
as one. Where the water has an outline, only points inside it can be dry: beside it is land.

Both conditions are of geometry only, so there is no noise in them and they hold for a tilted,
scaled or copied hull alike.

Cost. Each mesh has one tree, whatever its copies: rays are turned into the mesh's frame.
Things that differ only in heading and in position on the water share their outline and their
check. A grid over the things' boxes keeps a batch of rays from asking every thing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from orss.render.geometry import TriangleMesh
from orss.render.intersect import Intersector, shared_intersector
from orss.scene.surface._index import GridIndex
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
_SAMPLES = 96
#: share of the places that may show water or nothing before it is said
_SHARE = 0.01
#: segment pairs compared at a time
_PAIRS = 500_000
#: names given in a warning
_NAMED = 3
#: decimals of a pose (matrix entries, metres) at which two things count as alike
_ALIKE = 9


@dataclass(frozen=True, eq=False)
class _Part:
    """One mesh of a thing: its tree, in the mesh's frame less its own centre, and how a place
    of the thing's frame gets there: ``inverse @ q - shift``."""

    intersector: Intersector
    inverse: FloatArray  # (3, 3)
    shift: FloatArray  # (3,)


@dataclass(frozen=True, eq=False)
class _Shape:
    """A thing in its own frame: heading 0, over the origin, z = 0 at the water level."""

    parts: tuple[_Part, ...]
    outline: InsideAreas | None  # None: no outline, so nothing is dry
    low: FloatArray  # (2,) box of the outline
    high: FloatArray
    #: what is wrong with it, to be said once with its name
    note: str | None = None

    def down(self, xy_m: FloatArray, from_m: float) -> FloatArray:
        """z of the first surface of the thing straight under ``(xy, from_m)``, NaN where there
        is none."""
        n = len(xy_m)
        start = np.column_stack([xy_m, np.full(n, from_m)])
        nearest = np.full(n, np.inf)
        for part in self.parts:
            origin = np.ascontiguousarray(start @ part.inverse.T - part.shift, np.float32)
            # not of length 1: the distance along it is then in the thing's metres
            direction = np.ascontiguousarray(
                np.broadcast_to(-part.inverse[:, 2], (n, 3)), np.float32
            )
            found = part.intersector.intersect(origin, direction)
            nearest[found.index] = np.minimum(nearest[found.index], found.t)
        return np.where(np.isfinite(nearest), from_m - nearest, np.nan)

    def dry(self, xy_m: FloatArray) -> BoolArray:
        """Which places ``(n, 2)`` of the water surface are dry inside the thing."""
        if self.outline is None:
            return np.zeros(len(xy_m), bool)
        out = np.all((xy_m >= self.low) & (xy_m <= self.high), axis=1)
        at = np.flatnonzero(out)
        if len(at):
            out[at] = self.outline.evaluate(xy_m[at]) > 0
            at = np.flatnonzero(out)
        if len(at):
            out[at] = np.isfinite(self.down(xy_m[at], 0.0))
        return out


@dataclass(frozen=True, eq=False)
class Hull:
    """One floating thing: a shape, turned by its heading and put at its place."""

    shape: _Shape
    anchor: FloatArray  # (2,) world
    turn: FloatArray  # (2, 2), the thing's frame to the world

    def covers(self, xy_m: FloatArray) -> BoolArray:
        """Which world places ``(n, 2)`` of the water surface are dry inside this hull."""
        return self.shape.dry((xy_m - self.anchor) @ self.turn)


@dataclass(frozen=True, eq=False)
class DryHulls:
    """The floating things of a scene with water."""

    hulls: tuple[Hull, ...]
    #: the water's own outline; ``None``: water everywhere
    water: InsideAreas | None = None
    #: triangles of the trees that are kept, each mesh once
    triangles: int = 0

    @cached_property
    def _grid(self) -> tuple[GridIndex, list[_Shape], NDArray[np.int64]]:
        boxes = np.empty((len(self.hulls), 4))
        for k, hull in enumerate(self.hulls):
            low, high = hull.shape.low, hull.shape.high
            corners = np.array([(x, y) for x in (low[0], high[0]) for y in (low[1], high[1])])
            at = corners @ hull.turn.T + hull.anchor
            boxes[k] = *at.min(axis=0), *at.max(axis=0)
        shapes = list(dict.fromkeys(hull.shape for hull in self.hulls))
        number = {shape: k for k, shape in enumerate(shapes)}
        return GridIndex(boxes), shapes, np.array([number[h.shape] for h in self.hulls])

    def covers(self, xy_m: FloatArray) -> BoolArray:
        """Which world places ``(n, 2)`` of the water surface are dry."""
        out = np.zeros(len(xy_m), bool)
        at = np.arange(len(xy_m))
        if self.water is not None:
            at = at[self.water.evaluate(xy_m) > 0]
        index, shapes, shape_of = self._grid
        point, hull = index.pairs(xy_m[at])
        if not len(point):
            return out
        point = at[point]
        anchors = np.stack([h.anchor for h in self.hulls])
        turns = np.stack([h.turn for h in self.hulls])
        local = np.einsum("ni,nij->nj", xy_m[point] - anchors[hull], turns[hull])
        kind = shape_of[hull]
        for k in np.unique(kind):
            these = np.flatnonzero((kind == k) & ~out[point])
            out[point[these[shapes[k].dry(local[these])]]] = True
        return out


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


def _shape(
    meshes: Sequence[TriangleMesh],
    parts: Sequence[tuple[int, FloatArray]],
    trees: dict[int, tuple[Intersector, FloatArray]],
) -> _Shape | None:
    """The shape of ``parts``, ``(mesh, 3 x 4)`` in the thing's own frame; None where it lies
    wholly under the water, and is seen as anything is there."""
    triangles = np.concatenate(
        [(meshes[m].vertices @ a[:, :3].T + a[:, 3])[meshes[m].faces] for m, a in parts]
    )
    height = triangles[:, :, 2]
    nothing = np.zeros(2)
    if height.max() <= 0.0:
        return None
    if height.min() >= 0.0:
        above = "does not reach down to the water, so there is no inside to keep dry"
        return _Shape((), None, nothing, nothing, above)
    kept = []
    for m, a in parts:
        if m not in trees:
            vertices = meshes[m].vertices
            # float32 keeps fewer digits far from the mesh's own origin: move it there
            centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
            tree = shared_intersector(
                np.ascontiguousarray(vertices - centre, np.float32),
                np.ascontiguousarray(meshes[m].faces, np.uint32),
            )
            trees[m] = tree, centre
        tree, centre = trees[m]
        inverse = np.linalg.inv(a[:, :3])
        kept.append(_Part(tree, inverse, inverse @ a[:, 3] + centre))
    segments = _cut(triangles, 0.0)
    rings = waterline_outlines(segments)
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    if rings:
        corners = np.concatenate(rings)
        shape = _Shape(tuple(kept), _areas(rings), corners.min(axis=0), corners.max(axis=0))
    else:
        shape = _Shape(tuple(kept), None, nothing, nothing)
    # what a look straight down finds: a floor under water that stays wet, or nothing
    cell = max(float((high - low)[:2].max()) / _SAMPLES, _WELD_M)
    x, y = (np.arange(low[k] + cell / 2, high[k], cell) for k in (0, 1))
    places = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    z = shape.down(places, float(high[2]) + _ABOVE_M)
    within = _hull_of(segments)
    among = np.zeros(len(places), bool) if within is None else within.evaluate(places) > 0
    dry = shape.dry(places)
    note = None
    if (among & (z < -_UNDER_M) & ~dry).sum() > _SHARE * among.sum():
        note = (
            "shows water inside: its hull does not close round the inside at the water "
            "level (a hole in the mesh, or a rim under water)"
        )
    elif shape.outline is not None:
        inside = shape.outline.evaluate(places) > 0
        if (inside & np.isnan(z)).sum() > _SHARE * inside.sum():
            note = (
                "is open below inside its waterline, and water shows through wherever no part "
                "of it lies under the water"
            )
            return _Shape(shape.parts, shape.outline, shape.low, shape.high, note)
    if note is not None:  # a hull that does not close keeps nothing out
        return _Shape(shape.parts, None, nothing, nothing, note)
    return shape


def dry_hulls(
    meshes: Sequence[TriangleMesh],
    things: Mapping[str, Sequence[tuple[int, np.ndarray]]],
    level_m: float,
    water: InsideAreas | None = None,
) -> tuple[DryHulls | None, list[str]]:
    """``(hulls, warnings)`` of the floating ``things``, ``{name: [(mesh, 3 x 4 matrix)]}``, in
    water at ``level_m`` within the outline ``water`` (None: everywhere). A thing that does not
    reach across the level, or whose outline encloses nothing, keeps the water as it is."""
    hulls: list[Hull] = []
    said: dict[str, list[str]] = {}
    trees: dict[int, tuple[Intersector, FloatArray]] = {}
    shapes: dict[tuple[object, ...], _Shape | None] = {}
    for name, parts in things.items():
        # the thing's own frame: the first part's place, at heading 0
        first = parts[0][1]
        heading = float(np.arctan2(first[1, 0], first[0, 0]))
        c, s = float(np.cos(heading)), float(np.sin(heading))
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        anchor = np.array([first[0, 3], first[1, 3], level_m])
        own = []
        for mesh, matrix in parts:
            moved = matrix.copy()
            moved[:, 3] -= anchor
            own.append((mesh, rotation.T @ moved))
        key = tuple((m, (np.round(a, _ALIKE) + 0.0).tobytes()) for m, a in own)
        if key not in shapes:
            shapes[key] = _shape(meshes, own, trees)
        shape = shapes[key]
        if shape is None:
            continue
        if shape.note is not None:
            said.setdefault(shape.note, []).append(name)
        if shape.outline is not None:
            hulls.append(Hull(shape, anchor[:2], rotation[:2, :2]))
    warnings = []
    for what, names in said.items():
        more = f" and {len(names) - _NAMED} more" if len(names) > _NAMED else ""
        listed = ", ".join(repr(n) for n in names[:_NAMED])
        warnings.append(f"floating: {listed}{more} {what}")
    if not hulls:
        return None, warnings
    triangles = sum(len(meshes[m].faces) for m in trees)
    return DryHulls(tuple(hulls), water, triangles), warnings
