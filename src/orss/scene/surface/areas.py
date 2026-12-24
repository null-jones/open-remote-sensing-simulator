"""One mask for many areas and lines of a width (ADR-0002 amendment 1).

``c(p) = 1`` when ``p`` is inside any area or within half its width of any line, else 0.
A point is inside an area when it is inside the outline and inside none of the holes, each
ring decided by the even-odd rule: a hole that reaches outside its outline adds nothing, and
a hole given twice is still a hole. A ray from ``p`` towards
+x crosses the edge from ``a`` to ``b``, taken from its lower end ``a`` to its upper end
``b``, when ``a_y <= p_y < b_y`` and ``p_x < a_x + (p_y - a_y) (b_x - a_x) / (b_y - a_y)``.
Because the ends are taken in this order, two areas that share an edge compute the same
numbers for it, so a point on the edge is in exactly one of them. Horizontal edges never
cross. Lines cover the points within ``width / 2`` of any of their segments, so that their
ends and joins are round.

Speed: a grid over the areas' boxes finds the areas near a point, and each area's edges are
binned into horizontal slabs, cut where the corners lie so that each holds about as many
edges, so that a ray is tested against few of them; lines are cut into short pieces in a
second grid. An outline with no sloped edge holds no point and is left out.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

from orss.scene.surface._common import CHUNK_POINTS, FloatArray, IntArray, as_points, require
from orss.scene.surface._index import (
    GridIndex,
    _expand,
    segment_boxes,
    segment_distance,
    split_segments,
)

Ring = Sequence[tuple[float, float]]
Area = tuple[Ring, Sequence[Ring]]
"""``(outer, holes)``, corners ``(x, y)`` in metres in order."""
WideLine = tuple[Ring, float]
"""``(points, width)`` in metres."""

_EDGES_PER_SLAB = 8
_SLAB_ENTRIES_PER_EDGE = 8
_PIECE_M = 4.0
_MAX_PIECES = 200_000
_PAIR_BUDGET = 2_000_000


@dataclass(frozen=True)
class _Outlines:
    """Areas ready for ray casting; only those with a sloped edge in their outline."""

    boxes: FloatArray  # (areas, 4)
    index: GridIndex
    a: FloatArray  # lower end of each edge
    b: FloatArray  # upper end
    ring: IntArray  # of each edge: 0 the outline, k the k-th hole
    y0: FloatArray
    span: FloatArray
    bounds: FloatArray  # lower edge of each slab, as area + height within the area (0 to 1)
    start: IntArray  # of each slab's edges in items
    count: IntArray
    items: IntArray
    tests: FloatArray  # most edges a ray from a point in each area is tested against
    source: IntArray  # the place of each of these areas in the list given


def _height(y: FloatArray, y0: FloatArray, span: FloatArray) -> FloatArray:
    """The height within an area, from 0 to just under 1; it never decreases with ``y``."""
    return np.clip((y - y0) / span, 0.0, 1.0 - 1e-9)


def _outlines(areas: Sequence[Area]) -> _Outlines:
    lows: list[FloatArray] = []
    highs: list[FloatArray] = []
    owners: list[IntArray] = []
    rings_of: list[IntArray] = []
    boxes_of: list[tuple[float, ...]] = []
    sources: list[int] = []
    for place, (outer, holes) in enumerate(areas):
        rings = [np.asarray(ring, dtype=np.float64) for ring in (outer, *holes)]
        for ring in rings:
            require(
                ring.ndim == 2 and len(ring) >= 3 and ring.shape[1] == 2,
                "areas",
                "every outline and hole needs at least three (x, y) corners",
            )
            require(bool(np.all(np.isfinite(ring))), "areas", "corners must be finite")
        if np.all(rings[0][:, 1] == rings[0][0, 1]):
            continue  # no sloped edge: nothing is inside
        i = len(boxes_of)
        for k, ring in enumerate(rings):
            a, b = ring, np.roll(ring, -1, axis=0)
            flip = (a[:, 1] > b[:, 1])[:, None]
            a, b = np.where(flip, b, a), np.where(flip, a, b)
            sloped = a[:, 1] != b[:, 1]
            lows.append(a[sloped])
            highs.append(b[sloped])
            owners.append(np.full(int(np.count_nonzero(sloped)), i, dtype=np.int64))
            rings_of.append(np.full(int(np.count_nonzero(sloped)), k, dtype=np.int64))
        boxes_of.append((*rings[0].min(axis=0), *rings[0].max(axis=0)))
        sources.append(place)
    n = len(boxes_of)
    boxes = np.array(boxes_of, dtype=np.float64).reshape(n, 4)
    a = np.concatenate(lows) if lows else np.empty((0, 2))
    b = np.concatenate(highs) if highs else np.empty((0, 2))
    owner = np.concatenate(owners) if owners else np.empty(0, dtype=np.int64)
    ring_of = np.concatenate(rings_of) if rings_of else np.empty(0, dtype=np.int64)

    edges = np.bincount(owner, minlength=n)
    y0 = boxes[:, 1].copy()
    span = np.maximum(boxes[:, 3] - y0, 1e-9)
    key_a = owner + _height(a[:, 1], y0[owner], span[owner])
    key_b = owner + _height(b[:, 1], y0[owner], span[owner])
    ends = np.sort(np.concatenate([key_a, key_b]))
    first_end = 2 * (np.cumsum(edges) - edges)
    slabs = np.maximum(edges // _EDGES_PER_SLAB, 1)
    while True:
        # Cut at quantiles of the edges' ends: an outline with its corners crowded in one
        # place gets its slabs there.
        which, rank = _expand(slabs)
        at = first_end[which] + rank * 2 * edges[which] // slabs[which]
        cuts = np.where(rank == 0, which.astype(np.float64), ends[np.minimum(at, len(ends) - 1)])
        bounds = np.unique(cuts)
        lo = np.searchsorted(bounds, key_a, side="right") - 1
        hi = np.searchsorted(bounds, key_b, side="right") - 1
        entries = np.bincount(owner, weights=hi - lo + 1, minlength=n)
        over = (entries > _SLAB_ENTRIES_PER_EDGE * edges) & (slabs > 1)
        if not over.any():
            break
        slabs = np.where(over, slabs // 2, slabs)
    which, rank = _expand(hi - lo + 1)
    slot = lo[which] + rank
    count = np.bincount(slot, minlength=len(bounds))
    first = np.searchsorted(bounds, np.arange(n, dtype=np.float64))
    tests = np.maximum(np.maximum.reduceat(count, first), 1) if n else np.empty(0)
    return _Outlines(
        boxes=boxes,
        index=GridIndex(boxes),
        a=a,
        b=b,
        ring=ring_of,
        y0=y0,
        span=span,
        bounds=bounds,
        start=np.cumsum(count) - count,
        count=count,
        items=which[np.argsort(slot, kind="stable")],
        tests=np.asarray(tests, dtype=np.float64),
        source=np.array(sources, dtype=np.int64),
    )


@dataclass(frozen=True)
class _Pieces:
    """Lines cut into short segments."""

    a: FloatArray
    b: FloatArray
    half: FloatArray
    index: GridIndex


def _pieces(lines: Sequence[WideLine]) -> _Pieces:
    starts: list[FloatArray] = []
    ends: list[FloatArray] = []
    halves: list[FloatArray] = []
    for points, width in lines:
        xy = np.asarray(points, dtype=np.float64)
        require(
            xy.ndim == 2 and len(xy) >= 2 and xy.shape[1] == 2 and bool(np.all(np.isfinite(xy))),
            "lines",
            "every line needs at least two finite (x, y) points",
        )
        require(bool(np.isfinite(width)) and width > 0, "lines", "widths must be above 0")
        starts.append(xy[:-1])
        ends.append(xy[1:])
        halves.append(np.full(len(xy) - 1, width / 2))
    a = np.concatenate(starts) if starts else np.empty((0, 2))
    b = np.concatenate(ends) if ends else np.empty((0, 2))
    half = np.concatenate(halves) if halves else np.empty(0)
    if len(a):
        lengths = np.hypot(*(b - a).T)
        piece = max(_PIECE_M, float(lengths.sum()) / _MAX_PIECES)
        counts = np.maximum(np.ceil(lengths / piece), 1).astype(np.int64)
        half = half[_expand(counts)[0]]
        a, b = split_segments(a, b, piece)
    return _Pieces(a, b, half, GridIndex(segment_boxes(a, b, half)))


def _busiest(index: GridIndex, weights: FloatArray) -> float:
    """The largest sum of ``weights`` of the items in one cell of the grid."""
    if index.size == 0:
        return 0.0
    return float(np.add.reduceat(weights[index.items], index.starts).max())


@dataclass(frozen=True)
class InsideAreas:
    """1 inside any area or within half its width of any line, else 0.

    Attributes:
        areas: ``(outer, holes)`` outlines in metres; outlines may cross themselves (even-odd).
        lines: ``(points, width)`` in metres.
    """

    areas: Sequence[Area] = ()
    lines: Sequence[WideLine] = ()

    def __post_init__(self) -> None:
        require(bool(self.areas) or bool(self.lines), "areas", "give areas or lines")

    @cached_property
    def _outlines(self) -> _Outlines:
        return _outlines(self.areas)

    @cached_property
    def _pieces(self) -> _Pieces:
        return _pieces(self.lines)

    @property
    def tests_per_point(self) -> float:
        """About the most edges and line pieces one point is tested against: what the
        evaluation costs where the mask is busiest (an overestimate by the grid's cells)."""
        return _busiest(self._outlines.index, self._outlines.tests) + _busiest(
            self._pieces.index, np.ones(len(self._pieces.a))
        )

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """The mask at ``points_m`` (n, 2), metres east and north."""
        points = as_points(points_m)
        inside = np.zeros(len(points), dtype=bool)
        step = self._step
        for start in range(0, len(points), step):
            chunk = points[start : start + step]
            found = inside[start : start + step]
            found[self._in_areas(chunk)[0]] = True
            self._on_lines(chunk, found)
        return inside.astype(np.float64)

    def last_area(self, points_m: npt.ArrayLike) -> IntArray:
        """For each point, the place in ``areas`` of the last area containing it, or -1."""
        points = as_points(points_m)
        out = np.full(len(points), -1, dtype=np.int64)
        step = self._step
        for start in range(0, len(points), step):
            point, area = self._in_areas(points[start : start + step])
            np.maximum.at(out[start : start + step], point, self._outlines.source[area])
        return out

    @property
    def _step(self) -> int:
        return int(np.clip(_PAIR_BUDGET / max(self.tests_per_point, 1.0), 1, CHUNK_POINTS))

    def _in_areas(self, points: FloatArray) -> tuple[IntArray, IntArray]:
        """The pairs (point, area) with the point inside the area."""
        shapes = self._outlines
        point, area = shapes.index.pairs(points)
        if len(point) == 0:
            return point, area
        p, box = points[point], shapes.boxes[area]
        near = (
            (p[:, 0] >= box[:, 0])
            & (p[:, 0] <= box[:, 2])
            & (p[:, 1] >= box[:, 1])
            & (p[:, 1] < box[:, 3])
        )
        point, area, p = point[near], area[near], p[near]
        key = area + _height(p[:, 1], shapes.y0[area], shapes.span[area])
        slot = np.searchsorted(shapes.bounds, key, side="right") - 1
        pair, rank = _expand(shapes.count[slot])
        edge = shapes.items[shapes.start[slot][pair] + rank]
        a, b, q = shapes.a[edge], shapes.b[edge], p[pair]
        spanned = (a[:, 1] <= q[:, 1]) & (q[:, 1] < b[:, 1])
        x = a[:, 0] + (q[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        x = np.clip(x, np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0]))
        hit = spanned & (q[:, 0] < x)
        ring = shapes.ring[edge]
        inside = np.bincount(pair[hit & (ring == 0)], minlength=len(point)) % 2 == 1
        in_hole = hit & (ring > 0)
        if in_hole.any():
            rings = int(ring.max()) + 1
            keys, times = np.unique(pair[in_hole] * rings + ring[in_hole], return_counts=True)
            inside[keys[times % 2 == 1] // rings] = False
        return point[inside], area[inside]

    def _on_lines(self, points: FloatArray, found: npt.NDArray[np.bool_]) -> None:
        pieces = self._pieces
        if len(pieces.a) == 0:
            return

        def beyond(p: FloatArray, i: IntArray) -> FloatArray:
            return segment_distance(p, pieces.a[i], pieces.b[i])[0] - pieces.half[i]

        found |= pieces.index.reduce(points, beyond, fill=np.inf, smallest=True) <= 0.0
