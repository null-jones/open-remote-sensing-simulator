"""One mask for many areas and lines of a width (ADR-0002 amendment 1).

``c(p) = 1`` when ``p`` is inside any area or within half its width of any line, else 0.
An area is decided by the even-odd rule over its outline and holes: a ray from ``p`` towards
+x crosses the edge from ``a`` to ``b``, taken from its lower end ``a`` to its upper end
``b``, when ``a_y <= p_y < b_y`` and ``p_x < a_x + (p_y - a_y) (b_x - a_x) / (b_y - a_y)``.
Because the ends are taken in this order, two areas that share an edge compute the same
numbers for it, so a point on the edge is in exactly one of them. Horizontal edges never
cross. Lines cover the points within ``width / 2`` of any of their segments, so that their
ends and joins are round.

Speed: a grid over the areas' boxes finds the areas near a point, and each area's edges are
binned into horizontal slabs, so that a ray is tested against few of them; lines are cut into
short pieces in a second grid.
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
    """Areas ready for ray casting."""

    boxes: FloatArray  # (areas, 4)
    index: GridIndex
    a: FloatArray  # lower end of each edge
    b: FloatArray  # upper end
    first: IntArray  # first slab of each area
    slabs: IntArray  # slabs of each area
    y0: FloatArray
    height: FloatArray  # of one slab
    start: IntArray  # of each slab's edges in items
    count: IntArray
    items: IntArray
    tests: FloatArray  # edges a ray from a point in each area is expected to be tested against


def _outlines(areas: Sequence[Area]) -> _Outlines:
    n = len(areas)
    lows: list[FloatArray] = []
    highs: list[FloatArray] = []
    owners: list[IntArray] = []
    boxes = np.empty((n, 4))
    for i, (outer, holes) in enumerate(areas):
        rings = [np.asarray(ring, dtype=np.float64) for ring in (outer, *holes)]
        for ring in rings:
            require(
                ring.ndim == 2 and len(ring) >= 3 and ring.shape[1] == 2,
                "areas",
                "every outline and hole needs at least three (x, y) corners",
            )
            require(bool(np.all(np.isfinite(ring))), "areas", "corners must be finite")
            a, b = ring, np.roll(ring, -1, axis=0)
            flip = (a[:, 1] > b[:, 1])[:, None]
            a, b = np.where(flip, b, a), np.where(flip, a, b)
            sloped = a[:, 1] != b[:, 1]
            lows.append(a[sloped])
            highs.append(b[sloped])
            owners.append(np.full(int(np.count_nonzero(sloped)), i, dtype=np.int64))
        boxes[i] = (*rings[0].min(axis=0), *rings[0].max(axis=0))
    a = np.concatenate(lows) if lows else np.empty((0, 2))
    b = np.concatenate(highs) if highs else np.empty((0, 2))
    owner = np.concatenate(owners) if owners else np.empty(0, dtype=np.int64)

    edges = np.bincount(owner, minlength=n)
    y0 = boxes[:, 1].copy()
    span = np.maximum(boxes[:, 3] - y0, 1e-9)
    slabs = np.maximum(edges // _EDGES_PER_SLAB, 1)
    while True:
        height = span / slabs
        lo, hi = (
            np.clip(np.floor((end[:, 1] - y0[owner]) / height[owner]), 0, slabs[owner] - 1).astype(
                np.int64
            )
            for end in (a, b)
        )
        entries = np.bincount(owner, weights=hi - lo + 1, minlength=n)
        over = (entries > _SLAB_ENTRIES_PER_EDGE * edges) & (slabs > 1)
        if not over.any():
            break
        slabs = np.where(over, slabs // 2, slabs)
    first = np.cumsum(slabs) - slabs
    which, rank = _expand(hi - lo + 1)
    slot = first[owner[which]] + lo[which] + rank
    count = np.bincount(slot, minlength=int(slabs.sum()))
    return _Outlines(
        boxes=boxes,
        index=GridIndex(boxes),
        a=a,
        b=b,
        first=first,
        slabs=slabs,
        y0=y0,
        height=height,
        start=np.cumsum(count) - count,
        count=count,
        items=which[np.argsort(slot, kind="stable")],
        tests=entries / slabs,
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
        step = int(np.clip(_PAIR_BUDGET / max(self.tests_per_point, 1.0), 1, CHUNK_POINTS))
        for start in range(0, len(points), step):
            chunk = points[start : start + step]
            found = inside[start : start + step]
            self._in_areas(chunk, found)
            self._on_lines(chunk, found)
        return inside.astype(np.float64)

    def _in_areas(self, points: FloatArray, found: npt.NDArray[np.bool_]) -> None:
        shapes = self._outlines
        point, area = shapes.index.pairs(points)
        if len(point) == 0:
            return
        p, box = points[point], shapes.boxes[area]
        near = (
            (p[:, 0] >= box[:, 0])
            & (p[:, 0] <= box[:, 2])
            & (p[:, 1] >= box[:, 1])
            & (p[:, 1] < box[:, 3])
        )
        point, area, p = point[near], area[near], p[near]
        slab = np.clip(
            np.floor((p[:, 1] - shapes.y0[area]) / shapes.height[area]), 0, shapes.slabs[area] - 1
        ).astype(np.int64)
        slot = shapes.first[area] + slab
        pair, rank = _expand(shapes.count[slot])
        edge = shapes.items[shapes.start[slot][pair] + rank]
        a, b, q = shapes.a[edge], shapes.b[edge], p[pair]
        spanned = (a[:, 1] <= q[:, 1]) & (q[:, 1] < b[:, 1])
        x = a[:, 0] + (q[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        x = np.clip(x, np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0]))
        crossed = np.bincount(pair[spanned & (q[:, 0] < x)], minlength=len(point))
        found[point[crossed % 2 == 1]] = True

    def _on_lines(self, points: FloatArray, found: npt.NDArray[np.bool_]) -> None:
        pieces = self._pieces
        if len(pieces.a) == 0:
            return

        def beyond(p: FloatArray, i: IntArray) -> FloatArray:
            return segment_distance(p, pieces.a[i], pieces.b[i])[0] - pieces.half[i]

        found |= pieces.index.reduce(points, beyond, fill=np.inf, smallest=True) <= 0.0
