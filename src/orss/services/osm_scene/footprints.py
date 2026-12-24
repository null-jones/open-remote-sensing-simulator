"""What is drawn on the ground and takes up room, for parking and planting alike.

Buildings, water at its drawn width, roads, paths and pavements at theirs (a car park's aisles
apart), hedges at theirs, and cars once placed. Areas are outlines with holes; lines are what the
ground's masks paint: every point within half the width of a segment.
"""

import itertools
import math
from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass
from typing import Any

from orss.services.osm_scene import geometry

_REACH_M = 8.0
"""Longest reach of a query beyond a footprint's box: a car, or a wide clearance."""
_TOUCH_M = 0.03
"""Footprints closer than this to a shape's edge count as touching it, not overlapping."""
HEDGE_RAGGED_M = 0.1
"""A hedge's edge reaches this much beyond its mapped width."""

Ring = Sequence[Sequence[float]]


_MARGIN_M = 1e-6
"""Kept round every box an edge is looked up with, so that rounding leaves none out."""


_BAND_ENTRIES = 8
"""Most bands an edge of an outline is kept in, on average: it bounds the memory."""


class _Area:
    """An outline with holes. A large one has thousands of edges and a query concerns a few
    metres of them, so the edges are kept in bands from south to north: a query reads only the
    bands it reaches, and answers as a loop over every edge would."""

    def __init__(self, kind: str, outer: Ring, holes: tuple[Ring, ...]) -> None:
        self.kind, self.outer, self.holes = kind, outer, holes
        rings = (outer, *holes)
        count = sum(map(len, rings))
        self._south = min(p[1] for ring in rings for p in ring)
        north = max(p[1] for ring in rings for p in ring)
        # An edge is kept in every band it spans, so long edges would fill them all: fewer
        # bands until each edge is kept a few times on average.
        heights = [abs(b[1] - a[1]) for ring in rings for a, b in geometry.edges(ring)]
        tall = max(north - self._south, _MARGIN_M)
        self._bands = min(max(count // 4, 1), 256)
        while self._bands > 1 and sum(heights) / tall * self._bands > _BAND_ENTRIES * count:
            self._bands //= 2
        self._per_m = self._bands / tall
        # per band: (min x, min y, max x, max y, the edge as geometry.edges gives it)
        self._edges: list[list[tuple[float, float, float, float, Any, Any]]] = [
            [] for _ in range(self._bands)
        ]
        # per ring and band: the edges as geometry.inside takes them, in the ring's order
        self._sides: list[list[list[tuple[float, float, float, float]]]] = []
        for ring in rings:
            for a, b in geometry.edges(ring):
                box = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
                for k in self._span(box[1], box[3]):
                    self._edges[k].append((*box, a, b))
            sides: list[list[tuple[float, float, float, float]]] = [[] for _ in self._edges]
            for p, q in zip(ring, [*ring[1:], ring[0]], strict=True):
                side = (p[0], p[1], q[0], q[1])
                for k in self._span(min(p[1], q[1]), max(p[1], q[1])):
                    sides[k].append(side)
            self._sides.append(sides)

    def _band(self, y: float) -> int:
        return min(max(int((y - self._south) * self._per_m), 0), self._bands - 1)

    def _span(self, y0: float, y1: float) -> range:
        return range(self._band(y0), self._band(y1) + 1)

    def _near(self, x0: float, y0: float, x1: float, y1: float) -> Iterator[tuple[Any, Any]]:
        """The edges whose box meets the box given, some of them more than once."""
        for k in self._span(y0, y1):
            for west, south, east, north, a, b in self._edges[k]:
                if west <= x1 and east >= x0 and south <= y1 and north >= y0:
                    yield a, b

    def _inside(self, ring: int, x: float, y: float) -> bool:
        """:func:`geometry.inside` of one ring."""
        found = False
        for ax, ay, bx, by in self._sides[ring][self._band(y)]:
            if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
                found = not found
        return found

    def covers(self, p: Sequence[float], radius: float) -> bool:
        x, y = p[0], p[1]
        if self._inside(0, x, y) and not any(
            self._inside(n, x, y) for n in range(1, len(self._sides))
        ):
            return True
        reach = radius + _MARGIN_M
        return radius > 0 and any(
            geometry.distance_to_segment(p, a, b) < radius
            for a, b in self._near(x - reach, y - reach, x + reach, y + reach)
        )

    def overlaps(self, shape: Ring) -> bool:
        x0, y0, x1, y1 = geometry.bounds(shape)
        x0, y0, x1, y1 = x0 - _MARGIN_M, y0 - _MARGIN_M, x1 + _MARGIN_M, y1 + _MARGIN_M
        if any(
            _cross(a, b, c, d)
            for a, b in geometry.edges(shape)
            for c, d in self._near(x0, y0, x1, y1)
        ):
            return True
        # a corner of the outline inside the shape is an end of an edge near it
        return self.covers(geometry.interior_point(shape), 0.0) or any(
            geometry.inside((p[0], p[1]), shape)
            for p in self.outer
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1
        )


@dataclass(frozen=True)
class _Segment:
    kind: str
    a: Sequence[float]
    b: Sequence[float]
    half_m: float

    def covers(self, p: Sequence[float], radius: float) -> bool:
        return geometry.distance_to_segment(p, self.a, self.b) < self.half_m + radius

    def overlaps(self, shape: Ring) -> bool:
        reach = self.half_m - _TOUCH_M
        if geometry.inside((self.a[0], self.a[1]), shape):
            return True
        return any(
            _cross(self.a, self.b, c, d)
            or min(
                geometry.distance_to_segment(c, self.a, self.b),
                geometry.distance_to_segment(d, self.a, self.b),
                geometry.distance_to_segment(self.a, c, d),
                geometry.distance_to_segment(self.b, c, d),
            )
            < reach
            for c, d in geometry.edges(shape)
        )


def _cross(a: Sequence[float], b: Sequence[float], c: Sequence[float], d: Sequence[float]) -> bool:
    """Whether two segments cross properly, by more than a touch."""

    def side(p: Sequence[float], q: Sequence[float], r: Sequence[float]) -> float:
        length = math.dist(p, q)
        if not length:
            return 0.0
        return ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) / length

    s, t, u, v = side(a, b, c), side(a, b, d), side(c, d, a), side(c, d, b)
    return (
        min(s, t) < -_TOUCH_M
        and max(s, t) > _TOUCH_M
        and min(u, v) < -_TOUCH_M
        and max(u, v) > _TOUCH_M
    )


class Footprints:
    def __init__(self) -> None:
        self._grid = geometry.Grid(10.0)
        self._shapes: list[_Area | _Segment] = []

    def copy(self) -> "Footprints":
        other = Footprints()
        for shape in self._shapes:
            other._add(shape)
        return other

    def _add(self, shape: _Area | _Segment) -> None:
        if isinstance(shape, _Area):
            x0, y0, x1, y1 = geometry.bounds(shape.outer)
            reach = _REACH_M
        else:
            x0, y0, x1, y1 = geometry.bounds((shape.a, shape.b))
            reach = _REACH_M + shape.half_m
        self._grid.add(len(self._shapes), (x0 - reach, y0 - reach, x1 + reach, y1 + reach))
        self._shapes.append(shape)

    def area(self, kind: str, outer: Ring, holes: Sequence[Ring] = ()) -> None:
        if len(outer) >= 3:
            self._add(_Area(kind, outer, tuple(h for h in holes if len(h) >= 3)))

    def line(self, kind: str, line: Ring, width_m: float) -> None:
        for a, b in itertools.pairwise(line):
            if math.dist(a, b) > 0:
                self._add(_Segment(kind, a, b, width_m / 2))

    def clear(self, at: Sequence[float], radius: float, ignore: Set[str] = frozenset()) -> bool:
        """Whether a disc of ``radius`` (at most 8 m) at ``at`` is free."""
        return not any(
            self._shapes[n].kind not in ignore and self._shapes[n].covers(at, radius)
            for n in self._grid.at(at)
        )

    def free(self, shape: Ring, ignore: Set[str] = frozenset()) -> bool:
        """Whether a shape of a few metres overlaps nothing."""
        near = {n for p in (*shape, geometry.interior_point(shape)) for n in self._grid.at(p)}
        return not any(
            self._shapes[n].kind not in ignore and self._shapes[n].overlaps(shape) for n in near
        )
