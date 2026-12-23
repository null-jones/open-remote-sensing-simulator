"""What is drawn on the ground and takes up room, for parking and planting alike.

Buildings, water at its drawn width, roads, paths and pavements at theirs (a car park's aisles
apart), hedges at theirs, and cars once placed. Areas are outlines with holes; lines are what the
ground's masks paint: every point within half the width of a segment.
"""

import itertools
import math
from collections.abc import Sequence, Set
from dataclasses import dataclass

from orss.services.osm_scene import geometry

_REACH_M = 8.0
"""Longest reach of a query beyond a footprint's box: a car, or a wide clearance."""
_TOUCH_M = 0.03
"""Footprints closer than this to a shape's edge count as touching it, not overlapping."""
HEDGE_RAGGED_M = 0.1
"""A hedge's edge reaches this much beyond its mapped width."""

Ring = Sequence[Sequence[float]]


@dataclass(frozen=True)
class _Area:
    kind: str
    outer: Ring
    holes: tuple[Ring, ...]

    def covers(self, p: Sequence[float], radius: float) -> bool:
        if geometry.inside((p[0], p[1]), self.outer) and not any(
            geometry.inside((p[0], p[1]), h) for h in self.holes
        ):
            return True
        return radius > 0 and any(
            geometry.distance_to_segment(p, a, b) < radius
            for ring in (self.outer, *self.holes)
            for a, b in geometry.edges(ring)
        )

    def overlaps(self, shape: Ring) -> bool:
        rings = (self.outer, *self.holes)
        if any(
            _cross(a, b, c, d)
            for a, b in geometry.edges(shape)
            for ring in rings
            for c, d in geometry.edges(ring)
        ):
            return True
        return self.covers(geometry.interior_point(shape), 0.0) or any(
            geometry.inside((p[0], p[1]), shape) for p in self.outer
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
