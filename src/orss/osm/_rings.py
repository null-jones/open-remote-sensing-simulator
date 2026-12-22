"""Joining the ways of an area into rings, and rings into polygons with holes.

The edges of all the ways form a graph. It is closed if every vertex has an even number of
edges. Where more than two edges meet, neighbours in angle are paired, so the rings touch there
and never cross, and a walk that returns to a vertex is cut into two rings. Which ring is a
hole follows from nesting (even-odd), so it depends on the edges alone, not on the member roles.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from orss.errors import OsmLimitError
from orss.osm import limits

__all__ = [
    "Point",
    "Polygon",
    "RingError",
    "WorkBudget",
    "assemble",
    "point_in_ring",
    "ring_area_m2",
]

type Point = tuple[float, float]
"""``(x_m, y_m)`` in the local frame."""

_ON_LINE_M = 1e-6
"""A point this near a line is on it. OSM positions are stored to about 1 cm."""


_MIN_RING_AREA_M2 = 0.01
"""A smaller ring is a line as far as positions of about 1 cm can tell."""


class RingError(Exception):
    """The ways do not make rings; the message says why. Internal: the feature is reported."""


@dataclass(frozen=True, slots=True)
class Polygon:
    """An outer ring, anticlockwise, and its holes, clockwise. The first point is not repeated."""

    outer: tuple[Point, ...]
    holes: tuple[tuple[Point, ...], ...] = ()

    @property
    def area_m2(self) -> float:
        """Shoelace area of the outer ring less that of the holes."""
        return ring_area_m2(self.outer) + sum(map(ring_area_m2, self.holes))


@dataclass(slots=True)
class WorkBudget:
    """Segment pairs still allowed to be tested for crossing, over one extract."""

    pairs: int

    def spend(self, pairs: int) -> None:
        self.pairs -= pairs
        if self.pairs < 0:
            raise OsmLimitError(
                f"the areas need more than {limits.MAX_SEGMENT_TESTS} segment pairs to be "
                "checked (orss.osm.limits.MAX_SEGMENT_TESTS); cut the area into smaller files"
            )


def ring_area_m2(ring: Sequence[Point]) -> float:
    """Signed shoelace area: positive anticlockwise."""
    x0, y0 = ring[0]
    total = 0.0
    for (x1, y1), (x2, y2) in itertools.pairwise(ring[1:]):
        total += (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    return total / 2.0


def assemble(
    paths: Sequence[tuple[Sequence[bytes], str]],
    position: dict[bytes, Point],
    budget: WorkBudget,
) -> tuple[list[Polygon], int]:
    """Polygons from ``paths`` of ``(vertex keys, member role)``.

    Returns the polygons and the number of rings whose roles disagree with the nesting.

    Raises:
        RingError: the edges are not closed, run along each other, cross, or enclose nothing.
        OsmLimitError: too many vertices, or too much work to check them.
    """
    ends: list[tuple[bytes, bytes]] = []
    roles: list[str] = []
    seen: set[tuple[bytes, bytes]] = set()
    at: dict[bytes, list[int]] = {}
    for keys, role in paths:
        for a, b in itertools.pairwise(keys):
            if a == b or position[a] == position[b]:
                if a != b:
                    raise RingError("two different nodes of a ring are at the same position")
                continue
            edge = (a, b) if a < b else (b, a)
            if edge in seen:
                raise RingError("the outline runs along the same edge twice")
            seen.add(edge)
            if len(ends) >= limits.MAX_RING_EDGES:
                raise OsmLimitError(
                    f"one area has more than {limits.MAX_RING_EDGES} edges "
                    "(orss.osm.limits.MAX_RING_EDGES); cut the area into smaller files"
                )
            at.setdefault(a, []).append(len(ends))
            at.setdefault(b, []).append(len(ends))
            ends.append((a, b))
            roles.append(role)
    open_ends = sum(len(edges) % 2 for edges in at.values())
    if open_ends:
        raise RingError(f"the outline is not closed ({open_ends} loose ends)")
    if not ends:
        raise RingError("there is no outline")
    partner = _pair_edges(ends, at, position)
    rings = _walk(ends, roles, partner)
    for keys, _ in rings:
        if len(keys) < 3 or abs(ring_area_m2([position[k] for k in keys])) < _MIN_RING_AREA_M2:
            raise RingError("a ring encloses no area")
    _refuse_crossings(ends, position, budget)
    return _nest([([position[k] for k in keys], found) for keys, found in rings], budget)


def _pair_edges(
    ends: list[tuple[bytes, bytes]], at: dict[bytes, list[int]], position: dict[bytes, Point]
) -> dict[tuple[bytes, int], int]:
    partner: dict[tuple[bytes, int], int] = {}
    for vertex, edges in at.items():
        if len(edges) > 2:
            x, y = position[vertex]

            def angle(edge: int, vertex: bytes = vertex, x: float = x, y: float = y) -> float:
                a, b = ends[edge]
                other = position[b if a == vertex else a]
                return math.atan2(other[1] - y, other[0] - x)

            edges = sorted(edges, key=angle)
        for first, second in zip(edges[::2], edges[1::2], strict=True):
            partner[vertex, first] = second
            partner[vertex, second] = first
    return partner


def _walk(
    ends: list[tuple[bytes, bytes]], roles: list[str], partner: dict[tuple[bytes, int], int]
) -> list[tuple[list[bytes], set[str]]]:
    """Closed walks through the paired edges, cut where they return to a vertex."""
    used = [False] * len(ends)
    rings: list[tuple[list[bytes], set[str]]] = []
    for start, (vertex, _) in enumerate(ends):
        if used[start]:
            continue
        keys: list[bytes] = []
        taken: list[str] = []  # the role of the edge that leaves keys[i]
        place: dict[bytes, int] = {}
        edge = start
        while not used[edge]:
            used[edge] = True
            if vertex in place:
                first = place[vertex]
                rings.append((keys[first:], set(taken[first:])))
                for key in keys[first:]:
                    del place[key]
                del keys[first:], taken[first:]
            place[vertex] = len(keys)
            keys.append(vertex)
            taken.append(roles[edge])
            a, b = ends[edge]
            vertex = b if a == vertex else a
            edge = partner[vertex, edge]
        # The walk is back at its start, which is keys[0]; what is left is the last ring.
        rings.append((keys, set(taken)))
    return rings


def _refuse_crossings(
    ends: list[tuple[bytes, bytes]], position: dict[bytes, Point], budget: WorkBudget
) -> None:
    """Refuse two edges that cross, overlap along a length, or touch where they share no node
    (the end of one inside the other). Edges are sorted by their west end, and each is compared
    with those that start before it ends."""
    p = np.array([position[a] for a, _ in ends])
    q = np.array([position[b] for _, b in ends])
    order = np.argsort(np.minimum(p[:, 0], q[:, 0]), kind="stable")
    p, q = p[order], q[order]
    low, high = np.minimum(p, q), np.maximum(p, q)
    stops = np.searchsorted(low[:, 0], high[:, 0], side="right")
    step = q - p
    length = np.hypot(step[:, 0], step[:, 1])
    for i in range(len(ends) - 1):
        stop = int(stops[i])
        if stop <= i + 1:
            continue
        budget.spend(stop - i - 1)
        near = (
            i
            + 1
            + np.flatnonzero(
                (low[i + 1 : stop, 1] <= high[i, 1]) & (high[i + 1 : stop, 1] >= low[i, 1])
            )
        )
        if not near.size:
            continue
        # Signed distances of each end from the other edge's line.
        d1 = _side(p[near] - p[i], step[i]) / length[i]
        d2 = _side(q[near] - p[i], step[i]) / length[i]
        d3 = _side(p[i] - p[near], step[near]) / length[near]
        d4 = _side(q[i] - p[near], step[near]) / length[near]
        cross = _apart(d1, d2) & _apart(d3, d4)
        if cross.any():
            raise RingError("the outline crosses itself")
        unit = step[i] / length[i]
        units = step[near] / length[near, None]
        touching = (
            _inside(d1, (p[near] - p[i]) @ unit, length[i])
            | _inside(d2, (q[near] - p[i]) @ unit, length[i])
            | _inside(d3, ((p[i] - p[near]) * units).sum(axis=1), length[near])
            | _inside(d4, ((q[i] - p[near]) * units).sum(axis=1), length[near])
        )
        flat = (np.abs(d1) <= _ON_LINE_M) & (np.abs(d2) <= _ON_LINE_M)
        if flat.any():
            a = (p[near[flat]] - p[i]) @ unit
            b = (q[near[flat]] - p[i]) @ unit
            overlap = np.minimum(np.maximum(a, b), length[i]) - np.maximum(np.minimum(a, b), 0.0)
            if (overlap > _ON_LINE_M).any():
                raise RingError("the outline runs along the same edge twice")
        if touching.any():
            raise RingError("the outline touches itself where there is no shared node")


def _inside(distance: np.ndarray, along: np.ndarray, length: np.ndarray) -> np.ndarray:
    """On a segment's line and strictly between its ends."""
    result: np.ndarray = (
        (np.abs(distance) <= _ON_LINE_M) & (along > _ON_LINE_M) & (along < length - _ON_LINE_M)
    )
    return result


def _side(point: np.ndarray, step: np.ndarray) -> np.ndarray:
    result: np.ndarray = step[..., 0] * point[..., 1] - step[..., 1] * point[..., 0]
    return result


def _apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One clearly on each side."""
    result: np.ndarray = ((a > _ON_LINE_M) & (b < -_ON_LINE_M)) | (
        (a < -_ON_LINE_M) & (b > _ON_LINE_M)
    )
    return result


def point_in_ring(point: Point, ring: Sequence[Point]) -> bool:
    """Even-odd rule with a ray towards +x. A point on the boundary may give either answer."""
    x, y = point
    inside = False
    x1, y1 = ring[-1]
    for x2, y2 in ring:
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _nest(
    rings: list[tuple[list[Point], set[str]]], budget: WorkBudget
) -> tuple[list[Polygon], int]:
    boxes = np.array(
        [
            (min(x for x, _ in r), min(y for _, y in r), max(x for x, _ in r), max(y for _, y in r))
            for r, _ in rings
        ]
    )
    areas = [abs(ring_area_m2(r)) for r, _ in rings]
    sizes = np.array([len(r) for r, _ in rings])
    depth: list[int] = []
    parent: list[int] = []
    for i, (ring, _) in enumerate(rings):
        # The middle of an edge is on no other ring, since no edge is shared.
        probe = ((ring[0][0] + ring[1][0]) / 2.0, (ring[0][1] + ring[1][1]) / 2.0)
        outside = np.flatnonzero(
            np.all(boxes[:, :2] <= boxes[i, :2], axis=1)
            & np.all(boxes[:, 2:] >= boxes[i, 2:], axis=1)
        )
        budget.spend(int(sizes[outside].sum()))
        containers = [int(j) for j in outside if j != i and point_in_ring(probe, rings[j][0])]
        depth.append(len(containers))
        parent.append(min(containers, key=lambda j: areas[j]) if containers else -1)

    def turned(ring: list[Point], *, anticlockwise: bool) -> tuple[Point, ...]:
        keep = (ring_area_m2(ring) > 0.0) == anticlockwise
        return tuple(ring if keep else ring[::-1])

    holes: dict[int, list[tuple[Point, ...]]] = {}
    wrong = 0
    for i, (ring, roles) in enumerate(rings):
        is_hole = depth[i] % 2 == 1
        wrong += ("outer" if is_hole else "inner") in roles
        if is_hole:
            holes.setdefault(parent[i], []).append(turned(ring, anticlockwise=False))
    polygons = [
        Polygon(turned(ring, anticlockwise=True), tuple(holes.get(i, ())))
        for i, (ring, _) in enumerate(rings)
        if depth[i] % 2 == 0
    ]
    return polygons, wrong
