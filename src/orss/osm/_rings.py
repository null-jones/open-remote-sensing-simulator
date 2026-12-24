"""Joining the ways of an area into rings, and rings into polygons with holes.

Nodes at one position are one vertex, and an edge that an even number of ways run along is no
edge (even-odd, as for two inner rings that share a side). The edges of all the ways form a
graph. It is closed if every vertex has an even number of edges. Where more than two edges
meet, neighbours in angle are paired, so the rings touch there and never cross, and a walk that
returns to a vertex is cut into two rings. Which ring is a hole follows from nesting (even-odd),
so it depends on the edges alone, not on the member roles.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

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
    """Work still allowed for the areas of one extract: segment-pair tests (and box and corner
    comparisons), and edges to join, which each take far longer."""

    pairs: int
    edges: int = field(default_factory=lambda: limits.MAX_AREA_EDGES)
    most: int = field(init=False)

    def __post_init__(self) -> None:
        self.most = self.edges

    def join(self, edges: int) -> None:
        self.edges -= edges
        if self.edges < 0:
            whole = self.most == limits.MAX_AREA_EDGES
            limit = "MAX_AREA_EDGES" if whole else "MAX_BOX_AREA_EDGES"
            raise OsmLimitError(
                f"the areas have more than {self.most} edges in all (orss.osm.limits.{limit}); "
                "cut the area into smaller files"
            )

    def spend(self, pairs: int) -> None:
        self.pairs -= pairs
        if self.pairs < 0:
            raise OsmLimitError(
                f"the areas need more work than {limits.MAX_SEGMENT_TESTS} segment pair tests "
                "(orss.osm.limits.MAX_SEGMENT_TESTS); cut the area into smaller files"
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
) -> tuple[list[Polygon], int, list[str]]:
    """Polygons from ``paths`` of ``(vertex keys, member role)``.

    Returns the polygons, the number of rings whose roles disagree with the nesting, and what
    was repaired to make them.

    Raises:
        RingError: the edges are not closed, run along each other, cross, or enclose nothing.
        OsmLimitError: too many vertices, or too much work to check them.
    """
    ends, roles, repairs = _edges(paths, position, budget)
    at: dict[bytes, list[int]] = {}
    for number, (a, b) in enumerate(ends):
        at.setdefault(a, []).append(number)
        at.setdefault(b, []).append(number)
    open_ends = sum(len(edges) % 2 for edges in at.values())
    if open_ends:
        raise RingError(f"the outline is not closed ({open_ends} loose ends)")
    if not ends:
        raise RingError(
            "the outline runs along the same edge twice" if repairs else "there is no outline"
        )
    partner = _pair_edges(ends, at, position)
    rings: list[tuple[list[bytes], set[str]]] = []
    small = 0
    for keys, found in _walk(ends, roles, partner):
        if len(keys) < 3 or abs(ring_area_m2([position[k] for k in keys])) < _MIN_RING_AREA_M2:
            small += 1
        else:
            rings.append((keys, found))
    if not rings:
        raise RingError("a ring encloses no area")
    if len(rings) > limits.MAX_RINGS_PER_AREA:
        raise OsmLimitError(
            f"one area has more than {limits.MAX_RINGS_PER_AREA} rings "
            "(orss.osm.limits.MAX_RINGS_PER_AREA); cut the area into smaller files"
        )
    if max(len(keys) for keys, _ in rings) > limits.MAX_RING_POINTS:
        raise OsmLimitError(
            f"one ring has more than {limits.MAX_RING_POINTS} corners "
            "(orss.osm.limits.MAX_RING_POINTS); cut the area into smaller files"
        )
    if small:
        repairs.append(f"{small} ring(s) enclosing under {_MIN_RING_AREA_M2} m2 were dropped")
    kept = [(a, b) for keys, _ in rings for a, b in zip(keys, (*keys[1:], keys[0]), strict=True)]
    _refuse_crossings(kept, position, budget)
    polygons, wrong = _nest([([position[k] for k in keys], f) for keys, f in rings], budget)
    return polygons, wrong, repairs


def _edges(
    paths: Sequence[tuple[Sequence[bytes], str]],
    position: dict[bytes, Point],
    budget: WorkBudget,
) -> tuple[list[tuple[bytes, bytes]], list[str], list[str]]:
    """The edges of the outline, their members' roles, and what was repaired."""
    vertex: dict[bytes, bytes] = {}  # of each key, the first key at its position
    first_at: dict[Point, bytes] = {}
    found: dict[tuple[bytes, bytes], tuple[int, int, str]] = {}  # times, last path, role
    merged = False
    for number, (keys, role) in enumerate(paths):
        budget.join(len(keys))
        for key in keys:
            if key not in vertex:
                vertex[key] = first_at.setdefault(position[key], key)
                merged = merged or vertex[key] != key
        for one, other in itertools.pairwise(keys):
            a, b = vertex[one], vertex[other]
            if a == b:
                continue
            edge = (a, b) if a < b else (b, a)
            times, last, first_role = found.get(edge, (0, -1, role))
            if last == number:
                raise RingError("the outline runs along the same edge twice")
            found[edge] = times + 1, number, first_role
            if len(found) > limits.MAX_RING_EDGES:
                raise OsmLimitError(
                    f"one area has more than {limits.MAX_RING_EDGES} edges "
                    "(orss.osm.limits.MAX_RING_EDGES); cut the area into smaller files"
                )
    repairs = ["nodes at the same position were joined into one"] if merged else []
    kept = [(edge, role) for edge, (times, _, role) in found.items() if times % 2]
    if len(kept) < len(found) or any(times > 1 for times, _, _ in found.values()):
        repairs.append("edges that several member ways run along were counted even-odd")
    return [edge for edge, _ in kept], [role for _, role in kept], repairs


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
    depth = [0] * len(rings)
    parent = [-1] * len(rings)
    # From west to east, larger first: a container comes before what it holds, and a ring that
    # ends west of this one can hold nothing that follows.
    active = np.empty(0, dtype=np.int64)
    for i in np.lexsort((-np.array(areas), boxes[:, 0])).tolist():
        ring = rings[i][0]
        active = active[boxes[active, 2] >= boxes[i, 0]]
        budget.spend(len(active))
        around = active[
            (boxes[active, 1] <= boxes[i, 1])
            & (boxes[active, 2] >= boxes[i, 2])
            & (boxes[active, 3] >= boxes[i, 3])
        ]
        budget.spend(limits.CORNER_WORK * int(sizes[around].sum()))
        # The middle of an edge is on no other ring, since no edge is shared.
        probe = ((ring[0][0] + ring[1][0]) / 2.0, (ring[0][1] + ring[1][1]) / 2.0)
        containers = [j for j in around.tolist() if point_in_ring(probe, rings[j][0])]
        depth[i] = len(containers)
        if containers:
            parent[i] = min(containers, key=lambda j: areas[j])
        active = np.append(active, i)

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
