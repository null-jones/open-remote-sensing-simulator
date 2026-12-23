"""Polygons with holes: validation, triangulation, areas and the closed solid extruded from them.

A polygon is an outline and any number of holes, each a ring of ``(x, y)`` points in metres in
either winding order, with or without the first point repeated at the end. Design and limits:
``docs/development/design/extruded-polygons.md``.

All yes-or-no geometric questions (which side of a line, do two edges touch) are answered on
integer coordinates with a step of 0.1 mm, taken from the absolute coordinates, so they are
exact, the same on every platform, and the same for two polygons that share a wall. Vertices,
areas and volumes use the coordinates as given.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orss.errors import OrssError
from orss.scene.spec.common import MAX_CORNERS, MAX_HOLES

__all__ = [
    "MAX_CORNERS",
    "MAX_HOLES",
    "MAX_WIDTH_M",
    "MIN_EDGE_M",
    "ROOF",
    "WALLS",
    "Polygon",
    "PolygonError",
    "Prism",
    "extrude",
    "make_polygon",
    "triangulate",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

MAX_WIDTH_M = 10_000.0
"""Largest east-west or north-south width of an outline (keeps the integer products exact)."""
MIN_EDGE_M = 0.001
"""Least distance between neighbouring points of a ring."""
_STEPS_PER_M = 10_000.0
_MIN_EDGE_STEPS = 10  # MIN_EDGE_M in steps

WALLS, ROOF = 0, 1
"""Material slot of each face of a :class:`Prism` (the underside belongs to the walls)."""


class PolygonError(OrssError):
    """A ring that does not make a solid. ``ring`` is 0 for the outline and ``k + 1`` for hole
    ``k``; ``point`` is the index of the point (or of the edge starting there), or ``None``."""

    code = "polygon_invalid"

    def __init__(self, message: str, ring: int = 0, point: int | None = None) -> None:
        super().__init__(message)
        self.ring, self.point = ring, point


@dataclass(frozen=True, eq=False)
class Polygon:
    """A valid polygon: the outline counter-clockwise, then the holes clockwise.

    Attributes:
        points_m: ``(n, 2)`` all rings one after the other.
        starts: ``(rings + 1,)`` first point of each ring, and ``n``.
        grid: ``(n, 2)`` the points in 0.1 mm steps, relative to the first.
    """

    points_m: FloatArray
    starts: IntArray
    grid: IntArray

    def ring(self, k: int) -> FloatArray:
        return self.points_m[self.starts[k] : self.starts[k + 1]]

    @property
    def rings(self) -> int:
        return len(self.starts) - 1

    def following(self) -> IntArray:
        """The index of the next point round each point's ring."""
        out = np.arange(1, len(self.points_m) + 1)
        out[self.starts[1:] - 1] = self.starts[:-1]
        return out

    @property
    def area_m2(self) -> float:
        """Area of the outline less the holes (shoelace formula), m^2."""
        p = self.points_m - self.points_m[0]
        q = p[self.following()]
        return float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]) / 2.0)

    @property
    def perimeter_m(self) -> float:
        """Length of all rings, m (times the height: the area of the walls)."""
        d = self.points_m[self.following()] - self.points_m
        return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def _cross(ax: IntArray, ay: IntArray, bx: IntArray, by: IntArray) -> IntArray:
    out: IntArray = ax * by - ay * bx
    return out


def _side(a: IntArray, b: IntArray, p: IntArray) -> IntArray:
    """Positive where ``p`` lies left of ``a -> b``, zero on the line; arrays broadcast."""
    return _cross(
        b[..., 0] - a[..., 0], b[..., 1] - a[..., 1], p[..., 0] - a[..., 0], p[..., 1] - a[..., 1]
    )


def _touching(a: IntArray, b: IntArray, c: IntArray, d: IntArray) -> NDArray[np.bool_]:
    """Whether the closed segments ``a b`` and ``c d[i]`` share any point."""
    s1, s2 = _side(a, b, c), _side(a, b, d)
    s3, s4 = _side(c, d, a), _side(c, d, b)
    boxes = np.all(
        (np.minimum(c, d) <= np.maximum(a, b)) & (np.maximum(c, d) >= np.minimum(a, b)), axis=-1
    )
    out: NDArray[np.bool_] = boxes & (np.sign(s1) * np.sign(s2) <= 0)
    out &= np.sign(s3) * np.sign(s4) <= 0
    return out


def _signed_area2(grid: IntArray) -> int:
    p = grid - grid[0]
    q = np.roll(p, -1, axis=0)
    return sum((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).tolist())


def _inside(point: IntArray, ring: IntArray) -> bool:
    """Even-odd rule; the point is not on the ring."""
    a, b = ring, np.roll(ring, -1, axis=0)
    spans = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    left = _side(a, b, point)
    rising = b[:, 1] > a[:, 1]
    return bool(np.count_nonzero(spans & ((left > 0) == rising)) % 2)


def _where(ring: int) -> str:
    return "the outline" if ring == 0 else f"hole {ring - 1}"


def make_polygon(
    outer_m: Sequence[Sequence[float]], holes_m: Sequence[Sequence[Sequence[float]]] = ()
) -> Polygon:
    """Check the rings and put them in the standard winding order.

    A repeat of a ring's first point at its end is dropped. Refused: fewer than three points,
    neighbouring points closer than :data:`MIN_EDGE_M`, edges that cross, touch or fold back
    (within a ring or between rings), a hole outside the outline or inside another hole, and
    the limits above.

    Raises:
        PolygonError: with the ring and point concerned.
    """
    if len(holes_m) > MAX_HOLES:
        raise PolygonError(f"has {len(holes_m)} holes; at most {MAX_HOLES} are allowed", 1)
    rings: list[FloatArray] = []
    grids: list[IntArray] = []
    for k, given in enumerate((outer_m, *holes_m)):
        ring = np.array(given, np.float64).reshape(-1, 2)
        if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
            ring = ring[:-1]
        if len(ring) < 3:
            raise PolygonError(
                f"{_where(k)} needs at least 3 different points; it has {len(ring)}", k
            )
        if not np.isfinite(ring).all():
            raise PolygonError(f"{_where(k)} has a coordinate that is not a finite number", k)
        rings.append(ring)
    total = sum(len(r) for r in rings)
    if total > MAX_CORNERS:
        raise PolygonError(
            f"the outline and holes have {total} points; at most {MAX_CORNERS} are allowed: "
            "simplify the outline or cut it into several objects"
        )
    low, high = rings[0].min(axis=0), rings[0].max(axis=0)
    if float((high - low).max()) > MAX_WIDTH_M:
        raise PolygonError(f"the outline is wider than {MAX_WIDTH_M:g} m")
    origin = np.rint(rings[0][0] * _STEPS_PER_M).astype(np.int64)
    for k, ring in enumerate(rings):
        if (ring < low).any() or (ring > high).any():
            raise PolygonError(f"{_where(k)} reaches outside the outline", k)
        grid = np.rint(ring * _STEPS_PER_M).astype(np.int64) - origin
        step = np.roll(grid, -1, axis=0) - grid
        short = np.flatnonzero(np.sum(step * step, axis=1) < _MIN_EDGE_STEPS**2)
        if short.size:
            i = int(short[0])
            raise PolygonError(
                f"points {i} and {(i + 1) % len(grid)} of {_where(k)} are less than "
                f"{MIN_EDGE_M * 1000:g} mm apart; remove one",
                k,
                i,
            )
        grids.append(grid)
    _check_edges(rings, grids)
    for k in range(1, len(rings)):
        if not _inside(grids[k][0], grids[0]):
            raise PolygonError(f"{_where(k)} lies outside the outline", k)
        for other in range(1, len(rings)):
            if other != k and _inside(grids[k][0], grids[other]):
                raise PolygonError(f"{_where(k)} lies inside {_where(other)}", k)
    for k, grid in enumerate(grids):
        if (_signed_area2(grid) > 0) != (k == 0):
            rings[k], grids[k] = rings[k][::-1], grid[::-1]
    starts = np.cumsum([0] + [len(r) for r in rings]).astype(np.int64)
    return Polygon(np.concatenate(rings), starts, np.concatenate(grids))


def _check_edges(rings: list[FloatArray], grids: list[IntArray]) -> None:
    """No two edges may share a point, except neighbours their common corner."""
    a = np.concatenate(grids)
    b = np.concatenate([np.roll(g, -1, axis=0) for g in grids])
    ring_of = np.repeat(np.arange(len(grids)), [len(g) for g in grids])
    number = np.concatenate([np.arange(len(g)) for g in grids])
    size = np.array([len(g) for g in grids])[ring_of]

    def fail(i: int, j: int, what: str) -> None:
        if ring_of[i] == 0 and ring_of[j] != 0:
            i, j = j, i  # name the hole, which is what there is to move
        k, m = int(ring_of[i]), int(ring_of[j])
        at = rings[k][number[i]]
        other = f"edge {number[j]}" if k == m else f"edge {number[j]} of {_where(m)}"
        if k == m:
            remedy = "a ring may not cross or touch itself: move or remove a corner"
        elif m == 0:
            remedy = (
                "a hole may not cross or touch the outline: move the hole at least 1 mm inside "
                "it, or cut the outline there so that the hole becomes part of it"
            )
        else:
            remedy = "holes may not cross or touch: move them at least 1 mm apart, or make one hole"
        raise PolygonError(
            f"edge {number[i]} of {_where(k)} (from point {number[i]} at east {at[0]:g}, north "
            f"{at[1]:g}) {what} {other}; {remedy}",
            k,
            int(number[i]),
        )

    for i in range(len(a) - 1):
        later = np.arange(i + 1, len(a))
        hit = later[_touching(a[i], b[i], a[later], b[later])]
        for j in hit.tolist():
            gap = int(number[j] - number[i])
            neighbours = ring_of[i] == ring_of[j] and gap in (1, int(size[i]) - 1)
            if not neighbours:
                fail(i, j, "crosses or touches")
            # the corner they share, and the two far ends
            before, corner, after = (a[i], b[i], b[j]) if gap == 1 else (a[j], a[i], b[i])
            if _side(before, corner, after) == 0 and np.dot(before - corner, after - corner) > 0:
                fail(i, j, "folds back along")


def triangulate(polygon: Polygon) -> IntArray:
    """``(n + 2 * holes - 2, 3)`` indices of triangles that fill the polygon, counter-clockwise.

    Ear clipping, after each hole has been joined to the outline by a double edge to the
    nearest point it can see. Every point of every ring is a corner of some triangle (points in
    a straight line are kept), and no other points are added, so walls built on the rings close
    exactly. Deterministic; time grows with the square of the number of points (0.1 s for
    2,000 points of any shape).
    """
    p = polygon.grid
    starts = polygon.starts
    loop: list[int] = list(range(int(starts[1])))
    holes = [list(range(int(starts[k]), int(starts[k + 1]))) for k in range(1, polygon.rings)]
    # easternmost first: nothing can lie between it and the outline that was not joined before
    holes.sort(key=lambda h: (-int(p[h, 0].max()), int(h[0])))
    for number, hole in enumerate(holes):
        loop = _join(p, loop, hole, holes[number:])
    return _clip_ears(p, loop)


def _join(p: IntArray, loop: list[int], hole: list[int], waiting: list[list[int]]) -> list[int]:
    start = max(range(len(hole)), key=lambda i: (int(p[hole[i], 0]), int(p[hole[i], 1]), -i))
    hole = hole[start:] + hole[:start]
    m = p[hole[0]]
    at = np.array(loop)
    corners = p[at]
    delta = corners - m
    order = np.lexsort((np.arange(len(loop)), np.sum(delta * delta, axis=1)))
    edges_a = np.concatenate([at, *(np.array(h) for h in waiting)])
    edges_b = np.concatenate([np.roll(at, -1), *(np.roll(np.array(h), -1) for h in waiting)])
    for position in order.tolist():
        v = p[loop[position]]
        before, after = p[loop[position - 1]], p[loop[(position + 1) % len(loop)]]
        # the bridge must leave both ends into the polygon, not into the solid or the hole
        if not (_in_cone(before, v, after, m) and _in_cone(p[hole[-1]], m, p[hole[1]], v)):
            continue
        ends = (edges_a == loop[position]) | (edges_b == loop[position])
        ends |= (edges_a == hole[0]) | (edges_b == hole[0])
        if _touching(m, v, p[edges_a[~ends]], p[edges_b[~ends]]).any():
            continue
        points = p[edges_a]
        between = (_side(m, v, points) == 0) & (np.sum((points - m) * (points - v), axis=1) < 0)
        if between.any():
            continue
        return [*loop[: position + 1], *hole, hole[0], *loop[position:]]
    raise PolygonError("could not join a hole to the outline")  # pragma: no cover


def _in_cone(before: IntArray, v: IntArray, after: IntArray, to: IntArray) -> bool:
    """Whether ``to`` is seen from corner ``v`` through the side left of the ring."""
    if _side(before, v, after) > 0:
        return bool(_side(v, after, to) > 0 and _side(v, to, before) > 0)
    return not (_side(v, before, to) >= 0 and _side(v, to, after) >= 0)


def _is_ear(
    points: IntArray, ids: IntArray, alive: NDArray[np.bool_], a: int, i: int, c: int
) -> bool:
    """Whether corner ``i``, between ``a`` and ``c``, can be cut off: it turns left and no
    other remaining point lies in or on the triangle."""
    if not _side(points[a], points[i], points[c]) > 0:
        return False
    inside = alive & (ids != ids[a]) & (ids != ids[i]) & (ids != ids[c])
    for u, v in ((a, i), (i, c), (c, a)):
        inside &= _side(points[u], points[v], points) >= 0
    return not inside.any()


def _clip_ears(p: IntArray, loop: list[int]) -> IntArray:
    """Cut ears until a triangle is left. Cutting one changes only its two neighbours' chance
    of being an ear, so only they are looked at again: the number of tests grows with the number
    of points, and each takes time in proportion to it."""
    n = len(loop)
    ids = np.array(loop)
    points = p[ids]
    before = [(i - 1) % n for i in range(n)]
    after = [(i + 1) % n for i in range(n)]
    alive = np.ones(n, bool)
    out: list[tuple[int, int, int]] = []
    waiting = deque(range(n))
    queued = [True] * n
    left, refilled = n, False
    while left > 3:
        if not waiting:
            # no queued corner is an ear: look at all that are left, once
            if refilled:  # pragma: no cover - a valid polygon always has an ear
                raise PolygonError("could not triangulate the polygon")
            refilled = True
            waiting.extend(np.flatnonzero(alive).tolist())
            for k in waiting:
                queued[k] = True
        i = waiting.popleft()
        queued[i] = False
        a, c = before[i], after[i]
        if not alive[i] or not _is_ear(points, ids, alive, a, i, c):
            continue
        out.append((loop[a], loop[i], loop[c]))
        after[a], before[c] = c, a
        alive[i] = False
        left, refilled = left - 1, False
        for k in (c, a):
            if not queued[k]:
                waiting.append(k)
                queued[k] = True
    i = int(np.flatnonzero(alive)[0])
    out.append((loop[before[i]], loop[i], loop[after[i]]))
    return np.array(out, np.int64)


@dataclass(frozen=True, eq=False)
class Prism:
    """A closed solid with flat floor and roof, faces counter-clockwise seen from outside.

    Attributes:
        vertices: ``(2 n, 3)``: the polygon's points at the base, then at the top.
        faces: ``(nf, 3)`` indices: two per wall, then the roof, then the underside.
        face_slot: ``(nf,)`` :data:`WALLS` or :data:`ROOF`.
        uvs_m: ``(nf, 3, 2)`` surface coordinates in metres. Walls: ``u`` is the distance
            along the ring from its first point and ``v`` the height above the base, both
            offset by the outline's first point so that neighbours differ. Roof and
            underside: ``(x, y)``.
    """

    vertices: FloatArray
    faces: IntArray
    face_slot: IntArray
    uvs_m: FloatArray


def extrude(polygon: Polygon, base_m: float, top_m: float) -> Prism:
    """The solid between the heights ``base_m < top_m`` over the polygon.

    Its volume is ``polygon.area_m2 * (top_m - base_m)`` and its walls have the area
    ``polygon.perimeter_m * (top_m - base_m)``.
    """
    if not top_m > base_m:
        raise PolygonError(f"the top ({top_m:g} m) must be above the base ({base_m:g} m)")
    xy = polygon.points_m
    n = len(xy)
    vertices = np.zeros((2 * n, 3))
    vertices[:, :2] = np.tile(xy, (2, 1))
    vertices[:n, 2], vertices[n:, 2] = base_m, top_m
    i, j = np.arange(n), polygon.following()
    walls = np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)])
    length = np.hypot(*(xy[j] - xy[i]).T)
    run = np.concatenate([[0.0], np.cumsum(length)])[:-1]
    u0 = run - np.repeat(run[polygon.starts[:-1]], np.diff(polygon.starts)) + xy[0, 0]
    u1, v0, v1 = u0 + length, np.full(n, xy[0, 1]), np.full(n, xy[0, 1] + top_m - base_m)
    low_a, low_b = np.stack([u0, v0], 1), np.stack([u1, v0], 1)
    high_a, high_b = np.stack([u0, v1], 1), np.stack([u1, v1], 1)
    wall_uv = np.concatenate(
        [np.stack([low_a, low_b, high_b], 1), np.stack([low_a, high_b, high_a], 1)]
    )
    cap = triangulate(polygon)
    under = cap[:, ::-1]
    faces = np.concatenate([walls, cap + n, under])
    slot = np.concatenate(
        [np.full(2 * n, WALLS), np.full(len(cap), ROOF), np.full(len(cap), WALLS)]
    )
    uvs = np.concatenate([wall_uv, xy[cap], xy[under]])
    return Prism(vertices, faces, slot.astype(np.int64), uvs)
