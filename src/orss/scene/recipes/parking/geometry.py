"""Plane geometry for car park sites: polygons as tuples of ``(x, y)`` in metres."""

import math
from collections.abc import Sequence

Point = tuple[float, float]
Polygon = tuple[Point, ...]

TOUCH_M = 0.005
"""Shapes that overlap by less than this only touch: coordinates are rounded to 1 mm."""


def add(p: Point, direction: Point, distance: float) -> Point:
    return (p[0] + direction[0] * distance, p[1] + direction[1] * distance)


def unit(a: Point, b: Point) -> Point:
    """The direction from ``a`` to ``b``."""
    length = math.dist(a, b)
    return ((b[0] - a[0]) / length, (b[1] - a[1]) / length)


def left_of(direction: Point) -> Point:
    return (-direction[1], direction[0])


def rectangle(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    """Counter-clockwise from ``(x0, y0)``."""
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def simplified(polygon: Polygon, within_m: float = 0.002) -> Polygon:
    """``polygon`` without points that repeat the one before (which has no direction)."""
    out: list[Point] = []
    for p in polygon:
        if not out or math.dist(p, out[-1]) > within_m:
            out.append(p)
    while len(out) > 3 and math.dist(out[0], out[-1]) <= within_m:
        out.pop()
    return tuple(out)


def segment_box(a: Point, b: Point, width: float) -> Polygon:
    """The rectangle of ``width`` along ``a`` to ``b``."""
    side = left_of(unit(a, b))
    return (
        add(a, side, -width / 2),
        add(b, side, -width / 2),
        add(b, side, width / 2),
        add(a, side, width / 2),
    )


def centre(polygon: Polygon) -> Point:
    n = len(polygon)
    return (sum(p[0] for p in polygon) / n, sum(p[1] for p in polygon) / n)


def bounds(points: Sequence[Point]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def shrunk(polygon: Polygon, by: float) -> Polygon:
    """Every vertex ``by`` metres nearer the centre (at most half way)."""
    cx, cy = centre(polygon)
    return tuple(
        (x + (cx - x) * f, y + (cy - y) * f)
        for x, y in polygon
        for f in (min(0.5, by / max(math.hypot(cx - x, cy - y), 1e-9)),)
    )


def overlaps(a: Polygon, b: Polygon, touch_m: float = TOUCH_M) -> bool:
    """Whether two convex polygons share more than ``touch_m`` of depth (separating axes)."""
    for polygon in (a, b):
        for i, p in enumerate(polygon):
            q = polygon[(i + 1) % len(polygon)]
            length = math.dist(p, q)
            if length == 0:
                continue
            nx, ny = (q[1] - p[1]) / length, (p[0] - q[0]) / length
            of_a = [x * nx + y * ny for x, y in a]
            of_b = [x * nx + y * ny for x, y in b]
            if min(max(of_a), max(of_b)) - max(min(of_a), min(of_b)) <= touch_m:
                return False
    return True


def contains_point(polygon: Polygon, p: Point) -> bool:
    """Even-odd rule; a point on the edge may go either way."""
    inside = False
    x, y = p
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _crosses(p: Point, q: Point, r: Point, s: Point) -> bool:
    """Whether the open segments cross."""

    def turn(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    return turn(p, q, r) * turn(p, q, s) < 0 and turn(r, s, p) * turn(r, s, q) < 0


def within(inner: Polygon, outer: Polygon, touch_m: float = TOUCH_M) -> bool:
    """Whether ``inner`` (convex) lies inside ``outer`` (any simple polygon), up to
    ``touch_m``."""
    small = shrunk(inner, 2 * touch_m)
    if not all(contains_point(outer, p) for p in small):
        return False
    x0, y0, x1, y1 = bounds(small)
    n = len(small)
    for j, q in enumerate(outer):
        r = outer[j - 1]
        apart = (q[0] < x0 and r[0] < x0) or (q[0] > x1 and r[0] > x1)
        if apart or (q[1] < y0 and r[1] < y0) or (q[1] > y1 and r[1] > y1):
            continue  # an edge wholly beside the shape
        if any(_crosses(small[i - 1], small[i], r, q) for i in range(n)):
            return False
    return True


PLACED_M = 0.002
"""What may be shared when placing: less than ``TOUCH_M``, so that rounding the finished site to
1 mm cannot make an overlap."""


class Occupied:
    """Convex polygons already placed, found through a coarse grid."""

    def __init__(self, touch_m: float = TOUCH_M, cell_m: float = 8.0) -> None:
        self._touch = touch_m
        self._cell = cell_m
        self._grid: dict[tuple[int, int], list[tuple[float, float, float, float, Polygon]]] = {}

    def _cells(self, box: tuple[float, float, float, float]) -> list[tuple[int, int]]:
        x0, y0, x1, y1 = box
        c = self._cell
        return [
            (i, j)
            for i in range(math.floor(x0 / c), math.floor(x1 / c) + 1)
            for j in range(math.floor(y0 / c), math.floor(y1 / c) + 1)
        ]

    def add(self, polygon: Polygon) -> None:
        box = bounds(polygon)
        for cell in self._cells(box):
            self._grid.setdefault(cell, []).append((*box, polygon))

    def hits(self, polygon: Polygon) -> bool:
        x0, y0, x1, y1 = box = bounds(polygon)
        return any(
            x0 < b1 and a0 < x1 and y0 < d1 and c0 < y1 and overlaps(polygon, other, self._touch)
            for cell in self._cells(box)
            for a0, c0, b1, d1, other in self._grid.get(cell, ())
        )
