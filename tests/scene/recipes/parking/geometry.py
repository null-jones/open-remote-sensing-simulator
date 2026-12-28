"""Plane geometry for the checks, written for them: none of the package's own tests of overlap
or of being inside, so that a fault there does not hide itself."""

import math
from collections.abc import Sequence

Point = tuple[float, float]


def area(polygon: Sequence[Point]) -> float:
    """Signed, positive anticlockwise."""
    return (
        sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(polygon, (*polygon[1:], polygon[0]),
                                                      strict=True)) / 2
    )  # fmt: skip


def inside(polygon: Sequence[Point], p: Point) -> bool:
    """By the angle the outline turns round the point (the winding number)."""
    turned = 0.0
    for a, b in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        u, v = (a[0] - p[0], a[1] - p[1]), (b[0] - p[0], b[1] - p[1])
        turned += math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])
    return abs(turned) > math.pi


def shared_area(a: Sequence[Point], b: Sequence[Point]) -> float:
    """The area two convex polygons share, by clipping ``a`` with each side of ``b``."""
    for k in (0, 1):  # apart along an axis: nothing is shared, and most pairs are
        if max(p[k] for p in a) <= min(p[k] for p in b) or max(p[k] for p in b) <= min(
            p[k] for p in a
        ):
            return 0.0
    out = list(a)
    clip = list(b) if area(b) > 0 else list(b)[::-1]
    for p, q in zip(clip, (*clip[1:], clip[0]), strict=True):
        if not out:
            return 0.0
        side = [(q[0] - p[0]) * (v[1] - p[1]) - (q[1] - p[1]) * (v[0] - p[0]) for v in out]
        kept: list[Point] = []
        for i, v in enumerate(out):
            j = (i + 1) % len(out)
            if side[i] >= 0:
                kept.append(v)
            if side[i] * side[j] < 0:
                t = side[i] / (side[i] - side[j])
                kept.append((v[0] + t * (out[j][0] - v[0]), v[1] + t * (out[j][1] - v[1])))
        out = kept
    return abs(area(out)) if len(out) > 2 else 0.0


def along(a: Point, b: Point) -> Point:
    length = math.dist(a, b)
    return ((b[0] - a[0]) / length, (b[1] - a[1]) / length)


def box(a: Point, b: Point, width: float) -> list[Point]:
    """The rectangle of ``width`` along ``a`` to ``b``, anticlockwise."""
    t = along(a, b)
    n = (-t[1] * width / 2, t[0] * width / 2)
    return [(a[0] - n[0], a[1] - n[1]), (b[0] - n[0], b[1] - n[1]),
            (b[0] + n[0], b[1] + n[1]), (a[0] + n[0], a[1] + n[1])]  # fmt: skip


def points_of(polygon: Sequence[Point], step_m: float = 0.5) -> list[Point]:
    """Points along the outline of a polygon, about ``step_m`` apart."""
    out = []
    for p, q in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        n = max(1, int(math.dist(p, q) / step_m))
        out += [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n) for i in range(n)]
    return out
