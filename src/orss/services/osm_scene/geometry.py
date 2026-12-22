"""Small plane geometry for the builder: metres, x east, y north."""

import itertools
import math
from collections.abc import Iterator, Sequence, Set

Point = tuple[float, float]


def mm(value: float) -> float:
    return round(float(value), 3) + 0.0


def clean_ring(ring: Sequence[Point]) -> list[list[float]]:
    """To the millimetre, without repeated neighbours or a repeated first point at the end."""
    out: list[list[float]] = []
    for x, y in ring:
        point = [mm(x), mm(y)]
        if not out or math.dist(out[-1], point) >= 0.001:
            out.append(point)
    while len(out) > 1 and math.dist(out[0], out[-1]) < 0.001:
        out.pop()
    return out


def clean_line(line: Sequence[Sequence[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for x, y in line:
        point = [mm(x), mm(y)]
        if not out or out[-1] != point:
            out.append(point)
    return out


def offset_line(line: Sequence[Sequence[float]], offset_m: float) -> list[list[float]]:
    """``line`` moved ``offset_m`` to the left of its direction (mitred, mitres at most 2x)."""
    points = clean_line(line)
    if len(points) < 2:
        return points
    normals = []
    for (ax, ay), (bx, by) in itertools.pairwise(points):
        length = math.hypot(bx - ax, by - ay)
        normals.append((-(by - ay) / length, (bx - ax) / length))
    out = []
    for i, (x, y) in enumerate(points):
        near = normals[max(i - 1, 0) : i + 1]
        nx, ny = sum(n[0] for n in near) / len(near), sum(n[1] for n in near) / len(near)
        square = max(nx * nx + ny * ny, 0.25)
        out.append([mm(x + offset_m * nx / square), mm(y + offset_m * ny / square)])
    return out


def ring_area(ring: Sequence[Sequence[float]]) -> float:
    return (
        abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, [*ring[1:], ring[0]], strict=True)))
        / 2
    )


def inside(point: Point, ring: Sequence[Sequence[float]]) -> bool:
    x, y = point
    found = False
    for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            found = not found
    return found


def centroid(ring: Sequence[Sequence[float]]) -> Point:
    return (sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring))


def edges(ring: Sequence[Sequence[float]]) -> Iterator[tuple[Point, Point]]:
    """The edges, each with its ends in one order, so that two rings' shared edge is equal."""
    for a, b in zip(ring, [*ring[1:], ring[0]], strict=True):
        first, second = (a[0], a[1]), (b[0], b[1])
        yield (first, second) if first <= second else (second, first)


def distance_to_segment(point: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = 0.0
    if length:
        t = min(max(((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length, 0.0), 1.0)
    return math.dist(point, (a[0] + t * dx, a[1] + t * dy))


def simplify(
    points: Sequence[Sequence[float]], keep: Set[tuple[float, float]], tolerance_m: float
) -> list[list[float]]:
    """Douglas-Peucker on each stretch between the points in ``keep`` (and the two ends), so
    that a corner two shapes share stays in both and their common side stays common."""
    out = [list(points[0])]
    start = 0
    for end in range(1, len(points)):
        if end == len(points) - 1 or (points[end][0], points[end][1]) in keep:
            out += _stretch(points[start : end + 1], tolerance_m)[1:]
            start = end
    return out


def _stretch(points: Sequence[Sequence[float]], tolerance_m: float) -> list[list[float]]:
    kept = {0, len(points) - 1}
    todo = [(0, len(points) - 1)]
    while todo:
        first, last = todo.pop()
        if last - first < 2:
            continue
        a, b = points[first], points[last]
        far = max(range(first + 1, last), key=lambda i: distance_to_segment(points[i], a, b))
        if distance_to_segment(points[far], a, b) > tolerance_m:
            kept.add(far)
            todo += [(first, far), (far, last)]
    return [list(points[i]) for i in sorted(kept)]
