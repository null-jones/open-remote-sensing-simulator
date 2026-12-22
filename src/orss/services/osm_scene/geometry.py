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


def interior_point(ring: Sequence[Sequence[float]]) -> Point:
    """A point inside a simple ring: the middle of the widest stretch of one horizontal line."""
    levels = sorted({p[1] for p in ring})
    if len(levels) < 2:
        return centroid(ring)
    k = len(levels) // 2
    y = (levels[k - 1] + levels[k]) / 2
    crossings = sorted(
        ax + (y - ay) * (bx - ax) / (by - ay)
        for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True)
        if (ay > y) != (by > y)
    )
    pairs = zip(crossings[::2], crossings[1::2], strict=False)
    x0, x1 = max(pairs, key=lambda p: p[1] - p[0], default=(centroid(ring)[0],) * 2)
    return ((x0 + x1) / 2, y)


def shrink_ring(ring: Sequence[Sequence[float]], by_m: float) -> list[list[float]]:
    """A ring moved ``by_m`` inwards (mitred, mitres at most 2x)."""
    area2 = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, [*ring[1:], ring[0]], strict=True))
    inward = 1.0 if area2 > 0 else -1.0  # the left of an anticlockwise ring is inside
    normals = []
    for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True):
        length = math.hypot(bx - ax, by - ay)
        normals.append((-(by - ay) / length * inward, (bx - ax) / length * inward))
    out = []
    for i, (x, y) in enumerate(ring):
        nx = (normals[i - 1][0] + normals[i][0]) / 2
        ny = (normals[i - 1][1] + normals[i][1]) / 2
        square = max(nx * nx + ny * ny, 0.25)
        out.append([mm(x + by_m * nx / square), mm(y + by_m * ny / square)])
    return out


def bounds(points: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


class Grid:
    """Items by their boxes on a coarse grid, to find those at a point."""

    def __init__(self, cell_m: float = 50.0) -> None:
        self._cell = cell_m
        self._cells: dict[tuple[int, int], list[int]] = {}
        self._wide: list[int] = []  # too large to enter cell by cell

    def add(self, item: int, box: tuple[float, float, float, float]) -> None:
        c = self._cell
        if (box[2] - box[0]) * (box[3] - box[1]) > 400 * c * c:
            self._wide.append(item)
            return
        for i in range(math.floor(box[0] / c), math.floor(box[2] / c) + 1):
            for j in range(math.floor(box[1] / c), math.floor(box[3] / c) + 1):
                self._cells.setdefault((i, j), []).append(item)

    def at(self, point: Sequence[float]) -> list[int]:
        key = (math.floor(point[0] / self._cell), math.floor(point[1] / self._cell))
        return [*self._wide, *self._cells.get(key, [])]
