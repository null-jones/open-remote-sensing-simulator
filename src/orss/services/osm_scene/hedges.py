"""Hedges as solid, clipped volumes of leaves.

A hedge line (``barrier=hedge``) is a strip of the mapped width, or 0.8 m, and the mapped or a
typical height, cut into pieces of a few metres whose tops and widths differ a little. A hedge
mapped as an area is that outline. Hedges stop where something else stands.
"""

import itertools
import math
from collections.abc import Callable, Sequence

from orss.scene.polygon import PolygonError, make_polygon
from orss.services.osm_scene import geometry

WIDTH_M = 0.8
HEIGHT_M = 1.2
PIECE_M = 4.0
_STEP_M = 0.4
_SHARPEST = -0.3


def runs(
    line: Sequence[geometry.Point], free: Callable[[geometry.Point], bool]
) -> list[list[geometry.Point]]:
    """The parts of a line whose places are all free, broken too where it turns back sharply."""
    out: list[list[geometry.Point]] = []
    run: list[geometry.Point] = []

    def close() -> None:
        if len(run) >= 2 and sum(math.dist(a, b) for a, b in itertools.pairwise(run)) >= 0.5:
            out.append(list(run))
        run.clear()

    for a, b in itertools.pairwise(line):
        length = math.dist(a, b)
        if length < 1e-3:
            continue
        if len(run) >= 2 and _turn(run[-2], run[-1], b) < _SHARPEST:
            corner = run[-1]
            close()
            run.append(corner)
        count = max(1, math.ceil(length / _STEP_M))
        for k in range(count + 1):
            t = k / count
            at = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if not free(at):
                close()
            elif not run or math.dist(run[-1], at) > 1e-3:
                if len(run) >= 2 and _turn(run[-2], run[-1], at) > 1 - 1e-9:
                    run[-1] = at  # the same straight line
                else:
                    run.append(at)
    close()
    return out


def _turn(a: geometry.Point, b: geometry.Point, c: geometry.Point) -> float:
    """The cosine of the change of direction at ``b``."""
    u, v = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
    size = math.hypot(*u) * math.hypot(*v)
    return (u[0] * v[0] + u[1] * v[1]) / size if size else 1.0


def pieces(run: Sequence[geometry.Point]) -> list[list[geometry.Point]]:
    """A run cut into lines of at most :data:`PIECE_M`, which abut."""
    out, current, used = [], [run[0]], 0.0
    for a, b in itertools.pairwise(run):
        length, start = math.dist(a, b), 0.0
        while used + length - start > PIECE_M + 1e-6:
            start += PIECE_M - used
            t = start / length
            at = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            out.append([*current, at])
            current, used = [at], 0.0
        used += length - start
        if math.dist(current[-1], b) > 1e-3:
            current.append(b)
    if len(current) >= 2:
        out.append(current)
    return out


def outline(line: Sequence[geometry.Point], width_m: float) -> list[geometry.Point] | None:
    """The strip of a line with mitred corners, ``None`` where that is not a polygon."""
    normals = []
    for a, b in itertools.pairwise(line):
        length = math.dist(a, b)
        normals.append((-(b[1] - a[1]) / length, (b[0] - a[0]) / length))
    offsets = [normals[0]]
    for p, q in itertools.pairwise(normals):
        scale = 1 / max(1 + p[0] * q[0] + p[1] * q[1], 0.5)
        offsets.append(((p[0] + q[0]) * scale, (p[1] + q[1]) * scale))
    offsets.append(normals[-1])
    half = width_m / 2
    sides = [
        [
            (geometry.mm(x + side * nx * half), geometry.mm(y + side * ny * half))
            for (x, y), (nx, ny) in zip(line, offsets, strict=True)
        ]
        for side in (-1.0, 1.0)
    ]
    ring = [*sides[0], *reversed(sides[1])]
    try:
        make_polygon(ring, [])
    except PolygonError:
        return None
    return ring
