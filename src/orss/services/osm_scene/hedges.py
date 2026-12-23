"""Hedges as solid, clipped volumes of leaves.

A hedge line (``barrier=hedge``) is a strip of the mapped width, or 0.8 m, and the mapped or a
typical height, with ragged sides, cut into short pieces whose tops rise and fall slowly. A hedge
mapped as an area is that outline. Hedges stop where something else is drawn.
"""

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np

from orss.osm.features import Barrier
from orss.scene.polygon import PolygonError, make_polygon
from orss.services.osm_scene import geometry
from orss.services.osm_scene.footprints import HEDGE_RAGGED_M

WIDTH_M = 0.8
HEIGHT_M = 1.2
PIECE_M = 2.0
_WIDTHS_M = (0.2, 5.0)
_HEIGHTS_M = (0.3, 8.0)
"""Mapped sizes outside these are taken for mistakes, and assumed."""
_KNOT_M = 0.5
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


def width_of(barrier: Barrier) -> tuple[float, bool]:
    """``(width_m, assumed)``."""
    w = barrier.width_m
    if w is None or not _WIDTHS_M[0] <= w <= _WIDTHS_M[1]:
        return WIDTH_M, True
    return w, False


def height_of(barrier: Barrier) -> tuple[float, bool]:
    """``(height_m, assumed)``."""
    h = barrier.height_m
    if h is None or not _HEIGHTS_M[0] <= h <= _HEIGHTS_M[1]:
        return HEIGHT_M, True
    return h, False


def length(line: Sequence[geometry.Point]) -> float:
    return sum(math.dist(a, b) for a, b in itertools.pairwise(line))


def volumes(
    run: Sequence[geometry.Point], width_m: float, height_m: float, rng: np.random.Generator
) -> list[tuple[list[geometry.Point], float]]:
    """``(outline, top)`` of the pieces of a run, which abut. The sides are ragged by up to
    :data:`~orss.services.osm_scene.footprints.HEDGE_RAGGED_M`, the height varies by about a
    tenth over some metres."""
    knots = np.arange(0.0, length(run) + 2 * _KNOT_M, _KNOT_M)
    left = rng.uniform(-HEDGE_RAGGED_M, HEDGE_RAGGED_M, len(knots))
    right = rng.uniform(-HEDGE_RAGGED_M, HEDGE_RAGGED_M, len(knots))
    first, second = rng.uniform(0.0, 2 * math.pi, 2)
    out = []
    used = 0.0
    for piece in pieces(run):
        dense, at_m = [piece[0]], [used]
        for a, b in itertools.pairwise(piece):
            span = math.dist(a, b)
            count = max(1, math.ceil(span / _KNOT_M))
            for k in range(1, count + 1):
                t = k / count
                dense.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
                at_m.append(used + span * t)
            used += span
        middle = (at_m[0] + at_m[-1]) / 2
        top = height_m * (
            1
            + 0.07 * math.sin(2 * math.pi * middle / 11.0 + first)
            + 0.04 * math.sin(2 * math.pi * middle / 4.3 + second)
        )
        sides = [width_m / 2 + np.interp(at_m, knots, side) for side in (left, right)]
        ring = outline(dense, list(sides[0]), list(sides[1]))
        if ring is not None:
            out.append((ring, top))
    return out


def pieces(run: Sequence[geometry.Point]) -> list[list[geometry.Point]]:
    """A run cut into lines of at most :data:`PIECE_M`, which abut."""
    out, current, used = [], [run[0]], 0.0
    for a, b in itertools.pairwise(run):
        span, start = math.dist(a, b), 0.0
        while used + span - start > PIECE_M + 1e-6:
            start += PIECE_M - used
            t = start / span
            at = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            out.append([*current, at])
            current, used = [at], 0.0
        used += span - start
        if math.dist(current[-1], b) > 1e-3:
            current.append(b)
    if len(current) >= 2:
        out.append(current)
    return out


def outline(
    line: Sequence[geometry.Point], left_m: Sequence[float], right_m: Sequence[float]
) -> list[geometry.Point] | None:
    """The strip of a line with mitred corners and its own half width at each point on each
    side; ``None`` where that is not a polygon."""
    normals = []
    for a, b in itertools.pairwise(line):
        span = math.dist(a, b)
        normals.append((-(b[1] - a[1]) / span, (b[0] - a[0]) / span))
    offsets = [normals[0]]
    for p, q in itertools.pairwise(normals):
        scale = 1 / max(1 + p[0] * q[0] + p[1] * q[1], 0.5)
        offsets.append(((p[0] + q[0]) * scale, (p[1] + q[1]) * scale))
    offsets.append(normals[-1])
    sides = [
        [
            (geometry.mm(x + side * nx * w), geometry.mm(y + side * ny * w))
            for (x, y), (nx, ny), w in zip(line, offsets, halves, strict=True)
        ]
        for side, halves in ((-1.0, right_m), (1.0, left_m))
    ]
    ring = [*sides[0], *reversed(sides[1])]
    try:
        make_polygon(ring, [])
    except PolygonError:
        return None
    return ring
