"""The ground covered by shapes: rings in world ``(east, north)`` metres, holes allowed.

A footprint is inside where a ray from a point crosses its edges an odd number of times, so
holes need no winding order. Rings must not cross themselves or each other, as
:func:`orss.scene.polygon.make_polygon` ensures.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Rings",
    "Work",
    "boundary_distance",
    "contains",
    "distance",
    "meets_rectangle",
    "quad_boundary_distance",
    "quad_shared_area",
    "shared_area",
    "to_world",
]

FloatArray = NDArray[np.float64]

_BLOCK = 250_000
"""Point-edge or edge-edge combinations held at once (tens of MB)."""


class Work:
    """A budget of elementary operations (an edge looked at from a point, strip or edge)."""

    def __init__(self, units: int) -> None:
        self.left = units

    def spend(self, units: int) -> bool:
        """Take ``units``; false when the budget is used up."""
        self.left -= units
        return self.left >= 0


@dataclass(frozen=True, eq=False)
class Rings:
    """``points`` of all rings one after the other; ``following`` is each point's next one."""

    points: FloatArray
    following: NDArray[np.int64]

    @classmethod
    def of(cls, *rings: Sequence[Sequence[float]] | FloatArray) -> "Rings":
        arrays = [np.asarray(r, np.float64).reshape(-1, 2) for r in rings]
        following, start = [], 0
        for ring in arrays:
            following.append(start + (np.arange(len(ring)) + 1) % len(ring))
            start += len(ring)
        return cls(np.concatenate(arrays), np.concatenate(following))

    @property
    def area_m2(self) -> float:
        """Area of the first ring less the others (the outline less its holes), m^2."""
        closing = np.flatnonzero(self.following != np.arange(len(self.points)) + 1)
        p = self.points - self.points[0]
        q = p[self.following]
        twice = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        starts = np.concatenate([[0], closing[:-1] + 1])
        areas = np.abs(np.add.reduceat(twice, starts)) / 2
        return float(areas[0] - areas[1:].sum())

    @property
    def ends(self) -> FloatArray:
        out: FloatArray = self.points[self.following]
        return out

    def shifted(self, offset: FloatArray) -> "Rings":
        return Rings(self.points + offset, self.following)


def to_world(
    points_m: FloatArray,
    rotation: FloatArray,
    scale: Sequence[float],
    translation_m: Sequence[float],
) -> FloatArray:
    """``(n, 2)`` local points as placed by an upright transform (``rotation`` is 3 x 3 and
    keeps the vertical axis vertical)."""
    local = points_m * np.asarray(scale[:2], np.float64)
    out: FloatArray = local @ rotation[:2, :2].T + np.asarray(translation_m[:2], np.float64)
    return out


def contains(rings: Rings, points: FloatArray) -> NDArray[np.bool_]:
    """Which of ``(m, 2)`` points are inside (points on an edge may be either).

    Worked in blocks, so that memory does not grow with points times corners; a block is
    compared only with the edges at its heights, which is quick where the points come in rows.
    """
    starts, ends = rings.points, rings.ends
    out = np.zeros(len(points), bool)
    size = max(1, _BLOCK // len(starts))
    for first in range(0, len(points), size):
        block = points[first : first + size]
        x, y = block[:, 0, None], block[:, 1, None]
        level = (np.maximum(starts[:, 1], ends[:, 1]) >= y.min()) & (
            np.minimum(starts[:, 1], ends[:, 1]) <= y.max()
        )
        a, b = starts[level], ends[level]
        spans = (a[:, 1] > y) != (b[:, 1] > y)
        # an edge along the line does not span it, so its division by zero is never used
        with np.errstate(divide="ignore", invalid="ignore"):
            rise = np.where(spans, b[:, 1] - a[:, 1], 1)
            at = a[:, 0] + (y - a[:, 1]) * ((b[:, 0] - a[:, 0]) / rise)
        out[first : first + size] = np.count_nonzero(spans & (x < at), axis=1) % 2 == 1
    return out


def _to_edges(points: FloatArray, rings: Rings) -> float:
    """Least distance from any of the points to any edge."""
    a = rings.points
    edge = rings.ends - a
    length = np.maximum(np.sum(edge * edge, axis=1), 1e-30)
    least = np.inf
    rows = max(1, _BLOCK // len(a))
    for start in range(0, len(points), rows):
        offset = points[start : start + rows, None, :] - a
        t = np.clip(np.sum(offset * edge, axis=2) / length, 0.0, 1.0)
        away = offset - t[:, :, None] * edge
        least = min(least, float(np.min(np.sum(away * away, axis=2))))
    return float(np.sqrt(least))


def distance(rings: Rings, x: float, y: float) -> float:
    """From a point to the covered ground, m; 0 inside."""
    point = np.array([[x, y]])
    return 0.0 if contains(rings, point)[0] else _to_edges(point, rings)


def boundary_distance(first: Rings, second: Rings) -> float:
    """Between the edges of two footprints that do not cross, m."""
    return min(_to_edges(first.points, second), _to_edges(second.points, first))


def shared_area(first: Rings, second: Rings, work: Work | None = None) -> float:
    """Area covered by both, m^2; 0 for footprints that only share a wall or a corner; NaN if
    ``work`` runs out first (the time grows with the product of the corner counts, and for
    outlines that cross very often with its square).

    The plane is cut into north-south strips at every corner and every crossing of the two
    outlines; inside a strip no edges meet, so the covered length on the strip's middle line
    times its width is the exact area.
    """
    origin = first.points[0]
    a, b = first.shifted(-origin), second.shifted(-origin)
    low = max(a.points[:, 0].min(), b.points[:, 0].min())
    high = min(a.points[:, 0].max(), b.points[:, 0].max())
    bottom = max(a.points[:, 1].min(), b.points[:, 1].min())
    top = min(a.points[:, 1].max(), b.points[:, 1].max())
    if not (high > low and top > bottom):
        return 0.0
    if work is not None and not work.spend(len(a.points) * len(b.points)):
        return float("nan")
    cuts = np.concatenate([a.points[:, 0], b.points[:, 0], _crossings(a, b), [low, high]])
    cuts = np.unique(np.clip(cuts, low, high))
    widths = np.diff(cuts)
    edges = len(a.points) + len(b.points)
    if work is not None and not work.spend(len(widths) * edges):
        return float("nan")
    rows = max(1, min(512, _BLOCK // edges))
    middles = cuts[:-1] + widths / 2
    total = 0.0
    for start in range(0, len(middles), rows):
        x = middles[start : start + rows]
        ya, yb = _cuts_at(a, x), _cuts_at(b, x)
        # walk up each line through both sets of edges; covered where both are inside
        y = np.concatenate([ya, yb], axis=1)
        which = np.concatenate([np.zeros(ya.shape[1], bool), np.ones(yb.shape[1], bool)])
        order = np.argsort(y, axis=1)
        y = np.take_along_axis(y, order, axis=1)
        real = np.isfinite(y)
        of_b = which[order]
        inside_a = np.cumsum(real & ~of_b, axis=1) % 2 == 1
        inside_b = np.cumsum(real & of_b, axis=1) % 2 == 1
        y = np.where(real, y, 0.0)
        gaps = np.where(real[:, 1:], y[:, 1:] - y[:, :-1], 0.0)
        covered = np.sum(gaps * (inside_a & inside_b)[:, :-1], axis=1)
        total += float(np.sum(covered * widths[start : start + rows]))
    return total


def _cuts_at(rings: Rings, x: FloatArray) -> FloatArray:
    """``(len(x), edges)`` height where each edge crosses the line at ``x``; inf where not."""
    a, b = rings.points, rings.ends
    at = x[:, None]
    spans = (a[:, 0] > at) != (b[:, 0] > at)
    y = a[:, 1] + (at - a[:, 0]) * ((b[:, 1] - a[:, 1]) / np.where(spans, b[:, 0] - a[:, 0], 1))
    out: FloatArray = np.where(spans, y, np.inf)
    return out


def _crossings(first: Rings, second: Rings) -> FloatArray:
    """East coordinate of every point where an edge of one crosses an edge of the other."""
    q, s = second.points[None, :, :], (second.ends - second.points)[None, :, :]
    found = []
    rows = max(1, _BLOCK // len(second.points))
    for start in range(0, len(first.points), rows):
        p = first.points[start : start + rows, None, :]
        r = first.ends[start : start + rows, None, :] - p
        denominator = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
        d = q - p
        crossing = denominator != 0
        safe = np.where(crossing, denominator, 1.0)
        t = (d[..., 0] * s[..., 1] - d[..., 1] * s[..., 0]) / safe
        u = (d[..., 0] * r[..., 1] - d[..., 1] * r[..., 0]) / safe
        meet = crossing & (t > 0) & (t < 1) & (u > 0) & (u < 1)
        found.append((p[..., 0] + t * r[..., 0])[meet])
    out: FloatArray = np.concatenate(found)
    return out


# --------------------------------------------------- many pairs of convex four-corner shapes

_ON_LINE_M = 1e-7


def _cross2(a: FloatArray, b: FloatArray) -> FloatArray:
    out: FloatArray = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _inside_parts(p: FloatArray, q: FloatArray, keep_shared: bool) -> FloatArray:
    """Green's theorem over the parts of the edges of ``p`` inside ``q``: ``(n,)``. Where an
    edge lies along one of ``q`` running the same way, it is counted only if ``keep_shared``;
    running the other way (a shared wall) never."""
    d = np.roll(p, -1, axis=1) - p  # (n, 4, 2)
    e = np.roll(q, -1, axis=1) - q
    length = np.linalg.norm(e, axis=2)[:, None, :]
    # distance of the start of each edge of p left of each edge of q, and its change along it
    start = _cross2(e[:, None, :, :], p[:, :, None, :] - q[:, None, :, :]) / length
    change = _cross2(e[:, None, :, :], d[:, :, None, :]) / length
    parallel = np.abs(change) <= 1e-9 * np.linalg.norm(d, axis=2)[:, :, None]
    on_line = parallel & (np.abs(start) <= _ON_LINE_M)
    same_way = np.sum(d[:, :, None, :] * e[:, None, :, :], axis=3) > 0
    out_of_it = (parallel & ~on_line & (start < 0)) | (on_line & ~(keep_shared & same_way))
    at = -start / np.where(parallel, 1.0, change)
    enter = np.where(~parallel & (change > 0), at, -np.inf).max(axis=2)
    leave = np.where(~parallel & (change < 0), at, np.inf).min(axis=2)
    t0, t1 = np.clip(enter, 0.0, 1.0), np.clip(leave, 0.0, 1.0)
    held = (t1 > t0) & ~out_of_it.any(axis=2)
    a, b = p + t0[..., None] * d, p + t1[..., None] * d
    out: FloatArray = np.sum(np.where(held, _cross2(a, b), 0.0), axis=1) / 2
    return out


def quad_shared_area(first: FloatArray, second: FloatArray) -> FloatArray:
    """:func:`shared_area` of ``n`` pairs of convex four-corner shapes at once, m^2.

    ``first`` and ``second`` are ``(n, 4, 2)``, corners counter-clockwise and all different.
    """
    origin = first[:, :1, :]
    a, b = first - origin, second - origin
    out: FloatArray = np.maximum(_inside_parts(a, b, True) + _inside_parts(b, a, False), 0.0)
    return out


def quad_boundary_distance(first: FloatArray, second: FloatArray) -> FloatArray:
    """:func:`boundary_distance` of ``n`` pairs of four-corner shapes at once, m."""

    def to_edges(points: FloatArray, shape: FloatArray) -> FloatArray:
        edge = (np.roll(shape, -1, axis=1) - shape)[:, None, :, :]
        offset = points[:, :, None, :] - shape[:, None, :, :]
        length = np.maximum(np.sum(edge * edge, axis=3), 1e-30)
        t = np.clip(np.sum(offset * edge, axis=3) / length, 0.0, 1.0)
        away = offset - t[..., None] * edge
        out: FloatArray = np.sum(away * away, axis=3).min(axis=(1, 2))
        return out

    return np.sqrt(np.minimum(to_edges(first, second), to_edges(second, first)))


def meets_rectangle(
    rings: Rings, x: float, y: float, half_x: float, half_y: float, cos: float, sin: float
) -> bool:
    """Whether the covered ground and the inside of a turned rectangle share any area; the
    time grows with the number of corners."""
    turn = np.array([[cos, -sin], [sin, cos]])
    a = (rings.points - (x, y)) @ turn
    d = (rings.ends - (x, y)) @ turn - a
    half = np.array([half_x, half_y])
    moving = d != 0
    safe = np.where(moving, d, 1.0)
    one, other = (-half - a) / safe, (half - a) / safe
    # still along an axis: within the slab for the whole edge or never
    still = np.where(np.abs(a) < half, -np.inf, np.inf)
    enter = np.where(moving, np.minimum(one, other), still).max(axis=1)
    leave = np.where(moving, np.maximum(one, other), -still).min(axis=1)
    if bool(np.any(np.maximum(enter, 0.0) < np.minimum(leave, 1.0))):
        return True
    # no edge passes through: the rectangle is wholly covered or wholly clear
    return bool(contains(rings, np.array([[x, y]]))[0])
