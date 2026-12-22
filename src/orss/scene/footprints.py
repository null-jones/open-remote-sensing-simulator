"""The ground covered by shapes: rings in world ``(east, north)`` metres, holes allowed.

A footprint is inside where a ray from a point crosses its edges an odd number of times, so
holes need no winding order. Rings must not cross themselves or each other, as
:func:`orss.scene.polygon.make_polygon` ensures.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["Rings", "boundary_distance", "contains", "distance", "shared_area", "to_world"]

FloatArray = NDArray[np.float64]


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
    """Which of ``(m, 2)`` points are inside (points on an edge may be either)."""
    a, b = rings.points, rings.ends
    x, y = points[:, 0, None], points[:, 1, None]
    spans = (a[:, 1] > y) != (b[:, 1] > y)
    # an edge along the line does not span it, so its division by zero is never used
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (y - a[:, 1]) * ((b[:, 0] - a[:, 0]) / np.where(spans, b[:, 1] - a[:, 1], 1))
    out: NDArray[np.bool_] = np.count_nonzero(spans & (x < at), axis=1) % 2 == 1
    return out


def _to_edges(points: FloatArray, rings: Rings) -> float:
    """Least distance from any of the points to any edge."""
    a = rings.points
    edge = rings.ends - a
    offset = points[:, None, :] - a
    length = np.maximum(np.sum(edge * edge, axis=1), 1e-30)
    t = np.clip(np.sum(offset * edge, axis=2) / length, 0.0, 1.0)
    away = offset - t[:, :, None] * edge
    return float(np.sqrt(np.min(np.sum(away * away, axis=2))))


def distance(rings: Rings, x: float, y: float) -> float:
    """From a point to the covered ground, m; 0 inside."""
    point = np.array([[x, y]])
    return 0.0 if contains(rings, point)[0] else _to_edges(point, rings)


def boundary_distance(first: Rings, second: Rings) -> float:
    """Between the edges of two footprints that do not cross, m."""
    return min(_to_edges(first.points, second), _to_edges(second.points, first))


def shared_area(first: Rings, second: Rings) -> float:
    """Area covered by both, m^2; 0 for footprints that only share a wall or a corner.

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
    cuts = np.concatenate([a.points[:, 0], b.points[:, 0], _crossings(a, b), [low, high]])
    cuts = np.unique(np.clip(cuts, low, high))
    widths = np.diff(cuts)
    middles = cuts[:-1] + widths / 2
    total = 0.0
    for start in range(0, len(middles), 512):
        x = middles[start : start + 512]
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
        total += float(np.sum(covered * widths[start : start + 512]))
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
    p, r = first.points[:, None, :], (first.ends - first.points)[:, None, :]
    q, s = second.points[None, :, :], (second.ends - second.points)[None, :, :]
    denominator = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    d = q - p
    crossing = denominator != 0
    safe = np.where(crossing, denominator, 1.0)
    t = (d[..., 0] * s[..., 1] - d[..., 1] * s[..., 0]) / safe
    u = (d[..., 0] * r[..., 1] - d[..., 1] * r[..., 0]) / safe
    meet = crossing & (t > 0) & (t < 1) & (u > 0) & (u < 1)
    out: FloatArray = (p[..., 0] + t * r[..., 0])[meet]
    return out
