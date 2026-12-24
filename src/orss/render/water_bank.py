"""Under the bank of a water body: the bottom goes on as at the nearest point of the outline
(ADR-0009; WP-8.3).

A ray refracted at the surface can leave the outline before it reaches its depth. Walls are not
modelled, so what it meets there is the bottom of the nearest place of the water: same depth,
same material. This finds that place.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from orss.scene.surface.areas import InsideAreas

__all__ = ["Bank"]

FloatArray = NDArray[np.float64]

#: how far inside the outline the place found lies, m: enough that a zone drawn exactly to the
#: outline holds it, far less than anything drawn
_INSIDE_M = 1e-6
#: the outline is searched in pieces of at most this share of its length
_PIECES_AT_LEAST = 512
_PIECES_AT_MOST = 100_000
#: point and piece pairs compared at a time
_PAIRS = 1_000_000


class Bank:
    """The boundary of ``outline``'s water (the union of its areas, holes left out)."""

    def __init__(self, outline: InsideAreas) -> None:
        from scipy.spatial import cKDTree

        self._outline = outline
        rings = [
            np.asarray(r, np.float64) for outer, holes in outline.areas for r in (outer, *holes)
        ]
        a = np.concatenate(rings)
        b = np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])
        length = np.hypot(*(b - a).T)
        a, b, length = a[length > 0], b[length > 0], length[length > 0]
        pieces = int(np.clip(4 * len(a), _PIECES_AT_LEAST, _PIECES_AT_MOST))
        longest = float(length.sum()) / pieces
        count = np.maximum(np.ceil(length / longest), 1).astype(np.int64)
        owner = np.repeat(np.arange(len(a)), count)
        rank = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
        step = (b - a)[owner] / count[owner, None]
        a, b = a[owner] + step * rank[:, None], a[owner] + step * (rank + 1)[:, None]
        along = b - a
        normal = np.stack([-along[:, 1], along[:, 0]], axis=1) / np.hypot(*along.T)[:, None]
        # keep the pieces with water on one side only: not an edge that another area covers,
        # nor a part of a hole that reaches outside its outline
        middle = (a + b) / 2
        left = outline.evaluate(middle + _INSIDE_M * normal) > 0
        right = outline.evaluate(middle - _INSIDE_M * normal) > 0
        keep = left != right
        self._a, self._b = a[keep], b[keep]
        self._inward = np.where(left[keep, None], normal[keep], -normal[keep])
        self._half = longest / 2
        self._tree = cKDTree((self._a + self._b) / 2) if keep.any() else None

    def place(self, xy_m: FloatArray) -> FloatArray:
        """``xy_m`` ``(n, 2)``, metres, with every point that is not in the water replaced by
        the nearest point of the boundary, :data:`_INSIDE_M` inside it."""
        beyond = np.flatnonzero(self._outline.evaluate(xy_m) <= 0)
        if not beyond.size or self._tree is None:
            return xy_m
        out = xy_m.copy()
        out[beyond] = self._nearest(xy_m[beyond])
        return out

    def _nearest(self, points: FloatArray) -> FloatArray:
        assert self._tree is not None  # noqa: S101 - checked by place
        total = len(self._a)
        found = np.empty_like(points)
        left = np.arange(len(points))
        k = min(8, total)
        while left.size:
            rows = max(_PAIRS // k, 1)
            undone = []
            for start in range(0, len(left), rows):
                at = left[start : start + rows]
                middle, piece = self._tree.query(points[at], k=np.arange(1, k + 1))
                a, b = self._a[piece], self._b[piece]
                d = b - a
                length2 = np.sum(d * d, axis=2)
                t = np.clip(np.sum((points[at, None] - a) * d, axis=2) / length2, 0.0, 1.0)
                distance = np.linalg.norm(points[at, None] - a - t[..., None] * d, axis=2)
                best = np.argmin(distance, axis=1)
                pick = np.arange(len(at)), best
                # a piece not looked at has its middle no nearer than the last one, so it is
                # no nearer than that less half a piece
                sure = (distance[pick] <= middle[:, -1] - self._half) | (k == total)
                # pulled off the piece's ends, so that a corner is left on both its edges
                short = np.sqrt(length2[pick])
                margin = np.minimum(_INSIDE_M / short, 0.5)
                on = np.clip(t[pick], margin, 1.0 - margin)
                place = a[pick] + on[:, None] * d[pick] + _INSIDE_M * self._inward[piece[pick]]
                found[at[sure]] = place[sure]
                undone.append(at[~sure])
            left = np.concatenate(undone)
            k = min(4 * k, total)
        return found
