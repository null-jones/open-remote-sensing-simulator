"""A uniform grid over the bounding boxes of many shapes, to find the shapes near each point."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from orss.scene.surface._common import CHUNK_POINTS, FloatArray, IntArray

_Y_BIAS = 1 << 31
_MAX_ENTRIES = 4_000_000
_MAX_DENSE_CELLS = 1 << 18
_MIN_ENTRIES = 200_000
_ENTRIES_PER_SHAPE = 32


def _cell_key(ix: IntArray, iy: IntArray) -> IntArray:
    return np.asarray(ix * (1 << 32) + (iy + _Y_BIAS), dtype=np.int64)


def _expand(counts: IntArray) -> tuple[IntArray, IntArray]:
    """For ``counts``, the owner of each of ``sum(counts)`` entries and its rank within it."""
    owner = np.repeat(np.arange(len(counts)), counts)
    start = np.cumsum(counts) - counts
    rank = np.arange(len(owner)) - start[owner]
    return owner, rank


class GridIndex:
    """Shapes, given as boxes ``(xmin, ymin, xmax, ymax)`` in metres, binned into square cells."""

    def __init__(self, boxes_m: FloatArray) -> None:
        boxes = np.asarray(boxes_m, dtype=np.float64).reshape(-1, 4)
        self.size = len(boxes)
        self.cell_m = 1.0
        self._dense: tuple[IntArray, IntArray, IntArray, IntArray] | None = None
        if self.size == 0:
            self.keys = np.empty(0, dtype=np.int64)
            self.starts = self.counts = self.items = self.keys
            return
        extent = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        cell = max(float(np.median(extent)) / 3.0, 0.05)
        while True:
            low = np.floor(boxes[:, :2] / cell).astype(np.int64)
            high = np.floor(boxes[:, 2:] / cell).astype(np.int64)
            span = high - low + 1
            entries = int(np.sum(span[:, 0] * span[:, 1]))
            # A few shapes need few entries: one huge shape beside tiny ones would
            # otherwise fill millions of cells.
            most = max(_MIN_ENTRIES, _ENTRIES_PER_SHAPE * self.size)
            if entries <= min(max(_MAX_ENTRIES, 8 * self.size), most):
                break
            cell *= 1.6
        self.cell_m = cell
        owner, rank = _expand(span[:, 0] * span[:, 1])
        ix = low[owner, 0] + rank % span[owner, 0]
        iy = low[owner, 1] + rank // span[owner, 0]
        keys = _cell_key(ix, iy)
        first, shape = low.min(axis=0), high.max(axis=0) - low.min(axis=0) + 1
        # The stable order of the keys. Numbers of 16 bits are sorted by radix, several times
        # faster, so do that where the cells span few enough columns and rows.
        if max(int(shape[0]), int(shape[1])) <= 1 << 16:
            columns = (ix - first[0]).astype(np.uint16)
            order = np.lexsort(((iy - first[1]).astype(np.uint16), columns))
        else:
            order = np.argsort(keys, kind="stable")
        self.items = owner[order]
        keys = keys[order]
        self.starts = np.flatnonzero(np.diff(keys, prepend=keys[0] - 1))
        self.keys = keys[self.starts]
        self.counts = np.diff(self.starts, append=len(keys))
        if int(shape[0]) * int(shape[1]) <= _MAX_DENSE_CELLS:
            # A table over the occupied rectangle: a lookup instead of a binary search.
            flat = (ix - first[0]) * shape[1] + (iy - first[1])
            counts = np.bincount(flat, minlength=int(shape[0] * shape[1]))
            starts = np.cumsum(counts) - counts
            self._dense = (first, shape, starts, counts)

    def _lookup(self, points: FloatArray) -> tuple[IntArray, IntArray]:
        """``(start in items, count)`` of the cell of each point; the index is not empty."""
        cells = np.floor(points / self.cell_m).astype(np.int64)
        if self._dense is None:
            keys = _cell_key(cells[:, 0], cells[:, 1])
            slot = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
            counts = np.where(self.keys[slot] == keys, self.counts[slot], 0)
            return self.starts[slot], counts
        first, shape, starts, counts = self._dense
        x = cells[:, 0] - first[0]
        y = cells[:, 1] - first[1]
        # As unsigned numbers, negative ones are above every bound.
        inside = (x.view(np.uint64) < np.uint64(shape[0])) & (
            y.view(np.uint64) < np.uint64(shape[1])
        )
        flat = np.where(inside, x * shape[1] + y, 0)
        return starts[flat], np.where(inside, counts[flat], 0)

    def pairs(self, points: FloatArray) -> tuple[IntArray, IntArray]:
        """``(point_index, item_index)`` of every item whose cells contain the point,
        sorted by point index."""
        empty = np.empty(0, dtype=np.int64)
        if self.size == 0 or len(points) == 0:
            return empty, empty
        starts, counts = self._lookup(points)
        owner, rank = _expand(counts)
        return owner, self.items[starts[owner] + rank]

    def occupied(self, points: FloatArray) -> npt.NDArray[np.bool_]:
        """Whether any item's cells contain each point."""
        out = np.zeros(len(points), dtype=bool)
        if self.size == 0:
            return out
        for start in range(0, len(points), CHUNK_POINTS):
            chunk = points[start : start + CHUNK_POINTS]
            out[start : start + CHUNK_POINTS] = self._lookup(chunk)[1] > 0
        return out

    def reduce(
        self,
        points: FloatArray,
        value: Callable[[FloatArray, IntArray], FloatArray],
        *,
        fill: float = 0.0,
        smallest: bool = False,
    ) -> FloatArray:
        """Maximum (or minimum) over the nearby items of ``value(points_of_pairs, items)``."""
        out = np.full(len(points), fill, dtype=np.float64)
        ufunc = np.minimum if smallest else np.maximum
        for start in range(0, len(points), CHUNK_POINTS):
            chunk = points[start : start + CHUNK_POINTS]
            owner, items = self.pairs(chunk)
            if len(owner) == 0:
                continue
            values = value(chunk[owner], items)
            first = np.flatnonzero(np.diff(owner, prepend=-1))
            target = owner[first] + start
            out[target] = ufunc(out[target], ufunc.reduceat(values, first))
        return out


def segment_distance(
    points: FloatArray, a: FloatArray, b: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Distance from ``points[k]`` to the segment ``a[k]-b[k]``, and the position along it
    (0 at ``a``, 1 at ``b``) of the nearest point."""
    d = b - a
    rel = points - a
    length2 = d[:, 0] ** 2 + d[:, 1] ** 2
    t = np.clip((rel[:, 0] * d[:, 0] + rel[:, 1] * d[:, 1]) / np.maximum(length2, 1e-30), 0.0, 1.0)
    distance = np.hypot(rel[:, 0] - t * d[:, 0], rel[:, 1] - t * d[:, 1])
    return distance, t


def split_segments(a: FloatArray, b: FloatArray, piece_m: float) -> tuple[FloatArray, FloatArray]:
    """Cut long segments into pieces of at most ``piece_m`` so that their boxes stay small."""
    lengths = np.hypot(*(b - a).T)
    counts = np.maximum(np.ceil(lengths / piece_m), 1).astype(np.int64)
    owner, rank = _expand(counts)
    step = (b - a)[owner] / counts[owner, None]
    start = a[owner] + step * rank[:, None]
    return start, start + step


def segment_boxes(a: FloatArray, b: FloatArray, reach: FloatArray | float) -> FloatArray:
    """Boxes of segments, grown by ``reach`` on every side."""
    r = np.broadcast_to(np.asarray(reach, dtype=np.float64), len(a))[:, None]
    return np.concatenate([np.minimum(a, b) - r, np.maximum(a, b) + r], axis=1)
