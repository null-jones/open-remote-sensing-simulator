"""Area, box and mask of every instance of an instance mask, in one pass over it.

The work depends on the pixels of the mask and on the instances seen in it, never on how many
objects the scene has.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["Instances", "instance_statistics"]


@dataclass(frozen=True, eq=False)
class Instances:
    """The instances of a mask: every value above 0, ascending. Build with
    :func:`instance_statistics`.

    Attributes:
        shape: ``(rows, columns)`` of the mask.
        ids: the instance ids seen, ascending.
        counts: pixels of each.
        boxes: ``(n, 4)``: ``x, y, width, height`` in pixels, column and row of the upper left
            corner first.
    """

    shape: tuple[int, int]
    ids: NDArray[np.int64]
    counts: NDArray[np.int64]
    boxes: NDArray[np.int64]
    _starts: NDArray[np.int64]  # first and one past the last pixel of each run, by instance
    _ends: NDArray[np.int64]
    _first_run: NDArray[np.int64]  # of each instance in _starts; one more than ids

    def place(self, instance_id: int) -> int | None:
        """Where ``instance_id`` is in :attr:`ids`; None if it is not seen."""
        at = int(np.searchsorted(self.ids, instance_id))
        return at if at < len(self.ids) and self.ids[at] == instance_id else None

    def pixels(self, instance_ids: Iterable[int]) -> int:
        """The pixels of all of ``instance_ids`` together."""
        places = (self.place(i) for i in set(instance_ids))
        return sum(int(self.counts[p]) for p in places if p is not None)

    def rle(self, place: int) -> dict[str, list[int]]:
        """COCO's uncompressed run lengths of the instance at ``place``: column by column,
        starting with a run of zeros."""
        runs = slice(int(self._first_run[place]), int(self._first_run[place + 1]))
        edges = np.empty(2 * (runs.stop - runs.start) + 2, np.int64)
        edges[0] = 0
        edges[1:-1:2] = self._starts[runs]
        edges[2:-1:2] = self._ends[runs]
        edges[-1] = self.shape[0] * self.shape[1]
        if edges[-2] == edges[-1]:  # the last run reaches the end: no run of zeros follows
            edges = edges[:-1]
        return {"size": [self.shape[0], self.shape[1]], "counts": np.diff(edges).tolist()}


def instance_statistics(mask: NDArray[Any]) -> Instances:
    """The instances of the integer ``mask`` ``(rows, columns)``; values of 0 and below are no
    instance (the ground, or nothing seen)."""
    height, width = mask.shape
    flat = mask.ravel(order="F")
    positions = np.flatnonzero(flat > 0)
    values = flat[positions]
    if values.size and values.max() <= np.iinfo(np.uint16).max:
        values = values.astype(np.uint16)  # sorted by counting, in linear time
    order = np.argsort(values, kind="stable")  # by instance, then by position
    values, positions = values[order], positions[order]
    new_instance = np.ones(values.size, bool)
    new_instance[1:] = values[1:] != values[:-1]
    new_run = new_instance.copy()
    new_run[1:] |= np.diff(positions) != 1
    first = np.flatnonzero(new_instance)
    run_first = np.flatnonzero(new_run)
    last_of_run = np.append(run_first[1:], values.size) - 1 if values.size else run_first
    counts = np.diff(np.append(first, values.size))
    if values.size:
        rows = positions % height
        top = np.minimum.reduceat(rows, first)
        bottom = np.maximum.reduceat(rows, first)
        left = positions[first] // height  # positions ascend within an instance
        right = positions[first + counts - 1] // height
        boxes = np.stack([left, top, right - left + 1, bottom - top + 1], axis=1)
    else:
        boxes = np.empty((0, 4), np.int64)
    first_run = np.append(np.searchsorted(run_first, first), run_first.size)
    return Instances(
        (height, width),
        values[first].astype(np.int64),
        counts.astype(np.int64),
        boxes.astype(np.int64),
        positions[run_first].astype(np.int64),
        positions[last_of_run].astype(np.int64) + 1,
        first_run.astype(np.int64),
    )
