"""Which obstacles can be near a place, without looking at all of them.

A hierarchy of hashed grids. An obstacle goes to the level whose cells are at least as large as
it (cells grow by a factor of 4 from level to level), so it lies in at most nine cells: memory
is linear in the number of obstacles, however large or far out they are. A query looks at the
cells under its box on every level that holds something, or at the filled cells of a level when
those are fewer, so it never does more than linear work.

The answer is a superset of the obstacles whose square (centre plus and minus its ``reach``)
touches the query box, **in the order they were given**, so that a search that stops at the
first hit never looks at more obstacles than a search of the whole list would.
"""

import math
from collections.abc import Sequence

__all__ = ["LINEAR_UP_TO", "ObstacleIndex"]

LINEAR_UP_TO = 16
"""Fewer obstacles than this are all looked at: an index would not pay."""
_GROWTH = 4.0
_MAX_LEVEL = 40
"""Cells of level 40 are 1e24 times the smallest: far beyond any coordinate of a scene."""


class ObstacleIndex:
    """Obstacles by where they are. ``boxes`` are ``(x, y, reach)``: a square per obstacle."""

    def __init__(self, boxes: Sequence[tuple[float, float, float]], cell: float) -> None:
        self._count = len(boxes)
        self._levels: dict[int, tuple[float, dict[tuple[int, int], list[int]]]] = {}
        if self._count <= LINEAR_UP_TO:
            return
        smallest = max(cell, 1.0)
        for number, (x, y, reach) in enumerate(boxes):
            level, size = 0, smallest
            while level < _MAX_LEVEL and 2 * reach > size:
                level, size = level + 1, size * _GROWTH
            cells = self._levels.setdefault(level, (size, {}))[1]
            for i in range(math.floor((x - reach) / size), math.floor((x + reach) / size) + 1):
                for j in range(math.floor((y - reach) / size), math.floor((y + reach) / size) + 1):
                    cells.setdefault((i, j), []).append(number)

    def near(self, x: float, y: float, reach: float) -> Sequence[int]:
        """Numbers of the obstacles that may touch the square of half side ``reach``."""
        if self._count <= LINEAR_UP_TO:
            return range(self._count)
        reach += 1e-6 + 1e-12 * max(abs(x), abs(y), reach)  # nothing turns on rounding
        found: set[int] = set()
        for size, cells in self._levels.values():
            i0, i1 = math.floor((x - reach) / size), math.floor((x + reach) / size)
            j0, j1 = math.floor((y - reach) / size), math.floor((y + reach) / size)
            if (i1 - i0 + 1) * (j1 - j0 + 1) <= len(cells):
                for i in range(i0, i1 + 1):
                    for j in range(j0, j1 + 1):
                        found.update(cells.get((i, j), ()))
            else:
                for (i, j), numbers in cells.items():
                    if i0 <= i <= i1 and j0 <= j <= j1:
                        found.update(numbers)
        return sorted(found)
