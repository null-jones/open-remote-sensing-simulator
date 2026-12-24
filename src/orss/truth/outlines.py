"""The outline of every instance of an instance mask, along the edges of its pixels.

Coordinates are image positions ``(column, row)`` of pixel corners: ``(0, 0)`` is the outer
corner of the upper left pixel. Pixels that touch only at a corner give separate rings.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.errors import LimitExceededError

__all__ = ["MAX_OUTLINE_EDGES", "Polygon", "outlines"]

MAX_OUTLINE_EDGES = 4_000_000
"""Most pixel edges traced in one image."""

Ring = list[tuple[int, int]]

# directions on the image (rows downwards): east, south, west, north, a right turn each
_STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass(frozen=True)
class Polygon:
    """One connected part of an instance: its outer ring and the holes in it. Rings do not
    repeat their first corner and hold only the corners where the outline turns."""

    outer: Ring
    holes: list[Ring]


def _edges(mask: NDArray[Any]) -> NDArray[np.int64]:
    """``(n, 4)``: ``id, column, row, direction`` of each pixel side that borders another
    value, its own pixel on the right hand."""
    padded = np.pad(mask, 1)
    inside = padded[1:-1, 1:-1]
    found = []
    # for each side: the neighbour across it, and the corner where its edge starts
    for direction, neighbour, (dx, dy) in (
        (0, padded[:-2, 1:-1], (0, 0)),
        (1, padded[1:-1, 2:], (1, 0)),
        (2, padded[2:, 1:-1], (1, 1)),
        (3, padded[1:-1, :-2], (0, 1)),
    ):
        rows, columns = np.nonzero((inside > 0) & (neighbour != inside))
        found.append(
            np.stack(
                [inside[rows, columns], columns + dx, rows + dy, np.full(rows.size, direction)],
                axis=1,
            ).astype(np.int64)
        )
    return np.concatenate(found)


def _rings(edges: list[tuple[int, int, int]]) -> list[Ring]:
    """The closed rings of one instance's ``(column, row, direction)`` edges."""
    leaving: dict[tuple[int, int], list[int]] = {}
    for x, y, direction in edges:
        leaving.setdefault((x, y), []).append(direction)
    rings = []
    for start in list(leaving):
        while leaving[start]:
            ring: Ring = []
            (x, y), direction = start, leaving[start].pop()
            first = direction
            while True:
                dx, dy = _STEPS[direction]
                x, y = x + dx, y + dy
                choices = leaving[x, y]
                # where two parts meet at a corner, turn right: it stays on the same pixel
                wanted = ((direction + 1) % 4, direction, (direction + 3) % 4)
                closing = (x, y) == start
                turn = next((d for d in wanted if d in choices or (closing and d == first)), None)
                assert turn is not None  # noqa: S101 - every corner has as many ins as outs
                if turn != direction:
                    ring.append((x, y))
                if closing and turn == first:
                    break
                choices.remove(turn)
                direction = turn
            rings.append(ring)
    return rings


def _twice_area(ring: Ring) -> int:
    return sum(
        x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1], strict=True)
    )


def _contains(ring: Ring, x: float, y: float) -> bool:
    inside = False
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1], strict=True):
        if (y0 > y) != (y1 > y) and x < x0 + (x1 - x0) * (y - y0) / (y1 - y0):
            inside = not inside
    return inside


def _beside(ring: Ring) -> tuple[float, float]:
    """The centre of a pixel on the left hand of the ring's first side: not of the instance."""
    (x0, y0), (x1, y1) = ring[0], ring[1]
    ux, uy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    return x0 + 0.5 * ux + 0.5 * uy, y0 + 0.5 * uy - 0.5 * ux


def outlines(mask: NDArray[Any]) -> dict[int, list[Polygon]]:
    """The polygons of every instance (value above 0) of ``mask``, by id ascending.

    Raises:
        LimitExceededError: more than :data:`MAX_OUTLINE_EDGES` pixel edges.
    """
    edges = _edges(mask)
    if len(edges) > MAX_OUTLINE_EDGES:
        raise LimitExceededError(
            f"the outlines of this image have {len(edges)} pixel edges; at most "
            f"{MAX_OUTLINE_EDGES} are traced"
        )
    if not len(edges):
        return {}
    edges = edges[np.argsort(edges[:, 0], kind="stable")]
    ids, first = np.unique(edges[:, 0], return_index=True)
    out = {}
    for number, start, end in zip(ids, first, np.append(first[1:], len(edges)), strict=True):
        rings = _rings([(x, y, d) for x, y, d in edges[start:end, 1:].tolist()])
        areas = [_twice_area(r) for r in rings]
        # clockwise on the image (area above 0) goes round pixels, the other way round a hole
        polygons = [Polygon(r, []) for r, a in zip(rings, areas, strict=True) if a > 0]
        sizes = [a for a in areas if a > 0]
        for ring, area in zip(rings, areas, strict=True):
            if area < 0:
                x, y = _beside(ring)
                owner = min(
                    (i for i, p in enumerate(polygons) if _contains(p.outer, x, y)),
                    key=sizes.__getitem__,
                )
                polygons[owner].holes.append(ring)
        out[int(number)] = polygons
    return out
