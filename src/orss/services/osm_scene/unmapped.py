"""What the ground is where the map says nothing. All of it is assumed.

The mapped layers and the buildings are drawn on a raster, then every other cell is one of:

* a gap, up to ``GAP_M`` wide between paving and a building or enclosed by paving: it takes the
  paving beside it;
* a yard, near a commercial building;
* a garden, near any other building;
* else it is left to the base of the ground (rough grass with bare patches).

The cells of a kind become rectangles, which lie under everything mapped.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from orss.osm.features import Building
from orss.services.osm_scene import assumptions, geometry

PAVING = frozenset(["asphalt", "concrete", "concrete_paver", "brick_paver", "cobble", "gravel"])
_MOST_CELLS_ACROSS = 2000
_SPECK = 4
_FREE, _PAVED, _BUILT, _OTHER = 0, 1, 2, 3
Bools = npt.NDArray[np.bool_]
Rectangle = tuple[float, float, float, float]


@dataclass(frozen=True)
class Raster:
    """Cells of ``cell_m`` from ``(x0, y0)``; row 0 is the southern one."""

    x0: float
    y0: float
    cell_m: float
    rows: int
    columns: int

    @classmethod
    def over(cls, rect_m: Rectangle, cell_m: float) -> "Raster":
        x0, y0, x1, y1 = rect_m
        cell = max(cell_m, max(x1 - x0, y1 - y0) / _MOST_CELLS_ACROSS)
        return cls(x0, y0, cell, math.ceil((y1 - y0) / cell), math.ceil((x1 - x0) / cell))

    def _window(self, box: Rectangle) -> tuple[slice, slice, npt.NDArray[Any], npt.NDArray[Any]]:
        """The cells whose centres may lie in ``box``, and their centres."""
        c = self.cell_m
        i0 = max(math.floor((box[1] - self.y0) / c), 0)
        i1 = min(math.ceil((box[3] - self.y0) / c), self.rows)
        j0 = max(math.floor((box[0] - self.x0) / c), 0)
        j1 = min(math.ceil((box[2] - self.x0) / c), self.columns)
        ys = self.y0 + (np.arange(i0, max(i0, i1)) + 0.5) * c
        xs = self.x0 + (np.arange(j0, max(j0, j1)) + 0.5) * c
        gx, gy = np.meshgrid(xs, ys)
        return slice(i0, max(i0, i1)), slice(j0, max(j0, j1)), gx, gy

    def polygon(self, rings: Sequence[Sequence[Sequence[float]]]) -> tuple[slice, slice, Bools]:
        """The cells inside the first ring and outside the others (even-odd)."""
        i, j, gx, gy = self._window(geometry.bounds(rings[0]))
        found = np.zeros(gx.shape, bool)
        for ring in rings:
            for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True):
                if ay != by:
                    found ^= ((ay > gy) != (by > gy)) & (
                        gx < ax + (gy - ay) * (bx - ax) / (by - ay)
                    )
        return i, j, found

    def line(
        self, points: Sequence[Sequence[float]], width_m: float
    ) -> list[tuple[slice, slice, Bools]]:
        """The cells within half the width of the line, segment by segment."""
        half = width_m / 2
        out = []
        for a, b in itertools.pairwise(points):
            x0, x1 = sorted((a[0], b[0]))
            y0, y1 = sorted((a[1], b[1]))
            i, j, gx, gy = self._window((x0 - half, y0 - half, x1 + half, y1 + half))
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = dx * dx + dy * dy or 1.0
            t = np.clip(((gx - a[0]) * dx + (gy - a[1]) * dy) / length, 0.0, 1.0)
            out.append((i, j, np.hypot(gx - a[0] - t * dx, gy - a[1] - t * dy) <= half))
        return out

    def rectangles(self, cells: Bools, hidden: Bools) -> list[list[list[float]]]:
        """Rectangles covering ``cells``; they may also cover ``hidden`` ones, which are
        painted over. Specks under ``_SPECK`` cells are left out."""
        labels, count = ndimage.label(cells)
        if not count:
            return []
        need = cells & (np.bincount(labels.ravel())[labels] >= _SPECK)
        allowed = cells | hidden
        c = self.cell_m
        out = []
        for i, j in np.argwhere(need):
            if not need[i, j]:
                continue
            # as far as possible along the row, then up while the whole span may be covered
            stop = np.flatnonzero(~allowed[i, j:])
            j1 = int(j + stop[0]) if stop.size else self.columns
            stop = np.flatnonzero(~allowed[i, :j])
            j0 = int(stop[-1]) + 1 if stop.size else 0
            i1 = i + 1
            while i1 < self.rows and allowed[i1, j0:j1].all():
                i1 += 1
            rows, columns = np.nonzero(need[i:i1, j0:j1])
            x0, x1 = (
                geometry.mm(self.x0 + (j0 + k) * c) for k in (columns.min(), columns.max() + 1)
            )
            y0, y1 = (geometry.mm(self.y0 + (i + k) * c) for k in (rows.min(), rows.max() + 1))
            need[i:i1, j0:j1] = False
            out.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return out


@dataclass(frozen=True)
class Painted:
    """One mapped layer: its role (``None`` for a mix) and its mask."""

    role: str | None
    mask: dict[str, Any]


@dataclass(frozen=True)
class Unmapped:
    raster: Raster
    gaps: dict[str, Bools]
    """By the paving they take."""
    yards: Bools
    gardens: Bools
    hidden: Bools
    """Cells under something mapped."""


def classify(
    rect_m: Rectangle,
    cell_m: float,
    painted: Sequence[Painted],
    buildings: Sequence[Building],
    commercial: Sequence[bool],
) -> Unmapped:
    """``painted`` in painting order; ``commercial`` says which of ``buildings`` are."""
    raster = Raster.over(rect_m, cell_m)
    shape = (raster.rows, raster.columns)
    cover = np.zeros(shape, np.int8)
    role = np.zeros(shape, np.int16)
    roles: list[str] = []
    for layer in painted:
        code = _PAVED if layer.role in PAVING else _OTHER
        number = 0
        if layer.role is not None and code == _PAVED:
            if layer.role not in roles:
                roles.append(layer.role)
            number = roles.index(layer.role)
        found = [
            raster.polygon([area["outer_m"], *area.get("holes_m", [])])
            for area in layer.mask.get("areas", [])
        ]
        for line in layer.mask.get("lines", []):
            found += raster.line(line["points_m"], line["width_m"])
        for i, j, cells in found:
            cover[i, j][cells] = code
            role[i, j][cells] = number
    near_commerce = np.zeros(shape, bool)
    for building, business in zip(buildings, commercial, strict=True):
        for polygon in building.polygons:
            outer = geometry.clean_ring(polygon.outer)
            if len(outer) < 3:
                continue
            i, j, cells = raster.polygon([outer, *map(geometry.clean_ring, polygon.holes)])
            cover[i, j][cells] = _BUILT
            if business:
                near_commerce[i, j] |= cells

    free = cover == _FREE
    built = cover == _BUILT
    paved = cover == _PAVED
    to_building = _distance(built, raster.cell_m)
    gap = np.zeros(shape, bool)
    nearest = np.zeros(shape, np.int16)
    if paved.any():
        to_paving, at = ndimage.distance_transform_edt(
            ~paved, sampling=raster.cell_m, return_indices=True
        )
        nearest = role[at[0], at[1]]
        gap = _enclosed(free, paved, built, to_paving <= assumptions.GAP_M.value / 2)
        if built.any():
            _, wall = ndimage.distance_transform_edt(
                ~built, sampling=raster.cell_m, return_indices=True
            )
            rows, columns = np.indices(shape)
            towards_paving = np.stack([at[0] - rows, at[1] - columns])
            towards_wall = np.stack([wall[0] - rows, wall[1] - columns])
            # between: the two lie in clearly different directions, not one behind the other
            lengths = np.hypot(*towards_paving) * np.hypot(*towards_wall)
            between = (towards_paving * towards_wall).sum(axis=0) <= 0.3 * lengths
            gap |= free & between & (to_paving + to_building <= assumptions.GAP_M.value)
    rest = free & ~gap
    yards = rest & (_distance(near_commerce, raster.cell_m) <= assumptions.YARD_M.value)
    gardens = rest & ~yards & (to_building <= assumptions.GARDEN_M.value)
    gaps = {name: gap & (nearest == n) for n, name in enumerate(roles)}
    return Unmapped(raster, {k: v for k, v in gaps.items() if v.any()}, yards, gardens, ~free)


def _distance(cells: Bools, cell_m: float) -> npt.NDArray[np.float64]:
    if not cells.any():
        return np.full(cells.shape, np.inf)
    return np.asarray(ndimage.distance_transform_edt(~cells, sampling=cell_m), np.float64)


def _enclosed(free: Bools, paved: Bools, built: Bools, narrow: Bools) -> Bools:
    """The free regions that touch only paving and buildings, paving among them, nowhere
    farther than ``narrow`` from the paving and clear of the edge of the raster."""
    labels, count = ndimage.label(free)
    if not count:
        return np.zeros(free.shape, bool)
    bad = np.zeros(count + 1, bool)
    by_paving = np.zeros(count + 1, bool)
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        bad[edge] = True
    bad[labels[free & ~narrow]] = True
    for axis in (0, 1):
        for step in (1, -1):
            beside = np.roll(labels, step, axis)  # the edges of the raster are refused above
            bad[beside[~free & ~paved & ~built]] = True
            by_paving[beside[paved]] = True
    good = by_paving & ~bad
    good[0] = False
    return np.asarray(good[labels], bool)
