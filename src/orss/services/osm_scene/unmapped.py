"""What the ground is where the map says nothing. All of it is assumed.

The mapped layers and the buildings are drawn on a raster, then every other cell is one of:

* a gap, up to ``GAP_M`` wide between paving and a building that is not a house, or enclosed
  by paving: it takes the paving beside it;
* a yard, near a commercial building;
* a garden, near any other building;
* else it is left to the base of the ground (rough grass with bare patches).

The cells of a kind become smoothed outlines, which lie under everything mapped.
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
from orss.scene.polygon import PolygonError, make_polygon
from orss.services.osm_scene import assumptions, geometry

PAVING = frozenset(["asphalt", "concrete", "concrete_paver", "brick_paver", "cobble", "gravel"])
_MOST_CELLS_ACROSS = 2000
_SPECK = 4
_FREE, PAVED, _BUILT, OTHER = 0, 1, 2, 3
Bools = npt.NDArray[np.bool_]
Rectangle = tuple[float, float, float, float]
Ring = list[tuple[float, float]]
Shape = tuple[Ring, list[Ring]]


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

    def window(self, box: Rectangle) -> tuple[slice, slice, npt.NDArray[Any], npt.NDArray[Any]]:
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
        """The cells inside the first ring and outside the others (even-odd).

        A scanline fill: each edge is visited once for each row it crosses, not once for each
        cell of the window."""
        i, j, gx, gy = self.window(geometry.bounds(rings[0]))
        rows, columns = gx.shape
        if not rows or not columns:
            return i, j, np.zeros(gx.shape, bool)
        xs, ys = gx[0], gy[:, 0]
        at_row, before = [], []
        for ring in rings:
            for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True):
                low, high = np.searchsorted(ys, (min(ay, by), max(ay, by)))
                if high > low:  # rows with min(ay, by) <= y < max(ay, by)
                    x = ax + (ys[low:high] - ay) * (bx - ax) / (by - ay)
                    at_row.append(np.arange(low, high))
                    before.append(np.searchsorted(xs, x))  # the columns left of the crossing
        if not at_row:
            return i, j, np.zeros(gx.shape, bool)
        row = np.concatenate(at_row)
        width = columns + 1
        counts = np.bincount(row * width + np.concatenate(before), minlength=rows * width)
        upto = np.cumsum(counts.reshape(rows, width), axis=1)
        return i, j, np.asarray((upto[:, -1:] - upto[:, :-1]) % 2 == 1, bool)

    def line(
        self, points: Sequence[Sequence[float]], width_m: float
    ) -> list[tuple[slice, slice, Bools]]:
        """The cells within half the width of the line, segment by segment."""
        half = width_m / 2
        out = []
        for a, b in itertools.pairwise(points):
            x0, x1 = sorted((a[0], b[0]))
            y0, y1 = sorted((a[1], b[1]))
            i, j, gx, gy = self.window((x0 - half, y0 - half, x1 + half, y1 + half))
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = dx * dx + dy * dy or 1.0
            t = np.clip(((gx - a[0]) * dx + (gy - a[1]) * dy) / length, 0.0, 1.0)
            out.append((i, j, np.hypot(gx - a[0] - t * dx, gy - a[1] - t * dy) <= half))
        return out

    def cover(self, painted: Sequence["Painted"]) -> "Cover":
        """What each cell shows of the mapped layers, taken in painting order."""
        shape = (self.rows, self.columns)
        code = np.zeros(shape, np.int8)
        role = np.zeros(shape, np.int16)
        roles: list[str] = []
        for layer in painted:
            kind = PAVED if layer.role in PAVING else OTHER
            number = 0
            if layer.role is not None and kind == PAVED:
                if layer.role not in roles:
                    roles.append(layer.role)
                number = roles.index(layer.role)
            found = [
                self.polygon([area["outer_m"], *area.get("holes_m", [])])
                for area in layer.mask.get("areas", [])
            ]
            for line in layer.mask.get("lines", []):
                found += self.line(line["points_m"], line["width_m"])
            for i, j, cells in found:
                code[i, j][cells] = kind
                role[i, j][cells] = number
        return Cover(code, role, roles)

    def code(self, cover: "Cover", x: float, y: float) -> int:
        """The code of the cell at a point, free outside."""
        i = math.floor((y - self.y0) / self.cell_m)
        j = math.floor((x - self.x0) / self.cell_m)
        if not (0 <= i < self.rows and 0 <= j < self.columns):
            return _FREE
        return int(cover.codes[i, j])

    def code_of(self, values: npt.NDArray[Any], at: Sequence[float]) -> int:
        """The value of the cell at a point, 0 outside."""
        i = math.floor((at[1] - self.y0) / self.cell_m)
        j = math.floor((at[0] - self.x0) / self.cell_m)
        if not (0 <= i < self.rows and 0 <= j < self.columns):
            return 0
        return int(values[i, j])

    def outlines(self, cells: Bools, hidden: Bools) -> list[Shape]:
        """Outlines with holes around ``cells``, smoothed: no stair steps.

        They reach one cell under ``hidden`` ones, so the edge against anything mapped is that
        thing's own. Elsewhere the outline runs through the middles of the cell edges and is
        then simplified. Specks under ``_SPECK`` cells are left out.
        """
        labels, count = ndimage.label(cells)
        if not count:
            return []
        cells = cells & (np.bincount(labels.ravel())[labels] >= _SPECK)
        grown = cells | (ndimage.binary_dilation(cells) & hidden)
        outers: list[npt.NDArray[np.float64]] = []
        holes: list[npt.NDArray[np.float64]] = []
        for loop in _boundaries(grown):
            (outers if _signed_area(loop) > 0 else holes).append(loop)
        found: list[tuple[npt.NDArray[np.float64], list[Ring]]] = [
            (loop, []) for loop in sorted(outers, key=_signed_area)
        ]
        for loop in holes:
            if -_signed_area(loop) < _SPECK:
                continue
            start = (loop[0] + loop[1]) / 2
            for outer, inner in found:  # the smallest around it first
                if geometry.inside((float(start[0]), float(start[1])), outer.tolist()):
                    inner.append(self._smooth(loop))
                    break
        return [(self._smooth(outer), inner) for outer, inner in found]

    def _smooth(self, loop: npt.NDArray[np.float64]) -> Ring:
        """A loop of unit cell edges as metres, stair steps turned into slopes."""
        middles = (loop + np.roll(loop, -1, axis=0)) / 2
        points = [
            (self.x0 + float(x) * self.cell_m, self.y0 + float(y) * self.cell_m) for x, y in middles
        ]
        closed = geometry.simplify(
            [[geometry.mm(x), geometry.mm(y)] for x, y in [*points, points[0]]],
            frozenset(),
            1.5 * self.cell_m,
        )[:-1]
        ring = [(float(x), float(y)) for x, y in closed]
        try:
            make_polygon(ring, [])
        except PolygonError:
            return [(geometry.mm(x), geometry.mm(y)) for x, y in points]
        return ring


def _signed_area(loop: npt.NDArray[np.float64]) -> float:
    """Positive for a loop with its cells on the left."""
    x, y = loop[:, 0], loop[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) / 2


def _boundaries(cells: Bools) -> list[npt.NDArray[np.float64]]:
    """The closed loops of unit edges between set and unset cells, as (column, row) corners,
    with the set cells on the left."""
    edge = np.pad(cells, 1)
    inner = edge[1:-1, 1:-1]
    starts: dict[tuple[int, int], list[tuple[int, int]]] = {}
    # beside (dy, dx) is unset: the edge runs from corner a to corner b of the cell
    for (dy, dx), a, b in (
        ((-1, 0), (0, 0), (1, 0)),
        ((0, 1), (1, 0), (1, 1)),
        ((1, 0), (1, 1), (0, 1)),
        ((0, -1), (0, 1), (0, 0)),
    ):
        rows, columns = np.nonzero(inner & ~edge[1 + dy : edge.shape[0] - 1 + dy,
                                                   1 + dx : edge.shape[1] - 1 + dx])  # fmt: skip
        for i, j in zip(rows.tolist(), columns.tolist(), strict=True):
            starts.setdefault((j + a[0], i + a[1]), []).append((j + b[0], i + b[1]))
    loops = []
    while starts:
        first = next(iter(starts))
        at, came = first, (0, 0)
        loop = []
        while True:
            options = starts[at]
            if len(options) > 1:  # two cells touch at a corner: turn left, keeping them apart
                options.sort(key=lambda p: came[0] * (p[1] - at[1]) - came[1] * (p[0] - at[0]))
            to = options.pop()
            if not options:
                del starts[at]
            loop.append(at)
            came, at = (to[0] - at[0], to[1] - at[1]), to
            if at == first:
                break
        loops.append(np.asarray(loop, np.float64))
    return loops


@dataclass(frozen=True)
class Cover:
    codes: npt.NDArray[np.int8]
    """``PAVED``, ``OTHER`` or 0 where nothing is mapped."""
    roles: npt.NDArray[np.int16]
    """Of paved cells: the index in ``names`` of the paving."""
    names: list[str]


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
    found_cover = raster.cover(painted)
    cover, role, roles = found_cover.codes, found_cover.roles, found_cover.names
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
    paved = cover == PAVED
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
    # where houses stand, what lies between a house and paving is its garden, not paving
    houses = built.copy()
    for building, business in zip(buildings, commercial, strict=True):
        if business:
            for polygon in building.polygons:
                outer = geometry.clean_ring(polygon.outer)
                if len(outer) >= 3:
                    i, j, cells = raster.polygon([outer])
                    houses[i, j][cells] = False
    gap &= ~(
        (_distance(houses, raster.cell_m) <= assumptions.GARDEN_M.value)
        & (_distance(near_commerce, raster.cell_m) > assumptions.YARD_M.value)
    )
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
