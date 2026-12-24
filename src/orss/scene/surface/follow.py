"""Cover that follows terrain: wetness, slope and height grids, the rank of a point among them,
and the mixing of that rank with a ramp's noise (docs/science/physics/terrain-cover.md).

The wetness index is ``ln(a / tan(beta))`` (Beven and Kirkby, Hydrological Sciences Bulletin
24, 43-69, 1979, doi:10.1080/02626667909491834): ``a`` is the area draining through a unit
length of contour and ``tan(beta)`` the local slope. Flow from a cell is shared between all its
lower neighbours in proportion to the slope to each (the multiple flow direction of Quinn,
Beven, Chevallier and Planchon, Hydrological Processes 5, 59-79, 1991, and of Freeman,
Computers & Geosciences 17, 413-422, 1991, with an exponent of 1).
"""

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve_triangular

from orss.errors import InvalidSurfaceParameterError
from orss.geo import HeightGrid
from orss.scene.surface._common import CHUNK_POINTS, FloatArray, as_points, require
from orss.scene.surface.noise import derive_seed, uniform_noise

QUANTITIES = ("wetness", "slope", "height")

MIN_TAN_SLOPE = 1e-3
"""The least slope in the wetness index: 1 in 1000. A level cell has no ``ln(a / 0)``."""

MAX_STRENGTH = 0.8

_EDGE_CELLS = 4.0
"""Outside ``rank_box_m`` the terrain's weight falls to 0 at the grid's edge over this many
cells."""

LEVEL_AREA_M2 = 10_000.0
"""Exactly level ground of this area or more (the sea and lakes of a flattened elevation file)
is left out of the ranking and keeps its noise."""

_SAMPLES = 1 << 20
"""Points (about, at least one per cell) whose values make the distribution that ranks."""

_EAST_NORTH = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _view(values: FloatArray, down: int, right: int) -> FloatArray:
    """``values`` of the neighbour ``(row + down, col + right)`` of each cell, NaN off the grid."""
    out = np.full(values.shape, np.nan)
    rows, cols = values.shape
    out[max(-down, 0) : rows - max(down, 0), max(-right, 0) : cols - max(right, 0)] = values[
        max(down, 0) : rows - max(-down, 0), max(right, 0) : cols - max(-right, 0)
    ]
    return out


def _difference(z: FloatArray, down: int, right: int, cell_m: float) -> FloatArray:
    """The derivative along one axis: central, one-sided beside a missing cell or the edge,
    0 where neither neighbour is there, NaN at a missing cell."""
    ahead, behind = _view(z, down, right), _view(z, -down, -right)
    has_ahead, has_behind = np.isfinite(ahead), np.isfinite(behind)
    span = cell_m * (has_ahead.astype(np.float64) + has_behind)
    rise = np.where(has_ahead, ahead, z) - np.where(has_behind, behind, z)
    out = np.divide(rise, span, out=np.zeros_like(z), where=span > 0)
    return np.where(np.isfinite(z), out, np.nan)


def tan_slope_grid(elevation_m: FloatArray, cell_m: float) -> FloatArray:
    """The tangent of the slope at each cell, from central differences.

    Args:
        elevation_m: ``(rows, cols)``, row 0 south, NaN where missing.
        cell_m: spacing of the cells, metres.

    Returns:
        ``hypot(dz/dx, dz/dy)``, dimensionless; NaN at a missing cell. At the grid's edge and
        beside a missing cell the difference is one-sided.
    """
    z = np.asarray(elevation_m, dtype=np.float64)
    return np.asarray(
        np.hypot(_difference(z, 0, 1, cell_m), _difference(z, 1, 0, cell_m)), np.float64
    )


def _drop(z: FloatArray, down: int, right: int) -> FloatArray:
    """``drop / distance`` of each cell to its neighbour, 0 where that is not lower."""
    out = np.fmax((z - _view(z, down, right)) / math.hypot(down, right), 0.0)  # NaN: none
    return np.asarray(out, np.float64)


def _rise(z: FloatArray, down: int, right: int) -> FloatArray:
    """``rise / distance`` of each cell's neighbour over it, 0 where that is not higher."""
    out = np.fmax((_view(z, down, right) - z) / math.hypot(down, right), 0.0)  # NaN: none
    return np.asarray(out, np.float64)


def _receives(z: FloatArray, order: npt.NDArray[np.int32], place: npt.NDArray[np.int32]) -> Any:
    """The lower triangular matrix with a row and column for each cell, highest first: 1 on the
    diagonal, and minus the share that the column's cell gives the row's. It is filled in place
    in its compressed form, to hold nothing else of its size."""
    cols = z.shape[1]
    n = z.size
    total = np.zeros(z.shape)
    count = np.ones(n, np.int32)  # the cell itself, and one for each higher neighbour
    for down, right in _EAST_NORTH:
        total += _drop(z, down, right)
        # where there is no neighbour the ground is taken to fall on as it falls from the
        # opposite one, and that share of the water leaves the grid
        away = np.isnan(_view(z, down, right))
        total += np.where(away, _rise(z, -down, -right), 0.0)
        count += (_view(z, down, right) > z).ravel()[order]
    ends = np.zeros(n + 1, np.int32)
    np.cumsum(count, out=ends[1:])
    del count
    columns = np.empty(int(ends[-1]), np.int32)
    values = np.empty(int(ends[-1]))
    free = ends[:-1].copy()  # the next free entry of each row
    columns[free] = np.arange(n, dtype=np.int32)
    values[free] = 1.0
    free += 1
    for down, right in _EAST_NORTH:
        higher = _view(z, down, right)
        drop = np.fmax((higher - z) / math.hypot(down, right), 0.0).ravel()
        here = np.flatnonzero(drop > 0)
        giver = here + down * cols + right
        at = free[place[here]]
        columns[at] = place[giver]
        values[at] = -drop[here] / total.ravel()[giver]
        free[place[here]] += 1
    matrix = sparse.csr_array((values, columns, ends), shape=(n, n))
    matrix.sort_indices()
    return matrix


def specific_area_m(elevation_m: FloatArray, cell_m: float) -> FloatArray:
    """The area draining through each cell per unit length of contour, ``a``, metres.

    Each cell gives the area that has collected in it, itself included, to all its lower
    neighbours in proportion to ``drop / distance``; ``a`` is that area divided by ``cell_m``.
    A cell without a lower neighbour (a pit, a level area) keeps what it has. At the grid's edge
    and beside missing cells, the neighbour that is not there is taken to lie as far below as
    the opposite one lies above, and its share leaves the grid. Water from beyond the grid or
    from missing cells is not known, so ``a`` is too small downhill of an edge. Valid for any
    elevation grid; cells that are level with each other pass nothing between them. The work and
    memory grow with the number of cells (and the sort of their heights).
    """
    z = np.asarray(elevation_m, dtype=np.float64)
    rows, cols = z.shape
    n = z.size
    # cells from the highest down: what a cell receives comes from earlier ones
    order = np.argsort(-np.nan_to_num(z, nan=-np.inf), axis=None, kind="stable").astype(np.int32)
    place = np.empty(n, np.int32)
    place[order] = np.arange(n, dtype=np.int32)
    matrix = _receives(z, order, place)
    del place
    # the diagonal is 1 and the matrix is this function's own, so it is solved without a copy
    area = spsolve_triangular(
        matrix,
        np.full(n, cell_m**2),
        lower=True,
        overwrite_A=True,
        overwrite_b=True,
        unit_diagonal=True,
    )
    del matrix
    out = np.empty(n)
    out[order] = area
    return np.where(np.isfinite(z), out.reshape(rows, cols) / cell_m, np.nan)


def wetness_grid(elevation_m: FloatArray, cell_m: float) -> FloatArray:
    """The topographic wetness index ``ln(a / tan(beta))`` of each cell, ``a`` in metres.

    ``tan(beta)`` is :func:`tan_slope_grid`, at least :data:`MIN_TAN_SLOPE`; ``a`` is
    :func:`specific_area_m`. A closed hollow (all eight neighbours there
    and higher) holds what comes to it and takes the largest index of the grid. Level ground is
    wet as far as its area and the floor on the slope say. NaN at missing cells.
    Reference: Beven and Kirkby (1979).
    """
    z = np.asarray(elevation_m, dtype=np.float64)
    area = specific_area_m(z, cell_m)
    with np.errstate(invalid="ignore"):
        out = np.log(area / np.maximum(tan_slope_grid(z, cell_m), MIN_TAN_SLOPE))
    del area
    higher = np.ones(z.shape, bool)
    for down, right in _EAST_NORTH:
        higher &= _view(z, down, right) > z  # false where there is none
    hollow = higher & np.isfinite(z)
    if hollow.any():
        out[hollow] = np.nanmax(out)
    return np.asarray(out, np.float64)


def level_areas(elevation_m: FloatArray, cell_m: float) -> npt.NDArray[np.bool_]:
    """The cells of exactly level ground of :data:`LEVEL_AREA_M2` or more, shores included.

    A cell is inside level ground where all its neighbours have exactly its height. Connected
    (8 ways) inner cells count together; an area of at least 9 of them that covers
    :data:`LEVEL_AREA_M2` is level, with the ring of cells round it.
    """
    z = np.asarray(elevation_m, dtype=np.float64)
    inner = np.isfinite(z)
    for down, right in _EAST_NORTH:
        other = _view(z, down, right)
        inner &= np.isnan(other) | (other == z)
    square = np.ones((3, 3), bool)
    labels, _ = ndimage.label(inner, structure=square)
    size = np.bincount(labels.ravel())
    large = size >= max(9.0, LEVEL_AREA_M2 / cell_m**2)
    large[0] = False
    out = ndimage.binary_dilation(large[labels], structure=square)
    return np.asarray(out & np.isfinite(z), np.bool_)


def quantity_grid(heights: HeightGrid, quantity: str) -> FloatArray:
    """``wetness``, ``slope`` (degrees) or ``height`` (metres above the datum) on ``heights``."""
    require(quantity in QUANTITIES, "quantity", f"must be one of {QUANTITIES}, got {quantity!r}")
    z = heights.elevation_m
    if quantity == "height":
        return z
    if quantity == "slope":
        return np.asarray(np.degrees(np.arctan(tan_slope_grid(z, heights.cell_m))), np.float64)
    return wetness_grid(z, heights.cell_m)


@dataclass(frozen=True, eq=False)
class TerrainQuantity:
    """One quantity of the terrain at world positions, and where a value stands among all of it.

    Values are read bilinearly from the cells; more than half a cell outside the grid, and
    within one cell of a missing post, there is none (NaN). The rank of a value is the fraction
    of the ranked ground that lies below it: the cells with a value, inside ``rank_box_m``
    (``x0, y0, x1, y1``) where given, without the ``level`` ones. So the rank of a point drawn
    uniformly on that ground is uniform on [0, 1].
    """

    values: FloatArray
    """``(rows, cols)``, row 0 south."""
    x0_m: float
    y0_m: float
    cell_m: float
    level: npt.NDArray[np.bool_] | None = None
    """:func:`level_areas`."""
    rank_box_m: tuple[float, float, float, float] | None = None

    def at(self, points_m: npt.ArrayLike) -> FloatArray:
        """The value at each point, shape ``(n,)``."""
        points = as_points(points_m)
        rows, cols = self.values.shape
        col = (points[:, 0] - self.x0_m) / self.cell_m
        row = (points[:, 1] - self.y0_m) / self.cell_m
        outside = (col < -0.5) | (col > cols - 0.5) | (row < -0.5) | (row > rows - 0.5)
        found = self._read(np.clip(row, 0, rows - 1), np.clip(col, 0, cols - 1))
        return np.where(outside, np.nan, found)

    def within(self, points_m: npt.ArrayLike) -> FloatArray:
        """The share of its weight the terrain keeps at each point: 1 on the ranked ground,
        and everywhere on a grid without ``rank_box_m`` (no picture reaches past its file);
        outside the box it falls to 0 half a cell beyond the grid, over four cells."""
        points = as_points(points_m)
        if self.rank_box_m is None:
            return np.ones(len(points))
        rows, cols = self.values.shape
        col = (points[:, 0] - self.x0_m) / self.cell_m
        row = (points[:, 1] - self.y0_m) / self.cell_m
        depth = np.minimum(np.minimum(col, cols - 1 - col), np.minimum(row, rows - 1 - row))
        fade = np.clip((depth + 0.5) / (_EDGE_CELLS + 0.5), 0.0, 1.0)
        x0, y0, x1, y1 = self.rank_box_m
        x, y = points[:, 0], points[:, 1]
        ranked = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        return np.asarray(np.where(ranked, 1.0, fade), np.float64)

    def levelness(self, points_m: npt.ArrayLike) -> FloatArray:
        """How much of level ground each point is, 0 to 1: :attr:`level`, read bilinearly."""
        points = as_points(points_m)
        if self.level is None:
            return np.zeros(len(points))
        rows, cols = self.level.shape
        col = np.clip((points[:, 0] - self.x0_m) / self.cell_m, 0, cols - 1)
        row = np.clip((points[:, 1] - self.y0_m) / self.cell_m, 0, rows - 1)
        return self._read(row, col, self.level)

    def _read(
        self, row: FloatArray, col: FloatArray, grid: npt.NDArray[Any] | None = None
    ) -> FloatArray:
        values = self.values if grid is None else grid
        rows, cols = values.shape
        r = np.minimum(row.astype(np.int64), max(rows - 2, 0))
        c = np.minimum(col.astype(np.int64), max(cols - 2, 0))
        r1, c1 = np.minimum(r + 1, rows - 1), np.minimum(c + 1, cols - 1)
        tx, ty = col - c, row - r
        flat = values.ravel()

        def mix(a: FloatArray, b: FloatArray, t: FloatArray) -> FloatArray:
            # exact where both are equal; a missing value matters only where it has a weight
            return np.where(t <= 0, a, np.where(t >= 1, b, a + t * (b - a)))

        def take(at: npt.NDArray[np.int64]) -> FloatArray:
            return np.asarray(flat.take(at), np.float64)

        low = mix(take(r * cols + c), take(r * cols + c1), tx)
        high = mix(take(r1 * cols + c), take(r1 * cols + c1), tx)
        return mix(low, high, ty)

    @cached_property
    def _distribution(self) -> FloatArray:
        """Sorted values at points spread evenly over the grid's cells."""
        rows, cols = self.values.shape
        first_row, last_row, first_col, last_col = 0, rows - 1, 0, cols - 1
        if self.rank_box_m is not None:
            x0, y0, x1, y1 = self.rank_box_m

            def index(at: float, start: float, last: int) -> int:
                return min(max(round((at - start) / self.cell_m), 0), last)

            first_col, last_col = index(x0, self.x0_m, cols - 1), index(x1, self.x0_m, cols - 1)
            first_row, last_row = index(y0, self.y0_m, rows - 1), index(y1, self.y0_m, rows - 1)
        high, wide = max(last_row - first_row, 1), max(last_col - first_col, 1)
        cells = high * wide
        each = max(1, _SAMPLES // cells)
        number = np.arange(1, cells * each + 1, dtype=np.float64)
        # an additive recurrence with the plastic number's powers spreads points over a cell
        plastic = 1.32471795724474602596
        tx = np.mod(number / plastic, 1.0)
        ty = np.mod(number / plastic**2, 1.0)
        cell = np.repeat(np.arange(cells), each)
        row = np.minimum(first_row + cell // wide + ty, rows - 1)
        col = np.minimum(first_col + cell % wide + tx, cols - 1)
        found = []
        for start in range(0, len(row), CHUNK_POINTS):
            sel = slice(start, start + CHUNK_POINTS)
            values = self._read(row[sel], col[sel])
            ranked = np.isfinite(values)
            if self.level is not None:
                ranked &= self._read(row[sel], col[sel], self.level) <= 0
            found.append(values[ranked])
        out = np.sort(np.concatenate(found))
        out.setflags(write=False)
        return out

    @property
    def varies(self) -> bool:
        """Whether the quantity differs from place to place (more than rounding does)."""
        found = self._distribution
        if not len(found):
            return False
        return bool(found[-1] - found[0] > 1e-9 * max(1.0, abs(float(found[-1]))))

    def ranks(self, values: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The fraction of the ground below each value and at or below it (they differ where
        much of the ground has one value). NaN values give 0 and 0."""
        found = self._distribution
        clean = np.nan_to_num(values, nan=-np.inf)
        below = np.searchsorted(found, clean, side="left") / len(found)
        upto = np.searchsorted(found, clean, side="right") / len(found)
        return np.asarray(below, np.float64), np.asarray(upto, np.float64)


def mixing_weight(strength: float) -> float:
    """The weight ``t`` of the rank in ``t r + (1 - t) u`` whose uniform mapping has correlation
    ``strength`` with ``r``.

    With ``r`` and ``u`` independent and uniform on [0, 1], ``F`` the distribution function of
    ``w = t r + (1 - t) u`` and ``v = F(w)``, the Pearson correlation of ``v`` with ``r`` is
    ``L - 3 L**2 / 10`` for ``t <= 1/2`` with ``L = t / (1 - t)``, and
    ``1 - L**2 / 2 + L**3 / 5`` for ``t > 1/2`` with ``L = (1 - t) / t`` (derived in the note).

    Args:
        strength: 0 to 0.8, dimensionless.
    """
    require(0.0 <= strength <= MAX_STRENGTH, "strength", "must be from 0 to 0.8")
    if strength <= 0.7:
        ratio = (1.0 - math.sqrt(1.0 - 1.2 * strength)) / 0.6
        return ratio / (1.0 + ratio)
    low, high = 0.0, 1.0  # the correlation falls as the ratio rises
    for _ in range(100):
        ratio = 0.5 * (low + high)
        if 1.0 - ratio**2 / 2.0 + ratio**3 / 5.0 > strength:
            low = ratio
        else:
            high = ratio
    return 1.0 / (1.0 + ratio)


def mix_uniform(u: FloatArray, r: FloatArray, t: float | FloatArray) -> FloatArray:
    """``F(t r + (1 - t) u)`` with ``F`` the distribution function of that sum of independent
    uniforms (a trapezium), so the result is uniform on [0, 1] again.

    ``F(w) = w**2 / (2 a b)`` for ``w < a``, ``(w - a/2) / b`` up to ``b`` and
    ``1 - (1 - w)**2 / (2 a b)`` above, with ``a = min(t, 1 - t)`` and ``b = max``.
    """
    weight = np.asarray(t, dtype=np.float64)
    a, b = np.minimum(weight, 1.0 - weight), np.maximum(weight, 1.0 - weight)
    w = weight * r + (1.0 - weight) * u
    # a is 0 only where t is 0 or 1, and then every w lies between a and b
    twice = np.where(a > 0, 2.0 * a * b, 1.0)
    low = w * w / twice
    high = 1.0 - (1.0 - w) ** 2 / twice
    out = np.where(w < a, low, np.where(w <= b, (w - a / 2.0) / b, high))
    return np.asarray(np.clip(out, 0.0, 1.0), np.float64)


@dataclass(frozen=True, eq=False)
class Follow:
    """A ramp's noise drawn towards the rank of a terrain quantity.

    The ramp runs from the greenest (place 0) to the barest, so wet ground goes to low places
    (``wetness``) and steep or high ground to high ones (``slope``, ``height``).
    """

    terrain: TerrainQuantity
    quantity: str
    strength: float
    seed: int
    scales_m: tuple[float, ...]

    def places(self, points_m: FloatArray, u: FloatArray) -> FloatArray:
        """The ramp places ``u`` of the noise, mixed with the terrain at the points; where the
        terrain is missing or level (:func:`level_areas`), ``u`` as it was, with the weight of
        the terrain falling to 0 over the cell at the shore."""
        t = mixing_weight(self.strength) * (1.0 - self.terrain.levelness(points_m))
        t = t * self.terrain.within(points_m)  # no seam where the grid ends
        values = self.terrain.at(points_m)
        below, upto = self.terrain.ranks(values)
        rank = below.copy()
        wide = np.flatnonzero((upto - below > 1e-3) & np.isfinite(values))
        if len(wide):
            # ground of one value takes its share of the ranks in no order of its own
            spread = uniform_noise(points_m[wide], derive_seed(self.seed, 801), self.scales_m)
            rank[wide] += (upto - below)[wide] * spread
        if self.quantity == "wetness":
            rank = 1.0 - rank
        out = mix_uniform(u, np.clip(rank, 0.0, 1.0), t)
        return np.where(np.isfinite(values), out, u)


@dataclass(frozen=True, eq=False)
class TerrainBand:
    """Coverage 0 at ``start``, 1 at ``stop``, linear between; a hard edge when they are equal.

    ``start`` above ``stop`` gives the falling one. For ``wetness`` the two are ranks (0 the
    driest ground, 1 the wettest); else degrees of slope or metres of height. Coverage is 0
    where the terrain is missing, and for ``wetness`` on level ground (:func:`level_areas`).
    """

    terrain: TerrainQuantity
    quantity: str
    start: float
    stop: float

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """See :class:`~orss.scene.surface.CoverageField`."""
        points = as_points(points_m)
        values = self.terrain.at(points)
        found = np.isfinite(values)
        if self.quantity == "wetness":
            below, upto = self.terrain.ranks(values)
            values = 0.5 * (below + upto)
        if self.start == self.stop:
            out = (values >= self.stop).astype(np.float64)
        else:
            out = np.clip((values - self.start) / (self.stop - self.start), 0.0, 1.0)
        if self.quantity == "wetness":
            out = out * (1.0 - self.terrain.levelness(points))
        return np.asarray(np.where(found, np.nan_to_num(out), 0.0), np.float64)


@dataclass
class TerrainFields:
    """The terrain quantities of one scene, each worked out when first asked for."""

    heights: HeightGrid | None
    _found: dict[str, TerrainQuantity] = field(default_factory=dict)

    @cached_property
    def _level(self) -> npt.NDArray[np.bool_] | None:
        assert self.heights is not None  # noqa: S101 - asked for by quantity
        found = level_areas(self.heights.elevation_m, self.heights.cell_m)
        return found if found.any() else None

    def quantity(self, name: str) -> TerrainQuantity:
        """The quantity ``name`` on the scene's elevation grid.

        Raises:
            InvalidSurfaceParameterError: no elevation grid was given.
        """
        if self.heights is None:
            raise InvalidSurfaceParameterError(
                "terrain",
                "needs the scene's elevation model: ground.type must be 'terrain' and the "
                "terrain loaded with orss.scene.terrain.load_terrain",
            )
        if name not in self._found:
            h = self.heights
            self._found[name] = TerrainQuantity(
                quantity_grid(h, name), h.x0_m, h.y0_m, h.cell_m, self._level, h.rank_box_m
            )
        return self._found[name]
