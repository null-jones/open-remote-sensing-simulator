"""Random shapes placed on a lattice: a Poisson process that is the same from any viewpoint.

The plane is cut into squares of side ``cell_m``. The number of items of a square and every
property of each item are hashes of the square's indices and the seed, so the items near a
point do not depend on which other points are asked for. The shapes near a world tile are
built once and kept (:class:`TileCache`): they are the ones any other query would build.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from orss.scene.surface._common import FloatArray, IntArray
from orss.scene.surface.noise import U64, derive_seed, lattice_hash, uniform_from_hash


@dataclass(frozen=True)
class Scattered:
    """Items: centres ``(m, 2)`` in metres and one hash per item for its properties."""

    centres_m: FloatArray
    hashes: U64

    def uniform(self, stream: int) -> FloatArray:
        """One value in [0, 1) per item; ``stream`` numbers from 1 are independent."""
        return uniform_from_hash(self.hashes, stream)


def _poisson_cdf(mean: float) -> FloatArray:
    top = int(mean + 8.0 * np.sqrt(mean) + 10)
    log_terms = np.empty(top)
    log_terms[0] = -mean
    for k in range(1, top):
        log_terms[k] = log_terms[k - 1] + np.log(mean / k)
    return np.asarray(np.cumsum(np.exp(log_terms)), dtype=np.float64)


def _unique_cells(cells: IntArray) -> IntArray:
    keys = cells[:, 0] * (1 << 32) + cells[:, 1] + (1 << 31)
    _, first = np.unique(keys, return_index=True)
    return cells[first]


def _cell_side(density_per_m2: float, reach_m: float) -> float:
    return float(max(reach_m, min(1.0 / np.sqrt(density_per_m2), 16.0 * reach_m)))


def scatter_near(points: FloatArray, seed: int, density_per_m2: float, reach_m: float) -> Scattered:
    """All items of a Poisson process of ``density_per_m2`` whose centre can be within
    ``reach_m`` of one of ``points``."""
    cell_m = _cell_side(density_per_m2, reach_m)
    own = _unique_cells(np.floor(points / cell_m).astype(np.int64))
    steps = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.int64)
    cells = _unique_cells((own[:, None, :] + steps[None, :, :]).reshape(-1, 2))
    return _items(cells, cell_m, seed, density_per_m2)


def scatter_box(
    low_m: FloatArray, high_m: FloatArray, seed: int, density_per_m2: float, reach_m: float
) -> Scattered:
    """All items of the same process as :func:`scatter_near` whose centre can be within
    ``reach_m`` of the box from ``low_m`` to ``high_m``."""
    cell_m = _cell_side(density_per_m2, reach_m)
    first = np.floor((low_m - reach_m) / cell_m).astype(np.int64)
    last = np.floor((high_m + reach_m) / cell_m).astype(np.int64)
    ix, iy = np.meshgrid(np.arange(first[0], last[0] + 1), np.arange(first[1], last[1] + 1))
    cells = np.stack([ix.ravel(), iy.ravel()], axis=1)
    return _items(cells, cell_m, seed, density_per_m2)


def _items(cells: IntArray, cell_m: float, seed: int, density_per_m2: float) -> Scattered:
    cell_hash = lattice_hash(cells[:, 0], cells[:, 1], derive_seed(seed, 7))
    cdf = _poisson_cdf(density_per_m2 * cell_m**2)
    counts = np.searchsorted(cdf, uniform_from_hash(cell_hash), side="right")
    owner = np.repeat(np.arange(len(cells)), counts)
    rank = np.arange(len(owner)) - (np.cumsum(counts) - counts)[owner]
    item_seed = derive_seed(seed, 8)
    hashes = lattice_hash(cells[owner, 0], cells[owner, 1], item_seed)
    hashes = lattice_hash(hashes.astype(np.int64), rank.astype(np.int64), item_seed)
    centres = cells[owner] + np.stack(
        [uniform_from_hash(hashes, 101), uniform_from_hash(hashes, 102)], axis=1
    )
    return Scattered(np.asarray(centres * cell_m, dtype=np.float64), hashes)


def log_uniform(u: FloatArray, low: float, high: float) -> FloatArray:
    """Sizes spread evenly in the logarithm: many small ones, a few large ones."""
    return np.asarray(low * (high / low) ** u, dtype=np.float64)


TILE_M = 16.0
"""Side of a world tile whose shapes are kept."""
_TILE_POINTS = 64
_TILES = 1024
_THIN_TILES = 256


class TileCache[T]:
    """What ``build(items, low_m, high_m)`` makes of the items near each world tile, kept.

    Points spread thinly over many tiles not kept yet (rays that reach far away) are not worth
    it: they are done together, with ``build(items, None, None)``. Either way the value at
    a point is the same. Safe to use from several threads: two that build one tile at once get
    equal results. (Its owner leaves it out when pickled.)
    """

    def __init__(
        self,
        build: Callable[[Scattered, FloatArray | None, FloatArray | None], T],
        seed: int,
        density_per_m2: float,
        reach_m: float,
    ) -> None:
        self._build = build
        self._process = (seed, density_per_m2, reach_m)
        self._kept: dict[tuple[int, int], T] = {}

    def _tile(self, ix: int, iy: int) -> T:
        found = self._kept.get((ix, iy))
        if found is None:
            low = np.array([ix, iy], dtype=np.float64) * TILE_M
            high = low + TILE_M
            found = self._build(scatter_box(low, high, *self._process), low, high)
            if len(self._kept) >= _TILES:
                self._kept.clear()
            self._kept[(ix, iy)] = found
        return found

    def groups(self, points: FloatArray) -> Iterator[tuple[IntArray | slice, T]]:
        """``(which points, what was built for them)``, covering every point once."""
        if len(points) == 0:
            return
        tiles = np.floor(points / TILE_M).astype(np.int64)
        keys = tiles[:, 0] * (1 << 32) + tiles[:, 1]
        if np.all(keys == keys[0]):
            yield slice(None), self._tile(int(tiles[0, 0]), int(tiles[0, 1]))
            return
        order = np.argsort(keys, kind="stable")
        starts = np.flatnonzero(np.diff(keys[order], prepend=keys[order[0]] - 1))
        rest, thin = [], []
        for at in np.split(order, starts[1:]):
            where = (int(tiles[at[0], 0]), int(tiles[at[0], 1]))
            if len(at) < _TILE_POINTS and where not in self._kept:
                thin.append((at, where))
                continue
            yield at, self._tile(*where)
        if len(thin) <= _THIN_TILES:
            for at, where in thin:
                yield at, self._tile(*where)
        else:
            rest = [at for at, _ in thin]
        if rest:
            at = np.concatenate(rest)
            yield at, self._build(scatter_near(points[at], *self._process), None, None)


def touching(boxes_m: FloatArray, low_m: FloatArray | None, high_m: FloatArray | None) -> IntArray:
    """Which boxes ``(xmin, ymin, xmax, ymax)`` meet the tile; all of them without a tile."""
    if low_m is None or high_m is None:
        return np.arange(len(boxes_m))
    return np.flatnonzero(
        np.all(boxes_m[:, :2] <= high_m, axis=1) & np.all(boxes_m[:, 2:] >= low_m, axis=1)
    )


class Unkept:
    """For frozen dataclasses that keep built shapes: they are not pickled, but built again."""

    def __getstate__(self) -> dict[str, object]:
        return {k: v for k, v in self.__dict__.items() if k not in ("_drawn", "_tiles")}
