"""Random shapes placed on a lattice: a Poisson process that is the same from any viewpoint.

The plane is cut into squares of side ``cell_m``. The number of items of a square and every
property of each item are hashes of the square's indices and the seed, so the items near a
point do not depend on which other points are asked for. The shapes near a world tile are
built once and kept (:class:`TileCache`): they are the ones any other query would build.
"""

import itertools
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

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
_THIN_TILES = 256
_SEEN_TILES = 100_000
"""Most tiles remembered as visited by one field."""
_GROUP_POINTS = 256
"""Least points whose shapes are built together when no tile is kept for them."""
_MOST_GROUP_POINTS = 4096
"""Most of them: where shapes are few, building them for more points costs little more."""
_TILE_ITEMS = 50_000
"""Expected items of a tile above which tiles are not built at all."""
CACHE_BYTES = 256_000_000
"""Most bytes of built tiles kept, by all fields of the process together."""


def _nbytes(found: object, seen: set[int]) -> int:
    """Bytes of the arrays that ``found`` holds, through tuples, objects and closures."""
    if id(found) in seen:
        return 0
    seen.add(id(found))
    if isinstance(found, np.ndarray):
        return found.nbytes if found.base is None else _nbytes(found.base, seen)
    if isinstance(found, (tuple, list)):
        return sum(_nbytes(item, seen) for item in found)
    closure = getattr(found, "__closure__", None)
    if closure is not None:
        return sum(_nbytes(cell.cell_contents, seen) for cell in closure)
    return sum(_nbytes(item, seen) for item in getattr(found, "__dict__", {}).values())


class _Store:
    """Built tiles of every field, the oldest dropped to stay within :data:`CACHE_BYTES`.

    Only speed depends on what it holds: a tile built again is equal to the one dropped.
    """

    def __init__(self) -> None:
        self.serials = itertools.count()
        self.bytes = 0
        self._lock = threading.Lock()
        self._kept: OrderedDict[tuple[int, int, int], tuple[object, int]] = OrderedDict()

    def get(self, key: tuple[int, int, int]) -> object | None:
        found = self._kept.get(key)
        return None if found is None else found[0]

    def put(self, key: tuple[int, int, int], value: object) -> None:
        size = _nbytes(value, set())
        with self._lock:
            if key in self._kept or size > CACHE_BYTES:
                return
            while self.bytes + size > CACHE_BYTES:
                self.bytes -= self._kept.popitem(last=False)[1][1]
            self._kept[key] = (value, size)
            self.bytes += size


STORE = _Store()


class TileCache[T]:
    """What ``build(items, low_m, high_m)`` makes of the items near each world tile, kept.

    Points spread thinly over many tiles not kept yet (rays that reach far away) are not worth
    it, nor are tiles that would hold very many items: those points are done in groups of
    neighbours, with ``build(items, None, None)`` of only the items that can reach one of them.
    Either way the value at a point is the same, and the memory in use is bounded however far
    the points spread. Safe to use from several threads: two that build one tile at once get
    equal results. (Its owner leaves it out when pickled.)

    Args:
        extent: how far each item can reach from its centre, metres; at most ``reach_m``.
    """

    def __init__(
        self,
        build: Callable[[Scattered, FloatArray | None, FloatArray | None], T],
        seed: int,
        density_per_m2: float,
        reach_m: float,
        extent: Callable[[Scattered], FloatArray],
    ) -> None:
        self._build = build
        self._process = (seed, density_per_m2, reach_m)
        self._extent = extent
        self._serial = next(STORE.serials)
        per_tile = density_per_m2 * (TILE_M + 2.0 * reach_m) ** 2
        self._whole_tiles = per_tile <= _TILE_ITEMS
        # fewer points than this are not worth building a tile of so many items for
        self._worth = max(_TILE_POINTS, int(per_tile / 64.0))
        self._seen: set[tuple[int, int]] = set()
        # a group looks at the 3 by 3 cells about each point: no more of them than a tile may hold
        per_point = 9.0 * density_per_m2 * _cell_side(density_per_m2, reach_m) ** 2
        self._group_points = max(
            _GROUP_POINTS, min(_MOST_GROUP_POINTS, int(_TILE_ITEMS / max(per_point, 1.0)))
        )

    def _tile(self, ix: int, iy: int) -> T:
        found = STORE.get((self._serial, ix, iy))
        if found is None:
            low = np.array([ix, iy], dtype=np.float64) * TILE_M
            high = low + TILE_M
            items = scatter_box(low, high, *self._process)
            away = items.centres_m - np.clip(items.centres_m, low, high)
            near = np.hypot(away[:, 0], away[:, 1]) <= self._extent(items)
            found = self._build(_take(items, near), low, high)
            STORE.put((self._serial, ix, iy), found)
        return found  # type: ignore[return-value]

    def _thin(self, count: int, where: tuple[int, int]) -> bool:
        """Whether ``count`` points are too few to build the tile ``where`` for. Up to twice
        the least worth it, only a second visit does: a field evaluated once over points
        spread thinly is done in groups, one evaluated again and again keeps its tiles."""
        if count < self._worth:
            return True
        if count >= 2 * self._worth or where in self._seen:
            return False
        if len(self._seen) >= _SEEN_TILES:
            self._seen.clear()
        self._seen.add(where)
        return True

    def _group(self, points: FloatArray) -> T:
        """What is built of the items that can reach one of ``points``."""
        items = scatter_near(points, *self._process)
        reach = self._extent(items)
        # an item can reach a point exactly if it can reach the point nearest to it
        _, nearest = cKDTree(points).query(items.centres_m)
        away = items.centres_m - points[nearest]
        near = away[:, 0] ** 2 + away[:, 1] ** 2 <= reach**2
        return self._build(_take(items, near), None, None)

    def groups(self, points: FloatArray) -> Iterator[tuple[IntArray | slice, T]]:
        """``(which points, what was built for them)``, covering every point once."""
        if len(points) == 0:
            return
        tiles = np.floor(points / TILE_M).astype(np.int64)
        keys = tiles[:, 0] * (1 << 32) + tiles[:, 1]
        if self._whole_tiles and np.all(keys == keys[0]):
            yield slice(None), self._tile(int(tiles[0, 0]), int(tiles[0, 1]))
            return
        order = np.argsort(keys, kind="stable")
        starts = np.flatnonzero(np.diff(keys[order], prepend=keys[order[0]] - 1))
        rest, thin = [], []
        for at in np.split(order, starts[1:]):
            where = (int(tiles[at[0], 0]), int(tiles[at[0], 1]))
            if not self._whole_tiles:
                rest.append(at)
            elif STORE.get((self._serial, *where)) is None and self._thin(len(at), where):
                thin.append((at, where))
            else:
                yield at, self._tile(*where)
        if len(thin) <= _THIN_TILES:
            for at, where in thin:
                yield at, self._tile(*where)
        else:
            rest += [at for at, _ in thin]
        if rest:
            every = np.concatenate(rest)
            for start in range(0, len(every), self._group_points):
                at = every[start : start + self._group_points]
                yield at, self._group(points[at])


def _take(items: Scattered, which: npt.NDArray[np.bool_]) -> Scattered:
    return Scattered(items.centres_m[which], items.hashes[which])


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
