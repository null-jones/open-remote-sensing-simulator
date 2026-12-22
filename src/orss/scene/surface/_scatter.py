"""Random shapes placed on a lattice: a Poisson process that is the same from any viewpoint.

The plane is cut into squares of side ``cell_m``. The number of items of a square and every
property of each item are hashes of the square's indices and the seed, so the items near a
point do not depend on which other points are asked for.
"""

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


def scatter_near(points: FloatArray, seed: int, density_per_m2: float, reach_m: float) -> Scattered:
    """All items of a Poisson process of ``density_per_m2`` whose centre can be within
    ``reach_m`` of one of ``points``."""
    cell_m = max(reach_m, min(1.0 / np.sqrt(density_per_m2), 16.0 * reach_m))
    own = _unique_cells(np.floor(points / cell_m).astype(np.int64))
    steps = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.int64)
    cells = _unique_cells((own[:, None, :] + steps[None, :, :]).reshape(-1, 2))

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
