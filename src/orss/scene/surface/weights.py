"""From coverages to mixing weights (ADR-0002)."""

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from orss.scene.surface._common import (
    FloatArray,
    as_points,
    require,
    require_non_negative,
    require_seed,
)
from orss.scene.surface._tables import stored_table
from orss.scene.surface.noise import (
    derive_seed,
    lattice_hash,
    uniform_from_hash,
    uniform_noise,
)


def layer_weights(coverages: npt.ArrayLike | Sequence[FloatArray]) -> FloatArray:
    """Weights of a base and the layers above it.

    ``w_top = c_n``, ``w_k = c_k prod_{j>k} (1 - c_j)``, ``w_base = prod_j (1 - c_j)``.

    Args:
        coverages: shape ``(layers, n)``, bottom layer first, each value in [0, 1].

    Returns:
        Shape ``(layers + 1, n)``: the base's weights, then the layers' in order. Each column
        sums to 1.
    """
    c = np.asarray(coverages, dtype=np.float64)
    require(c.ndim == 2, "coverages", f"must have shape (layers, n), got {c.shape}")
    require(bool(np.all((c >= 0.0) & (c <= 1.0))), "coverages", "must be from 0 to 1")
    weights = np.empty((c.shape[0] + 1, c.shape[1]))
    remaining = np.ones(c.shape[1])
    for k in range(c.shape[0] - 1, -1, -1):
        weights[k + 1] = c[k] * remaining
        remaining *= 1.0 - c[k]
    weights[0] = remaining
    return weights


def _softmax(z: FloatArray) -> FloatArray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return np.asarray(e / e.sum(axis=1, keepdims=True), dtype=np.float64)


@lru_cache(maxsize=128)
def _offsets(shares: tuple[float, ...], sharpness: float) -> FloatArray:
    """Offsets ``b`` with ``E[softmax(sharpness z + b)] = shares`` for standard normal ``z``."""
    return stored_table("offsets", (shares, sharpness), lambda: _solve_offsets(shares, sharpness))


def _solve_offsets(shares: tuple[float, ...], sharpness: float) -> FloatArray:
    k = len(shares)
    count = 1 << 16
    index = np.arange(count, dtype=np.int64)
    z = np.empty((count, k))
    for n in range(k):
        h = lattice_hash(index, np.full(count, n), 0x5EED)
        # Stratified, so that the calibration is close to the exact distribution.
        order = np.argsort(uniform_from_hash(h), kind="stable")
        z[order, n] = ndtri((index + 0.5) / count)
    target = np.array(shares)
    offsets = np.log(target)
    for _ in range(200):
        mean = _softmax(sharpness * z + offsets).mean(axis=0)
        offsets += np.log(target / mean)
    return np.asarray(offsets, dtype=np.float64)


def blend_weights(
    points_m: npt.ArrayLike,
    k: int,
    seed: int,
    scales_m: tuple[float, ...] = (12.0, 4.0, 1.2),
    shares: tuple[float, ...] | None = None,
    sharpness: float = 2.0,
) -> FloatArray:
    """Smoothly varying weights of ``k`` spectra of one class.

    ``w = softmax(sharpness z + b)`` with ``z_i`` independent noise fields mapped to standard
    normal values and ``b`` chosen so that the mean of ``w_i`` over the plane is ``shares[i]``
    (to about 0.003).

    Args:
        points_m: positions, shape ``(n, 2)``, metres.
        k: number of spectra, 1 or more.
        seed: 64-bit seed.
        scales_m: feature sizes of the noise, metres.
        shares: mean share of each spectrum, above 0, summing to 1; equal by default.
        sharpness: 0 gives the shares everywhere; larger values give more distinct areas.

    Returns:
        Shape ``(n, k)``, each row summing to 1.
    """
    points = as_points(points_m)
    require_seed(seed)
    require(k >= 1, "k", "must be 1 or more")
    require_non_negative(sharpness, "sharpness")
    if shares is None:
        shares = (1.0 / k,) * k
    require(
        len(shares) == k and all(s > 0 for s in shares) and abs(sum(shares) - 1.0) < 1e-9,
        "shares",
        f"must be {k} values above 0 that sum to 1",
    )
    z = np.empty((len(points), k))
    for n in range(k):
        u = uniform_noise(points, derive_seed(seed, 500 + n), scales_m)
        z[:, n] = ndtri(np.clip(u, 1e-6, 1.0 - 1e-6))
    return _softmax(sharpness * z + _offsets(tuple(map(float, shares)), float(sharpness)))
