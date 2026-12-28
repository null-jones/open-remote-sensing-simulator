"""Scrambled two-dimensional nets for the pixel position, the first scattering direction and sky.

The first two dimensions of the Sobol sequence, for each pixel and net with its own random
permutation of the sample index and its own nested uniform (Owen) scramble of the values, by
hashing (Laine and Karras 2011; Burley, JCGT 9(4), 2020). Every point is uniform, so estimates
stay unbiased; a full net (a power of two of samples) is stratified, which lowers the noise;
and the nets of a pixel pair their points as independent nets do.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import SkyBasis
from orss.render.streams import GOLDEN, mix, sample_streams

__all__ = ["ScrambledNet", "SkyImportance", "link_blocks", "nested_points", "owen_scramble"]


@lru_cache(maxsize=8)
def _sobol(count: int) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """The first ``count`` points of the first two Sobol dimensions, as 32-bit fractions."""
    index = np.arange(count, dtype=np.uint32)
    first = np.zeros(count, np.uint32)
    second = np.zeros(count, np.uint32)
    direction_1, direction_2 = 1 << 31, 1 << 31
    for bit in range(32):
        on = (index >> np.uint32(bit)) & 1 == 1
        first[on] ^= np.uint32(direction_1)
        second[on] ^= np.uint32(direction_2)
        direction_1 >>= 1
        direction_2 ^= direction_2 >> 1
    return first, second


def _reverse_bits(x: NDArray[np.uint32]) -> NDArray[np.uint32]:
    # swap neighbouring bits, then pairs, then nibbles, then the bytes
    for shift, mask in ((1, 0x55555555), (2, 0x33333333), (4, 0x0F0F0F0F)):
        by, keep = np.uint32(shift), np.uint32(mask)
        x = np.bitwise_or((x >> by) & keep, (x & keep) << by)
    return x.byteswap()


def owen_scramble(x: NDArray[np.uint32], seed: NDArray[np.uint32]) -> NDArray[np.uint32]:
    """Nested uniform scramble of 32-bit fractions (or indices) by the Laine-Karras hash.

    With the constants of Burley, "Practical hash-based Owen scrambling", JCGT 9(4), 2020.
    """
    y = _reverse_bits(x) + seed
    for constant in (0x6C50B47C, 0xB82F1E52, 0xC7AFE638, 0x8D22F6E6):
        y ^= y * np.uint32(constant)
    return _reverse_bits(y)


#: the sample numbers from which the nets take their streams: above any run's samples
_NET_STREAM = 1 << 32
#: ... and from which the links between them take theirs
_LINK_STREAM = 1 << 33


def _shuffled(ranked: NDArray[np.uint64]) -> NDArray[np.int64]:
    """Each row's column numbers in the order of its random keys ``(rows, n)``, ties by
    column (``n`` at most 65 536)."""
    low = np.uint64(0xFFFF)
    keyed = (ranked & ~low) | np.arange(ranked.shape[1], dtype=np.uint64)
    keyed.sort(axis=1)
    return (keyed & low).astype(np.int64)


class ScrambledNet:
    """One independently scrambled and shuffled net for each pixel of ``pixels``.

    A pixel's scrambles and order depend on the run's ``key``, its number in the image and
    ``net`` alone, not on which pixels are traced with it.
    """

    def __init__(self, key: int, pixels: np.ndarray, samples: int, net: int) -> None:
        self.size = 1 << max(samples - 1, 0).bit_length()
        base = sample_streams(key, pixels, np.full(len(pixels), _NET_STREAM + net))
        seeds = mix(base + GOLDEN)
        self.scramble = np.stack(
            [seeds & np.uint64(0xFFFFFFFF), seeds >> np.uint64(32)], axis=1
        ).astype(np.uint32)
        # an unrestricted random permutation for each pixel: nets whose indices are linked
        # (an XOR, or even a nested scramble) pair their points less like independent ones
        ranked = mix(base[:, None] + GOLDEN * np.arange(2, self.size + 2, dtype=np.uint64))
        # two bytes a sample (at most 65 536): what a tile holds of each net
        self.order = _shuffled(ranked).astype(np.uint16)

    def points(self, pixel: np.ndarray, sample: np.ndarray) -> NDArray[np.float32]:
        """``(n, 2)`` points in [0, 1) for sample number ``sample`` of ``pixel``."""
        return _scrambled(self, pixel, self.order[pixel, sample], self.size)


def link_blocks(
    key: int,
    pixels: np.ndarray,
    position: ScrambledNet,
    others: Sequence[tuple[int, ScrambledNet]],
    blocks: int,
) -> None:
    """Make every aligned block of ``size / blocks`` points of ``position`` an aligned block of
    each of the ``others`` too (given with their net numbers), by reordering them.

    For each pixel and net the samples are ranked by (their block in ``position``, a random
    number) and the sample of rank ``r`` gets point ``pi[r // q] * q + r % q``, ``q`` the block's
    size and ``pi`` a random permutation of the blocks. A sample's points stay uniform and
    independent between nets (each net has its own scramble and no order looks at one), so
    every estimate keeps its expectation; only which samples' points are stratified together
    changes, and the groups of the noise estimate then show what stratification gains.
    """
    size = position.size
    each = size // blocks
    block = (position.order // each).astype(np.uint64)
    place = np.arange(size, dtype=np.uint64)
    for net, other in others:
        base = sample_streams(key, pixels, np.full(len(pixels), _LINK_STREAM + net))
        ranked = mix(base[:, None] + GOLDEN * np.arange(2, size + 2, dtype=np.uint64))
        samples = _shuffled((block << np.uint64(62)) | (ranked >> np.uint64(2)))
        permutation = _shuffled(mix(base[:, None] + GOLDEN * np.arange(
            size + 2, size + 2 + blocks, dtype=np.uint64
        )))  # fmt: skip
        points = permutation[:, place.astype(np.int64) // each] * each
        points += np.arange(size) % each
        np.put_along_axis(other.order, samples, points.astype(other.order.dtype), axis=1)


def nested_points(
    net: ScrambledNet,
    pixel: np.ndarray,
    sample: np.ndarray,
    replicate: np.ndarray,
    replicates: int,
) -> NDArray[np.float32]:
    """The points of a split sample's replicates: number ``replicate * size + order`` of the
    same scrambled sequence, so that replicate 0 is :meth:`ScrambledNet.points` and all
    ``replicates`` (a power of two) of all samples together are a net of ``replicates * size``
    points."""
    index = replicate * net.size + net.order[pixel, sample]
    return _scrambled(net, pixel, index, net.size * replicates)


def _scrambled(
    net: ScrambledNet, pixel: np.ndarray, index: np.ndarray, count: int
) -> NDArray[np.float32]:
    out = np.empty((len(pixel), 2), np.float32)
    for k, values in enumerate(_sobol(count)):
        bits = owen_scramble(values[index], net.scramble[pixel, k])
        # 24 bits: exact in float32 and below 1
        out[:, k] = (bits >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24)
    return out


class SkyImportance:
    """Where to look for the sky: a wavelength-independent density built from the bases.

    The shapes of the sky the ground lights (``ground_lit``) are left out.

    A histogram over bins of equal solid angle (uniform in cos(zenith) and azimuth) of the sum of
    the basis shapes, each normalised to a mean of 1, times the cosine of the zenith angle at the
    bin's centre (most of what is lit looks up, and a horizontal surface weighs the sky so), plus
    a uniform floor so that no direction is out of reach. It steers next-event estimation only;
    the estimate is unbiased whatever it holds.
    """

    def __init__(
        self,
        bases: Sequence[SkyBasis],
        n_mu: int = 32,
        n_azimuth: int = 72,
        floor: float = 0.1,
    ) -> None:
        self.n_mu, self.n_azimuth = n_mu, n_azimuth
        sub = (np.arange(3) + 0.5) / 3
        mu = ((np.arange(n_mu)[:, None] + sub).ravel()) / n_mu
        azimuth = ((np.arange(n_azimuth)[:, None] + sub).ravel()) * (360.0 / n_azimuth)
        zenith = np.degrees(np.arccos(mu))
        grid_zenith, grid_azimuth = np.meshgrid(zenith, azimuth, indexing="ij")
        total = np.zeros((n_mu, n_azimuth))
        for basis in bases:
            if getattr(basis, "ground_lit", False):
                continue  # so that the paths are those of the sky without them, to the bit
            value = np.abs(
                np.broadcast_to(basis.evaluate(grid_zenith, grid_azimuth), grid_zenith.shape)
            )
            binned = value.reshape(n_mu, 3, n_azimuth, 3).mean(axis=(1, 3))
            if binned.mean() > 0:
                total += binned / binned.mean()
        total *= ((np.arange(n_mu) + 0.5) / n_mu)[:, None]
        probability = (1 - floor) * total.ravel() / total.sum() + floor / total.size
        self.probability = probability / probability.sum()
        # the marginal of the rows and the distribution of azimuth within each row
        table = self.probability.reshape(n_mu, n_azimuth)
        self.row_probability = table.sum(axis=1)
        self.row_cumulative = np.concatenate([[0.0], np.cumsum(self.row_probability)])
        self.row_cumulative[-1] = 1.0
        within = np.cumsum(table, axis=1) / self.row_probability[:, None]
        within[:, -1] = 1.0
        self.column_cumulative = within
        self.bin_solid_angle = 2 * math.pi / total.size

    def sample(self, u: np.ndarray) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Directions (east, north, up) and their density per steradian from ``(n, 2)`` numbers.

        The first number picks the zenith (rows, by their marginal), the second the azimuth
        (given the row), so that stratified numbers give stratified directions in both.
        """
        u0, u1 = u[:, 0].astype(np.float64), u[:, 1].astype(np.float64)
        row = np.searchsorted(self.row_cumulative, u0, side="right") - 1
        row = np.clip(row, 0, self.n_mu - 1)
        mu_within = np.clip((u0 - self.row_cumulative[row]) / self.row_probability[row], 0.0, 1.0)
        # row r of the table is searched as the numbers from r to r + 1
        steps = (self.column_cumulative + np.arange(self.n_mu)[:, None]).ravel()
        column = np.searchsorted(steps, row + u1, side="right") - row * self.n_azimuth
        column = np.clip(column, 0, self.n_azimuth - 1)
        low = np.where(column > 0, self.column_cumulative[row, column - 1], 0.0)
        width = self.column_cumulative[row, column] - low
        az_within = np.clip((u1 - low) / width, 0.0, 1.0)
        mu = np.clip((row + mu_within) / self.n_mu, 1e-6, 1.0)
        azimuth_rad = (column + az_within) * (2 * math.pi / self.n_azimuth)
        sine = np.sqrt(1.0 - mu * mu)
        direction = np.stack(
            [sine * np.sin(azimuth_rad), sine * np.cos(azimuth_rad), mu], axis=1
        ).astype(np.float32)
        density = self.probability[row * self.n_azimuth + column] / self.bin_solid_angle
        return direction, density.astype(np.float32)

    def density(self, direction: np.ndarray) -> NDArray[np.float32]:
        """Density per steradian of ``(n, 3)`` unit directions; 0 below the horizon."""
        d = direction.astype(np.float64)
        row = np.clip((d[:, 2] * self.n_mu).astype(np.int64), 0, self.n_mu - 1)
        turn = np.arctan2(d[:, 0], d[:, 1]) / (2 * math.pi) % 1.0
        column = np.clip((turn * self.n_azimuth).astype(np.int64), 0, self.n_azimuth - 1)
        out = self.probability[row * self.n_azimuth + column] / self.bin_solid_angle
        return np.where(d[:, 2] > 0, out, 0.0).astype(np.float32)
