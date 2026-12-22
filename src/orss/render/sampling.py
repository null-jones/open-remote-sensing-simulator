"""Scrambled two-dimensional nets for the pixel position and the first scattering direction.

The first two dimensions of the Sobol sequence, XOR-scrambled per pixel (Kollig and Keller,
Computer Graphics Forum 21, 557, 2002): every point is uniform, so estimates stay unbiased, and
any power-of-two run of samples is stratified, which lowers the noise. Different renders draw
different scrambles, so their scatter measures the error.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import SkyBasis

__all__ = ["ScrambledNet", "SkyImportance"]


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


class ScrambledNet:
    """One independently scrambled and shuffled net for each of ``n_pixels``."""

    def __init__(self, rng: np.random.Generator, n_pixels: int, samples: int) -> None:
        self.size = 1 << max(samples - 1, 0).bit_length()
        self.scramble = rng.integers(0, 2**32, size=(n_pixels, 2), dtype=np.uint32)
        self.shuffle = rng.integers(0, self.size, size=n_pixels, dtype=np.uint32)

    def points(self, pixel: np.ndarray, sample: np.ndarray) -> NDArray[np.float32]:
        """``(n, 2)`` points in [0, 1) for sample number ``sample`` of ``pixel``."""
        first, second = _sobol(self.size)
        index = sample.astype(np.uint32) ^ self.shuffle[pixel]
        out = np.empty((len(pixel), 2), np.float32)
        for k, values in enumerate((first, second)):
            bits = values[index] ^ self.scramble[pixel, k]
            # 24 bits: exact in float32 and below 1
            out[:, k] = (bits >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24)
        return out


class SkyImportance:
    """Where to look for the sky: a wavelength-independent density built from the bases.

    A histogram over bins of equal solid angle (uniform in cos(zenith) and azimuth) of the sum of
    the basis shapes, each normalised to a mean of 1, plus a uniform floor so that no direction
    is out of reach. It steers next-event estimation only; the estimate is unbiased whatever it
    holds.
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
            value = np.abs(
                np.broadcast_to(basis.evaluate(grid_zenith, grid_azimuth), grid_zenith.shape)
            )
            binned = value.reshape(n_mu, 3, n_azimuth, 3).mean(axis=(1, 3))
            if binned.mean() > 0:
                total += binned / binned.mean()
        probability = (1 - floor) * total.ravel() / total.sum() + floor / total.size
        self.probability = probability / probability.sum()
        self.cumulative = np.concatenate([[0.0], np.cumsum(self.probability)])
        self.cumulative[-1] = 1.0
        self.bin_solid_angle = 2 * math.pi / total.size

    def sample(self, u: np.ndarray) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Directions (east, north, up) and their density per steradian from ``(n, 2)`` numbers."""
        u0 = u[:, 0].astype(np.float64)
        flat = np.searchsorted(self.cumulative, u0, side="right") - 1
        flat = np.clip(flat, 0, len(self.probability) - 1)
        within = np.clip((u0 - self.cumulative[flat]) / self.probability[flat], 0.0, 1.0)
        row, column = np.divmod(flat, self.n_azimuth)
        mu = np.clip((row + within) / self.n_mu, 1e-6, 1.0)
        azimuth_rad = (column + u[:, 1].astype(np.float64)) * (2 * math.pi / self.n_azimuth)
        sine = np.sqrt(1.0 - mu * mu)
        direction = np.stack(
            [sine * np.sin(azimuth_rad), sine * np.cos(azimuth_rad), mu], axis=1
        ).astype(np.float32)
        density = self.probability[flat] / self.bin_solid_angle
        return direction, density.astype(np.float32)

    def density(self, direction: np.ndarray) -> NDArray[np.float32]:
        """Density per steradian of ``(n, 3)`` unit directions; 0 below the horizon."""
        d = direction.astype(np.float64)
        row = np.clip((d[:, 2] * self.n_mu).astype(np.int64), 0, self.n_mu - 1)
        turn = np.arctan2(d[:, 0], d[:, 1]) / (2 * math.pi) % 1.0
        column = np.clip((turn * self.n_azimuth).astype(np.int64), 0, self.n_azimuth - 1)
        out = self.probability[row * self.n_azimuth + column] / self.bin_solid_angle
        return np.where(d[:, 2] > 0, out, 0.0).astype(np.float32)
