"""Scrambled two-dimensional nets for the pixel position and the first scattering direction.

The first two dimensions of the Sobol sequence, XOR-scrambled per pixel (Kollig and Keller,
Computer Graphics Forum 21, 557, 2002): every point is uniform, so estimates stay unbiased, and
any power-of-two run of samples is stratified, which lowers the noise. Different renders draw
different scrambles, so their scatter measures the error.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

__all__ = ["ScrambledNet"]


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
