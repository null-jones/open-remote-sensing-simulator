"""Random numbers that belong to a camera sample, not to the order in which they are drawn.

Every number is a hash of the run's key and of (pixel of the image, sample, replicate, bounce,
purpose), so it does not depend on the tiles, the batches or which other paths are alive, and
another implementation can draw the same ones. The hash is the output function of SplitMix64
(Steele, Lea and Flood, OOPSLA 2014), :func:`mix`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["BSDF", "GLOSS", "JITTER", "MIXTURE", "PICK", "ROULETTE", "SKY", "SPECULAR", "SUN"]
__all__ += ["MAX_BOUNCES", "mix", "replicate_streams", "sample_streams", "uniform"]

#: the purposes: the first of the dimensions each one draws from
JITTER, PICK, SKY, MIXTURE, BSDF, GLOSS, SPECULAR, ROULETTE, SUN = 0, 2, 3, 5, 6, 9, 10, 13, 14
#: dimensions of a bounce, and bounces of a replicate, in the counter
_DIMENSIONS, MAX_BOUNCES = 64, 1024
#: 2^64 over the golden ratio: the increment of SplitMix64
GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def mix(x: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """SplitMix64's output function: a bijection of 64-bit integers that scatters them."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return np.asarray(x ^ (x >> np.uint64(31)), np.uint64)


def sample_streams(key: int, pixel: np.ndarray, sample: np.ndarray) -> NDArray[np.uint64]:
    """The stream of sample number ``sample`` of pixel ``pixel`` (row times the image's width
    plus column), under the run's 64-bit ``key``."""
    of_pixel = mix(np.uint64(key) ^ mix(pixel.astype(np.uint64) + GOLDEN))
    return mix(of_pixel + GOLDEN * (sample.astype(np.uint64) + np.uint64(1)))


def replicate_streams(stream: NDArray[np.uint64], replicate: np.ndarray) -> NDArray[np.uint64]:
    """The streams of replicate ``replicate`` of a split camera sample (0: the sample's own):
    ``stream + GOLDEN * 64 * 1024 * replicate``, beyond every number of every bounce."""
    step = np.uint64(_DIMENSIONS * MAX_BOUNCES)
    return np.asarray(stream + GOLDEN * (replicate.astype(np.uint64) * step), np.uint64)


def uniform(
    stream: NDArray[np.uint64], bounce: int, purpose: int, count: int = 1
) -> NDArray[np.float32]:
    """``(n, count)`` numbers in [0, 1) for each of the ``n`` streams: 24 bits, exact in float32.

    The number of dimension ``d`` is ``mix(stream + GOLDEN * (1 + d + 64 bounce))`` shifted
    right by 40 bits, times 2^-24, with ``d`` counting from ``purpose``.
    """
    first = 1 + purpose + _DIMENSIONS * bounce
    out = np.empty((len(stream), count), np.float32)
    for d in range(count):
        # in Python integers: NumPy warns when a product of two scalars wraps
        offset = np.uint64((int(GOLDEN) * (first + d)) % 2**64)
        bits = mix(stream + offset)
        out[:, d] = (bits >> np.uint64(40)).astype(np.float32) * np.float32(2.0**-24)
    return out
