"""The whole chain: radiance cube to digital numbers."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from orss.core import BandSet, SpectralGrid
from orss.instrument.noise import detect
from orss.instrument.params import DetectorParameters
from orss.instrument.radiance import DEFAULT_MAX_CHUNK_BYTES, signal_electrons

__all__ = ["simulate_dn"]


def simulate_dn(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    params: DetectorParameters,
    rng: Generator,
    *,
    prnu_gain: ArrayLike | None = None,
    dark_current_gain: ArrayLike | None = None,
    offset_electrons: ArrayLike | None = None,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> NDArray[np.unsignedinteger[Any]]:
    """At-aperture radiance cube to one exposure's digital numbers.

    Runs :func:`~orss.instrument.signal_electrons` (chunked over rows) and then
    :func:`~orss.instrument.detect` (fixed pattern, shot noise, dark current, saturation, read
    noise, offset pattern, bias, gain, quantisation). Identical inputs and generator state give
    identical output.

    **Memory.** The radiance stage is bounded as described in :mod:`orss.instrument.radiance`.
    The noise stage works on the whole ``(rows, columns, n_bands)`` array, because drawing in
    row blocks would make the result depend on the block size: it holds about five float64
    copies of that array (mean electrons, two Poisson draws, charge, noisy electrons) before
    the DN array, i.e. ``~40 * rows * columns * n_bands`` bytes.

    Args:
        radiance_w_m2_sr_nm: ``(rows, columns, n)`` at-aperture radiance, W m^-2 sr^-1 nm^-1.
        grid, band_set, params, max_chunk_bytes: as for
            :func:`~orss.instrument.signal_electrons`.
        rng: the generator for all temporal noise.
        prnu_gain, dark_current_gain, offset_electrons: optional fixed-pattern maps from
            :func:`~orss.instrument.make_prnu_map`, :func:`~orss.instrument.make_dark_current_map`
            and :func:`~orss.instrument.make_offset_map` with the output's shape
            ``(rows, columns, n_bands)``.

    Returns:
        Unsigned integer DN, shape ``(rows, columns, n_bands)``.

    Raises:
        See :func:`~orss.instrument.signal_electrons` and :func:`~orss.instrument.detect`.
        NaN radiance is refused by the noise stage (``InvalidSignalError``).
    """
    electrons = signal_electrons(
        radiance_w_m2_sr_nm, grid, band_set, params, max_chunk_bytes=max_chunk_bytes
    )
    return detect(
        electrons,
        params,
        rng,
        prnu_gain=prnu_gain,
        dark_current_gain=dark_current_gain,
        offset_electrons=offset_electrons,
    )
