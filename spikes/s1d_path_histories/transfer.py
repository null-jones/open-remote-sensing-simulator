"""Histories to transfer blocks: the hand-over contract with radiance assembly.

``TransferBlock`` mirrors ``orss.render.transfer.TransferBlock`` (built by WP-1.12, not on this
branch), so that this spike can show the expansion without importing library code.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

import tracer as T


@dataclass(frozen=True)
class TransferBlock:
    wavelength_nm: np.ndarray  # (n,) float64
    k_dir: np.ndarray  # (rows, cols, n), sr^-1: per unit irradiance on a plane normal to the beam
    k_sky: np.ndarray  # (basis, rows, cols, n): per unit radiance of the basis; basis 0 isotropic
    row: int
    col: int


def expand_block(histories, rows, cols, row, col, wavelength_nm, spectra) -> TransferBlock:
    """spectra: (n_symbols, n) on ``wavelength_nm``. The histories' channel 0 is the sun."""
    cube = histories.expand(spectra).reshape(histories.n_channels, rows, cols, len(wavelength_nm))
    return TransferBlock(np.asarray(wavelength_nm, np.float64), cube[0], cube[1:], row, col)


def tiles(camera: T.Camera, size: int) -> Iterator[tuple[int, int, int, int]]:
    """(row, col, rows, cols) blocks covering the image."""
    for row in range(0, camera.rows, size):
        for col in range(0, camera.cols, size):
            yield row, col, min(size, camera.rows - row), min(size, camera.cols - col)


def render_blocks(
    scene, camera, sun, sky, spp, max_depth, wavelength_nm, spectra, seed, tile=128, **options
) -> Iterator[TransferBlock]:
    """Trace and shade one tile at a time; each tile's generator comes from (seed, row, col)."""
    for row, col, rows, cols in tiles(camera, tile):
        rng = np.random.default_rng(np.random.SeedSequence([seed, row, col]))
        t = T.trace(scene, camera, sun, sky, spp, max_depth, rng, (row, col, rows, cols), **options)
        yield expand_block(t.histories, rows, cols, row, col, wavelength_nm, spectra)
