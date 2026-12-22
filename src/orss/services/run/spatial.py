"""The sensor's blur and coarser bands, applied to a run's images.

A blurred run renders ``margin`` pixels beyond every side of the frame. Truth and the
environment mean use the frame alone; radiance, digital numbers and the noise estimate are
made from the whole traced image and come out frame-sized. See ``docs/design/sensor-blur.md``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.core import BandSet
from orss.instrument import (
    DetectorParameters,
    SensorBlur,
    band_responsivity_electrons,
    block_repeat,
    detect_block,
)
from orss.render.renderer import NoiseSamples
from orss.render.transfer import TransferBlock
from orss.services.run.renderer import RenderTile, Window

__all__ = ["Frame", "blur_bands", "blur_noise", "detect_blurred"]

#: Domain of the detector's noise seed (the pipeline's).
_DN_SEED = 0x444E
#: Bytes of band images held at once while blurring.
_GROUP_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class Frame:
    """The frame inside the traced image."""

    rows: int
    columns: int
    margin: int

    @property
    def inside(self) -> tuple[slice, slice]:
        """The frame's rows and columns of a traced array."""
        return (
            slice(self.margin, self.margin + self.rows),
            slice(self.margin, self.margin + self.columns),
        )

    def part(self, window: Window) -> tuple[Window, tuple[slice, slice]] | None:
        """The frame pixels of a traced ``window``: their window in the frame and their place
        in the tile; None if the tile is all margin."""
        top = max(window.row - self.margin, 0)
        left = max(window.column - self.margin, 0)
        bottom = min(window.row + window.rows - self.margin, self.rows)
        right = min(window.column + window.columns - self.margin, self.columns)
        if bottom <= top or right <= left:
            return None
        down, across = window.row - self.margin, window.column - self.margin
        within = (slice(top - down, bottom - down), slice(left - across, right - across))
        return Window(top, left, bottom - top, right - left), within

    def crop(self, window: Window, tile: RenderTile) -> tuple[Window, RenderTile] | None:
        """``tile``, traced at ``window``, cut to the frame and given frame positions."""
        found = self.part(window)
        if found is None:
            return None
        where, within = found
        if where == window:
            return window, tile
        down, across = within
        block = tile.transfer
        transfer = TransferBlock(
            wavelength_nm=block.wavelength_nm,
            k_dir=block.k_dir[down, across],
            k_sky=block.k_sky[:, down, across],
            row_offset=where.row,
            col_offset=where.column,
        )
        noise = tile.noise
        if noise is not None:
            noise = NoiseSamples(
                noise.wavelength_nm,
                noise.k_dir[:, down, across],
                noise.k_sky[:, :, down, across],
            )
        truth = {name: values[down, across] for name, values in tile.truth.items()}
        return where, replace(tile, transfer=transfer, truth=truth, noise=noise)


def _groups(bands: int, pixels: int) -> Iterator[slice]:
    size = max(1, _GROUP_BYTES // (pixels * 8))
    for start in range(0, bands, size):
        yield slice(start, min(bands, start + size))


def blur_bands(blur: SensorBlur, traced: NDArray[Any], out: NDArray[Any], frame: Frame) -> int:
    """``traced`` ``(rows + 2 m, cols + 2 m, bands)`` as the sensor's pixels record it, into
    ``out`` ``(rows, cols, bands)``. Negative values, which the kernel's lobes can leave beside
    something dark, are set to 0; returns how many."""
    clipped = 0
    for part in _groups(out.shape[2], traced.shape[0] * traced.shape[1]):
        images = np.asarray(traced[:, :, part], np.float64)
        result = blur.apply(images, frame.rows, frame.columns, range(part.start, part.stop))
        negative = result < 0.0
        clipped += int(negative.sum())
        out[:, :, part] = np.where(negative, 0.0, result)
    return clipped


def detect_blurred(
    blur: SensorBlur,
    photons: NDArray[Any],
    band_set: BandSet,
    detector: DetectorParameters,
    seed: int,
    dn: NDArray[Any],
    saturated: NDArray[Any],
    step_rows: int,
) -> None:
    """Digital numbers of the blurred photon radiance ``(rows, cols, bands)``.

    A band with pixels ``b`` image pixels wide is detected once per such pixel, which collects
    ``b^2`` times the light of an image pixel, and its reading is repeated over the block.
    ``b = 1`` draws the noise an unblurred run draws.
    """
    rows, columns = photons.shape[:2]
    responsivity = band_responsivity_electrons(band_set, detector)
    for block in sorted(set(blur.blocks)):
        bands = [i for i, b in enumerate(blur.blocks) if b == block]
        key = [seed, _DN_SEED] if block == 1 else [seed, _DN_SEED, block]
        noise_seed = np.random.SeedSequence(key)
        coarse_rows = -(-rows // block)
        for start in range(0, coarse_rows, step_rows):
            stop = min(coarse_rows, start + step_rows)
            values = np.asarray(photons[start * block : stop * block : block, ::block], np.float64)
            electrons = values[:, :, bands] * (responsivity[bands] * block**2)
            result = detect_block(electrons, detector, noise_seed, row_start=start)
            top = start * block
            height = min(rows, stop * block) - top
            where = slice(top, top + height)
            dn[where, :, bands] = block_repeat(result.dn, block, height, columns)
            saturated[where, :, bands] = block_repeat(result.saturated, block, height, columns)


def blur_noise(
    blur: SensorBlur,
    traced: NDArray[Any],
    wavelength_nm: tuple[float, ...],
    centre_nm: NDArray[np.float64],
    frame: Frame,
    out: NDArray[Any],
) -> None:
    """The renderer's independent estimates ``(rows + 2 m, cols + 2 m, groups, channels, K)``
    blurred into ``out`` ``(rows, cols, groups, channels, K)``, each wavelength as the band
    nearest to it. Blurring is linear, so their scatter stays the scatter of the estimate."""
    groups, channels = traced.shape[2:4]
    for k, wavelength in enumerate(wavelength_nm):
        band = int(np.argmin(np.abs(centre_nm - wavelength)))
        for group in range(groups):
            images = np.asarray(traced[:, :, group, :, k], np.float64)
            out[:, :, group, :, k] = blur.apply(
                images, frame.rows, frame.columns, [band] * channels
            )
