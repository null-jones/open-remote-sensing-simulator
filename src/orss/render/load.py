"""What the path histories of a tile take in memory, from a pilot of a few of its pixels.

How many records, distinct (pixel, history) pairs and histories a scene makes depends on its
geometry and leaves far more than on anything known before tracing: from 24 pairs a pixel on a
worn car park to 760 among leaves at 256 samples. So a pilot traces up to 256 pixels, in 16
patches spread over the image, with the run's own samples, depth and splits (about 1.6 % of one
tile of 128 px; it changes no number of the image, every one being drawn for its pixel). The
densest half of the patches stands for the worst tile. Histories grow slower than pixels, so
they are extrapolated with the exponent their growth from 8 patches to 16 shows.

The bytes are a model fitted to the peak resident size of tiles of 2 and 10 channels, 16 to 256
samples and 1 to 16 splits (``scripts/tile_memory.py``, macOS arm64, 2026-12-23), where it gave
0.9 to 2.3 times the measurement. Nothing here names a kind of surface: a new one (water) enters
through what the pilot's tracer records, and only a table of spectra, ``4 B * rows *
wavelengths``, is not counted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["PILOT_ABOVE_PIXELS", "HistoryLoad", "Patch", "history_load", "patches"]

#: tiles of at most this many pixels are not piloted: even 800 000 bytes a pixel is under 1 GB
PILOT_ABOVE_PIXELS = 1024
_PATCHES_A_SIDE = 4


@dataclass(frozen=True)
class Patch:
    """What tracing one patch made."""

    pixels: int
    records: int
    pairs: int
    keys: NDArray[np.uint64]  # of its distinct histories
    width: int  # the most spectra in one history


@dataclass(frozen=True)
class HistoryLoad:
    """A scene's histories, per pixel of its densest part."""

    records_per_pixel: float
    pairs_per_pixel: float
    histories: int  # distinct, among ``pilot_pixels``
    pilot_pixels: int
    growth: float  # histories grow as pixels ** growth
    width: int

    def table_bytes(self, pixels: int, channels: int) -> float:
        """The merged table of a tile: its pairs (key, pixel, weights) and histories."""
        pairs = self.pairs_per_pixel * pixels
        histories = min(pairs, self.histories * (pixels / self.pilot_pixels) ** self.growth)
        return pairs * (24 + 8 * channels) + histories * (2 * self.width + 12)

    def bytes(
        self, pixels: int, channels: int, paths_per_pixel: int, batches: int, buffer_limit: int
    ) -> float:
        """Peak bytes of a tile's tracing state and histories, without its samplers and the
        transfer it is turned into.

        ``paths_per_pixel`` are those of one batch with every camera hit split, ``batches`` how
        many batches the samples make: the table is merged once a batch, growing, and the
        allocator keeps what it grew out of, hence the factor that rises with them.
        """
        state = pixels * (10_000 + paths_per_pixel * (250 + 30 * channels))
        buffered = min(self.records_per_pixel * pixels / batches, buffer_limit)
        record = 20 + 2 * self.width + 4 * channels
        table = self.table_bytes(pixels, channels)
        # tracing, then shading, which copies the table once more
        kept = 2.0 + 0.2 * min(batches, 16)
        return state + 2 * buffered * record + (kept + 1) * table


def patches(rows: int, cols: int, samples_per_pixel: int) -> list[tuple[int, int, int, int]]:
    """(row, col, rows, cols) of the pilot's patches: 4 by 4 of them, spread over the image,
    4 pixels a side (2 above 256 samples)."""
    side = 4 if samples_per_pixel <= 256 else 2
    height, width = min(side, rows), min(side, cols)

    def places(length: int, size: int) -> list[int]:
        centres = (np.arange(_PATCHES_A_SIDE) + 0.5) * length / _PATCHES_A_SIDE
        return sorted({int(np.clip(round(c - size / 2), 0, length - size)) for c in centres})

    return [(r, c, height, width) for r in places(rows, height) for c in places(cols, width)]


def history_load(found: Sequence[Patch]) -> HistoryLoad:
    """The load from the patches a pilot traced: per pixel, that of the densest half of them."""
    dense = max(len(found) // 2, 1)
    pairs = sorted((p.pairs / p.pixels for p in found), reverse=True)[:dense]
    records = sorted((p.records / p.pixels for p in found), reverse=True)[:dense]
    every = np.unique(np.concatenate([p.keys for p in found])).size
    half = np.unique(np.concatenate([p.keys for p in found[::2]])).size
    pixels = sum(p.pixels for p in found)
    half_pixels = sum(p.pixels for p in found[::2])
    growth = 1.0
    if half and pixels > half_pixels:
        growth = math.log(every / half) / math.log(pixels / half_pixels)
    return HistoryLoad(
        float(np.mean(records)),
        float(np.mean(pairs)),
        every,
        pixels,
        min(max(growth, 0.0), 1.0),
        max(p.width for p in found),
    )
