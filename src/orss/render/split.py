"""The camera hit of a layered surface: every diffuse material that is there, not one picked.

One material is picked at each hit of a layered surface (:mod:`orss.render.layered`), which is
most of the noise of worn ground. Where a path's first hit is such a surface, the light it gets
straight from there (the sun, and the sky by a shadow ray or by the path leaving the scene) is
recorded once for each diffuse material at the hit, with that material's share as its weight.
Those records hold one spectrum, direction and weight do not depend on which Lambertian material
was picked, so their sum over the materials is the expected value over the pick. Later bounces
keep the pick: they carry little of the light and would cost as many records again.

Leaves and gloss keep their own lobes: they are picked as before. Where a hit holds both, a pick
of a diffuse material (probability F, the sum of their fractions) is replaced by the mixture of
the diffuse ones with shares f_j / F, which has the same expectation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orss.render.histories import SYMBOL
from orss.render.layered import LayeredSurfaces, Part
from orss.render.materials import MaterialTable

__all__ = ["FirstHitSplit", "Records", "split_first_hits"]

#: (pixel, history key, symbols (n, L), length, weight (n, channels))
Records = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, eq=False)
class FirstHitSplit:
    """For each split camera hit of a batch, the spectra that stand for the picked one."""

    of_hit: NDArray[np.int32]  # per camera hit of the batch: its number here, or -1
    start: NDArray[np.int64]  # per split hit, into the two below
    count: NDArray[np.int64]
    symbol: NDArray[np.int64]
    share: NDArray[np.float32]  # adds up to 1 over one hit
    keys: NDArray[np.uint64]  # the history key of each symbol

    def spread(
        self,
        pixel: np.ndarray,
        key: np.ndarray,
        symbols: np.ndarray,
        length: np.ndarray,
        weight: np.ndarray,
        split: np.ndarray,
    ) -> Records:
        """The records with those straight from a split camera hit (``split`` >= 0, one
        spectrum) written for each material there, summed by pixel and spectrum.

        ``weight`` is ``(n,)`` or ``(n, channels)``; it comes back ``(m, channels)``.
        """
        columns = weight[:, None] if weight.ndim == 1 else weight
        lit = np.any(columns != 0, axis=1)
        parted = lit & (split >= 0) & (length == 1)
        kept = np.flatnonzero(lit & ~parted)
        parted = np.flatnonzero(parted)
        number = split[parted]
        count = self.count[number]
        record = np.repeat(np.arange(len(parted)), count)
        # each record's place among its hit's entries: 0, 1, ...
        within = np.arange(len(record)) - np.repeat(np.cumsum(count) - count, count)
        at = self.start[number][record] + within
        record = parted[record]

        n_symbols = len(self.keys)
        flat = pixel[record] * n_symbols + self.symbol[at]
        present = np.zeros(int(flat.max(initial=-1)) + 1, bool)
        present[flat] = True
        found = np.flatnonzero(present)
        place = (np.cumsum(present) - 1)[flat]
        share = self.share[at]
        summed = np.empty((len(found), columns.shape[1]), np.float32)
        for c in range(columns.shape[1]):
            summed[:, c] = np.bincount(
                place, weights=columns[record, c] * share, minlength=len(found)
            )
        one = np.zeros((len(found), symbols.shape[1]), SYMBOL)
        one[:, :1] = (found % n_symbols)[:, None]
        return (
            np.concatenate([pixel[kept], found // n_symbols]),
            np.concatenate([key[kept], self.keys[found % n_symbols]]),
            np.concatenate([symbols[kept], one]),
            np.concatenate([length[kept], np.ones(len(found), length.dtype)]),
            np.concatenate([columns[kept], summed]),
        )


def split_first_hits(
    table: MaterialTable,
    layered: LayeredSurfaces,
    parts: list[Part],
    picked: NDArray[np.int64],
    keys: NDArray[np.uint64],
) -> FirstHitSplit | None:
    """The camera hits to split: ``picked`` is the material table row picked at each hit and
    ``parts`` the fractions of the layered ones.

    A hit is split where its picked material is diffuse and more than one diffuse spectrum is
    there. None if no hit is.
    """
    diffuse = (table.kind == 0) & (table.scale_texture < 0) & (table.mix_texture < 0)
    # surfaces whose marker is the mixture itself: nothing was picked there
    mixed = {id(entry.materials) for entry in layered.entries if entry.mixed}
    hits: list[np.ndarray] = []
    symbols: list[np.ndarray] = []
    shares: list[np.ndarray] = []
    for at, rows, fractions, _ in parts:
        if id(rows) in mixed:
            continue
        keep = diffuse[picked[at]]
        at, fractions = at[keep], fractions[:, keep]
        for row, fraction in zip(rows, fractions, strict=True):
            if not diffuse[row]:
                continue
            there = np.flatnonzero(fraction > 0)
            mix = table.mix[row]
            for symbol, part in ((table.first[row], 1 - mix), (table.second[row], mix)):
                if part > 0 and there.size:
                    hits.append(at[there])
                    symbols.append(np.full(there.size, symbol))
                    shares.append(fraction[there] * part)
    if not hits:
        return None
    hit = np.concatenate(hits)
    order = np.argsort(hit, kind="stable")
    hit = hit[order]
    share = np.concatenate(shares)[order]
    split, start, count = np.unique(hit, return_index=True, return_counts=True)
    total = np.add.reduceat(share, start)
    of_hit = np.full(len(picked), -1, np.int32)
    several = np.flatnonzero(count > 1)
    of_hit[split[several]] = several
    return FirstHitSplit(
        of_hit,
        start,
        count,
        np.concatenate(symbols)[order],
        (share / np.repeat(total, count)).astype(np.float32),
        keys,
    )
