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

__all__ = ["FirstHitSplit", "Records", "spectra_per_hit", "split_first_hits"]

#: records expanded at a time, so that the memory of spreading does not grow with the materials
_CHUNK = 1 << 17

#: (pixel, history key, symbols (n, L), length, weight (n, channels))
Records = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, eq=False)
class FirstHitSplit:
    """For each split camera hit of a batch, the spectra that stand for the picked one.

    Only the spectra that occur in the batch are numbered, so that memory does not depend on how
    many the scene has.
    """

    of_hit: NDArray[np.int32]  # per camera hit of the batch: its number here, or -1
    symbol: NDArray[np.int64]  # the spectra that occur, by the number used in ``share``
    share: NDArray[np.float32]  # (hits, spectra that occur); each row adds up to 1
    keys: NDArray[np.uint64]  # the history key of each of ``symbol``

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

        ``weight`` is ``(n,)`` or ``(n, channels)``; it comes back ``(m, channels)``. A pixel
        and spectrum may come back twice; the histories add such records up.
        """
        columns = weight[:, None] if weight.ndim == 1 else weight
        lit = np.any(columns != 0, axis=1)
        parted = lit & (split >= 0) & (length == 1)
        kept = np.flatnonzero(lit & ~parted)
        parted = np.flatnonzero(parted)
        out: list[Records] = [(pixel[kept], key[kept], symbols[kept], length[kept], columns[kept])]
        step = max(_CHUNK // len(self.symbol), 1)
        for first in range(0, len(parted), step):
            chunk = parted[first : first + step]
            out.append(self._summed(pixel[chunk], columns[chunk], split[chunk], symbols.shape[1]))
        pixels, keys, rows, lengths, weights = (np.concatenate(a) for a in zip(*out, strict=True))
        return pixels, keys, rows, lengths.astype(length.dtype), weights

    def _summed(
        self, pixel: np.ndarray, columns: np.ndarray, number: np.ndarray, width: int
    ) -> Records:
        share = self.share[number]
        record, spectrum = np.nonzero(share)
        n_spectra = len(self.symbol)
        lowest = int(pixel.min())
        flat = (pixel[record] - lowest) * n_spectra + spectrum
        present = np.zeros(int(flat.max()) + 1, bool)
        present[flat] = True
        found = np.flatnonzero(present)
        place = (np.cumsum(present) - 1)[flat]
        part = share[record, spectrum]
        summed = np.empty((len(found), columns.shape[1]), np.float32)
        for c in range(columns.shape[1]):
            summed[:, c] = np.bincount(
                place, weights=columns[record, c] * part, minlength=len(found)
            )
        one = np.zeros((len(found), width), SYMBOL)
        one[:, 0] = self.symbol[found % n_spectra]
        return (
            found // n_spectra + lowest,
            self.keys[found % n_spectra],
            one,
            np.ones(len(found), np.int32),
            summed,
        )


def _diffuse(table: MaterialTable) -> NDArray[np.bool_]:
    """Which table rows scatter as one Lambertian lobe without a texture."""
    return np.asarray(
        (table.kind == 0)
        & (table.scale_texture < 0)
        & (table.tint_texture < 0)
        & (table.mix_texture < 0),
        np.bool_,
    )


def _spectra_of(table: MaterialTable, row: int) -> list[tuple[int, float]]:
    """The spectra of a diffuse row and the part of the row that each is."""
    mix = float(table.mix[row])
    pairs = ((int(table.first[row]), 1.0 - mix), (int(table.second[row]), mix))
    return [(symbol, part) for symbol, part in pairs if part > 0]


def spectra_per_hit(table: MaterialTable, layered: LayeredSurfaces) -> int:
    """The most spectra one camera hit of the scene can be split into, for the memory estimate."""
    diffuse = _diffuse(table)
    most = 0
    for entry in layered.entries:
        if not entry.mixed:
            found = {
                symbol
                for row in entry.materials
                if diffuse[row]
                for symbol, _ in _spectra_of(table, row)
            }
            most = max(most, len(found))
    return most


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
    diffuse = _diffuse(table)
    # surfaces whose marker is the mixture itself: nothing was picked there
    mixed = {id(entry.materials) for entry in layered.entries if entry.mixed}
    chosen = []  # (positions, rows, fractions) of each surface that can be split
    used: set[int] = set()
    for at, rows, fractions, _, _ in parts:
        if id(rows) in mixed:
            continue
        keep = diffuse[picked[at]]
        at, fractions = at[keep], fractions[:, keep]
        if not at.size:
            continue
        there = [
            (row, fraction)
            for row, fraction in zip(rows, fractions, strict=True)
            if diffuse[row] and fraction.any()
        ]
        chosen.append((at, there))
        used.update(symbol for row, _ in there for symbol, _ in _spectra_of(table, row))
    if len(used) < 2:
        return None
    symbol = np.array(sorted(used), np.int64)
    number = {int(s): i for i, s in enumerate(symbol)}
    share = np.zeros((sum(at.size for at, _ in chosen), len(symbol)), np.float32)
    of_hit = np.full(len(picked), -1, np.int32)
    start = 0
    for at, there in chosen:
        block = share[start : start + at.size]
        for row, fraction in there:
            for spectrum, part in _spectra_of(table, row):
                block[:, number[spectrum]] += fraction * part
        several = np.flatnonzero((block > 0).sum(axis=1) > 1)
        of_hit[at[several]] = start + several
        block /= np.maximum(block.sum(axis=1, keepdims=True), np.float32(1e-30))
        start += at.size
    if not (of_hit >= 0).any():
        return None
    return FirstHitSplit(of_hit, symbol, share, keys[symbol])
