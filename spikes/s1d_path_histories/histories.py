"""Path histories: which spectra each light path met, with its wavelength-independent weight.

A path's contribution to the transfer is ``weight * prod_i spectrum[symbol_i](lambda)``. The
product does not depend on the order of the symbols, so a history is a *multiset* of symbols.
This module stores one row per distinct multiset and, sparsely, the summed weight of every
(pixel, multiset) pair. Nothing here depends on Mitsuba.

A *symbol* indexes a row of the spectra table passed to :meth:`Histories.expand`. A material
usually has one symbol (its reflectance); a leaf has two (reflectance, transmittance).

Channels: channel 0 is the direct (sun) term, channels 1..J are the sky basis functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

SYMBOL = np.uint16
_KEY_SEED = 0x0E55


def symbol_keys(n_symbols: int) -> np.ndarray:
    """One random 64-bit number per symbol.

    The key of a multiset is the sum (mod 2**64) of its symbols' numbers, so it can be built up
    one bounce at a time and does not depend on order. Two different multisets collide with
    probability about 2**-64 per pair. The numbers only label histories; no result depends on them.
    """
    rng = np.random.default_rng(np.random.SeedSequence(_KEY_SEED))
    return rng.integers(0, 2**63, size=n_symbols, dtype=np.uint64) * 2 + 1


@dataclass
class Histories:
    """Accumulator for the histories of a block of ``n_pixels`` pixels.

    ``add`` buffers records; ``compact`` merges them (sort and merge), so memory is bounded by
    the number of distinct (pixel, multiset) pairs plus one buffer, not by symbols**depth.
    """

    n_pixels: int
    n_channels: int
    buffer_limit: int = 4_000_000
    # distinct multisets: key (n_u,), symbols (n_u, depth) with only the first length[i] valid
    key: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint64))
    symbols: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), SYMBOL))
    length: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    # merged (pixel, multiset) pairs
    pixel: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    uid: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    weight: np.ndarray = field(default=None)  # (n_pairs, n_channels) float64
    n_records: int = 0
    peak_bytes: int = 0
    _buffer: list = field(default_factory=list)
    _buffered: int = 0

    def __post_init__(self) -> None:
        if self.weight is None:
            self.weight = np.zeros((0, self.n_channels))

    def add(
        self,
        pixel: np.ndarray,
        key: np.ndarray,
        symbols: np.ndarray,
        channel: int,
        weight: np.ndarray,
    ) -> None:
        """Record paths.

        pixel: (n,) pixel index in the block. key: (n,) multiset key. symbols: (n, L) the symbols,
        all rows of one call having the same length L. weight: (n,) for ``channel``, or
        (n, k) for channels ``channel .. channel + k - 1``. Records with all weights zero are
        dropped.
        """
        weight = weight[:, None] if weight.ndim == 1 else weight
        keep = np.any(weight != 0, axis=1)
        if not keep.any():
            return
        full = np.zeros((int(keep.sum()), self.n_channels), np.float32)
        full[:, channel : channel + weight.shape[1]] = weight[keep]
        self._buffer.append((pixel[keep], key[keep], symbols[keep], full))
        self._buffered += len(full)
        self.n_records += len(full)
        if self._buffered >= self.buffer_limit:
            self.compact()

    def compact(self) -> None:
        """Sort the buffered records and merge them into the table."""
        if not self._buffer:
            return
        before = self.nbytes + sum(a.nbytes for rec in self._buffer for a in rec)
        depth = max([self.symbols.shape[1]] + [r[2].shape[1] for r in self._buffer])
        keys = np.concatenate([self.key] + [r[1] for r in self._buffer])
        syms = np.concatenate(
            [_pad(self.symbols, depth)] + [_pad(r[2], depth) for r in self._buffer]
        )
        lengths = np.concatenate(
            [self.length] + [np.full(len(r[1]), r[2].shape[1], np.int32) for r in self._buffer]
        )
        new_key, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        n_old = len(self.key)
        rec_uid = np.concatenate([inverse[:n_old][self.uid], inverse[n_old:]])
        pixels = np.concatenate([self.pixel] + [r[0] for r in self._buffer])
        weights = np.concatenate([self.weight] + [r[3] for r in self._buffer])
        pair = pixels.astype(np.int64) * len(new_key) + rec_uid
        new_pair, pair_of = np.unique(pair, return_inverse=True)
        merged = np.empty((len(new_pair), self.n_channels))
        for c in range(self.n_channels):
            merged[:, c] = np.bincount(pair_of, weights=weights[:, c], minlength=len(new_pair))
        working = before + keys.nbytes + syms.nbytes + weights.nbytes + 2 * pair.nbytes
        self.key, self.symbols, self.length = new_key, syms[first], lengths[first]
        self.pixel, self.uid = np.divmod(new_pair, len(new_key))
        self.weight = merged
        self._buffer, self._buffered = [], 0
        self.peak_bytes = max(self.peak_bytes, working + self.nbytes)

    @property
    def nbytes(self) -> int:
        """Bytes held by the merged table."""
        arrays = (self.key, self.symbols, self.length, self.pixel, self.uid, self.weight)
        return sum(a.nbytes for a in arrays)

    @property
    def n_histories(self) -> int:
        return len(self.key)

    @property
    def n_pairs(self) -> int:
        return len(self.pixel)

    def expand(self, spectra: np.ndarray, chunk: int = 32) -> np.ndarray:
        """Multiply by the spectra: ``T[c, p, l] = sum_h W[c, p, h] prod_i spectra[s_hi, l]``.

        spectra: (n_symbols, n_wavelengths), fractions 0-1 (exact zeros allowed). Returns
        (n_channels, n_pixels, n_wavelengths) float32. ``chunk`` wavelengths are shaded at a time,
        which bounds the memory of the history spectra to n_histories * chunk * 4 bytes.
        Raises ValueError for a symbol without a spectrum or a non-finite spectrum value.
        """
        self.compact()
        spectra = np.ascontiguousarray(spectra, np.float32)
        if not np.all(np.isfinite(spectra)):
            raise ValueError("spectra must be finite (NaN marks missing data and cannot be shaded)")
        valid = np.arange(self.symbols.shape[1])[None, :] < self.length[:, None]
        if valid.any() and self.symbols[valid].max() >= len(spectra):
            raise ValueError(f"spectra has {len(spectra)} rows; histories use a higher symbol")
        n_wl = spectra.shape[1]
        out = np.zeros((self.n_channels, self.n_pixels, n_wl), np.float32)
        if not self.n_pairs:
            return out
        # longest histories first, so that bounce i only touches a prefix of the rows
        order = np.argsort(-self.length, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        symbols, length = self.symbols[order], self.length[order]
        n_at_least = [int(np.sum(length > i)) for i in range(symbols.shape[1])]
        matrices = [
            sparse.csr_matrix(
                (self.weight[:, c].astype(np.float32), (self.pixel, rank[self.uid])),
                shape=(self.n_pixels, self.n_histories),
            )
            for c in range(self.n_channels)
        ]
        for start in range(0, n_wl, chunk):
            table = spectra[:, start : start + chunk]
            product = np.ones((self.n_histories, table.shape[1]), np.float32)
            for i, n in enumerate(n_at_least):
                product[:n] *= table[symbols[:n, i]]
            for c, matrix in enumerate(matrices):
                out[c, :, start : start + chunk] = matrix @ product
        return out


def _pad(symbols: np.ndarray, depth: int) -> np.ndarray:
    out = np.zeros((len(symbols), depth), SYMBOL)
    out[:, : symbols.shape[1]] = symbols
    return out


def dense_bytes(n_pixels: int, n_symbols: int, depth: int, n_channels: int) -> float:
    """Size of the prototype's dense buffer (ordered sequences, float32), for comparison."""
    return 4.0 * n_pixels * n_channels * sum(float(n_symbols) ** d for d in range(depth + 1))
