"""Path histories: which spectra each light path met, with its wavelength-independent weight.

A path's contribution to the transfer is ``weight * prod_i spectrum[symbol_i](lambda)``. The
product does not depend on the order of the symbols, so a history is a *multiset* of symbols.
:class:`Histories` stores one row per distinct multiset and, sparsely, the summed weight of every
(pixel, multiset) pair; :meth:`Histories.expand` multiplies the spectra in.

Channel 0 is the direct (sun) term, channels 1 to J the sky bases.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from orss.errors import RenderError

__all__ = ["Histories", "HistoryLimitError", "symbol_keys"]

SYMBOL = np.uint16
_KEY_SEED = 0x0E55


def _random_u64(stream: int, count: int) -> NDArray[np.uint64]:
    rng = np.random.default_rng(np.random.SeedSequence([_KEY_SEED, stream]))
    return rng.integers(0, 2**63, size=count, dtype=np.uint64) * 2 + 1


def symbol_keys(n_symbols: int) -> NDArray[np.uint64]:
    """One random 64-bit number per symbol.

    The key of a multiset is the sum (mod 2**64) of its symbols' numbers, so it is built one
    bounce at a time and does not depend on order. Two different multisets collide with
    probability about 2**-64. The numbers only label histories; no result depends on them.
    """
    return _random_u64(0, n_symbols)


def _group(values: NDArray[np.uint64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """(one index of each distinct value, the group of every value), groups sorted by value."""
    order = np.argsort(values)
    ordered = values[order]
    new = np.empty(len(values), bool)
    new[:1] = True
    np.not_equal(ordered[1:], ordered[:-1], out=new[1:])
    group = np.empty(len(values), np.int64)
    group[order] = np.cumsum(new) - 1
    return order[new], group


class HistoryLimitError(RenderError):
    """The histories of a block passed their limit: the renderer traces it as smaller ones."""


class Histories:
    """The histories of a block of ``n_pixels`` pixels.

    :meth:`add` buffers records and :meth:`compact` merges them, so memory is bounded by the
    distinct (pixel, multiset) pairs plus one buffer, not by symbols**depth. A merge that leaves
    :attr:`table_bytes` above ``limit_bytes`` raises :class:`HistoryLimitError`.
    """

    def __init__(
        self,
        n_pixels: int,
        n_channels: int,
        buffer_limit: int = 2_000_000,
        limit_bytes: int | None = None,
        hold: Callable[[int, int], None] | None = None,
    ) -> None:
        self.limit_bytes = limit_bytes
        self.hold = hold
        self.n_pixels = n_pixels
        self.n_channels = n_channels
        self.buffer_limit = buffer_limit
        self.n_records = 0
        self.peak_bytes = 0
        # distinct multisets, sorted by key
        self.key = np.zeros(0, np.uint64)
        self.symbols = np.zeros((0, 0), SYMBOL)
        self.length = np.zeros(0, np.int32)
        # merged (pixel, multiset) pairs
        self.pixel = np.zeros(0, np.int64)
        self.pair_key = np.zeros(0, np.uint64)
        self.weight = np.zeros((0, n_channels))
        self._salt = _random_u64(1, n_pixels)
        self._pair_hash = np.zeros(0, np.uint64)
        self._buffer: list[tuple[np.ndarray, ...]] = []
        self._buffered = 0

    @classmethod
    def from_merged(
        cls,
        n_pixels: int,
        n_channels: int,
        *,
        key: NDArray[np.uint64],
        symbols: np.ndarray,
        length: NDArray[np.int32],
        pixel: NDArray[np.int64],
        pair_key: NDArray[np.uint64],
        weight: NDArray[np.float64],
        n_records: int,
    ) -> Histories:
        """Histories merged elsewhere (the Rust loop): distinct multisets sorted by ``key``
        with their ``symbols`` and ``length``, and the distinct (pixel, key) pairs with their
        summed ``weight`` ``(pairs, n_channels)``, as :meth:`compact` leaves them."""
        out = cls(n_pixels, n_channels)
        out.key, out.symbols, out.length = key, symbols, length
        out.pixel, out.pair_key, out.weight = pixel, pair_key, weight
        out._pair_hash = pair_key + out._salt[pixel]
        out.n_records = n_records
        out.peak_bytes = out.nbytes
        return out

    def add(
        self,
        pixel: np.ndarray,
        key: np.ndarray,
        symbols: np.ndarray,
        length: np.ndarray,
        channel: int,
        weight: np.ndarray,
    ) -> None:
        """Record n paths.

        ``symbols`` is ``(n, L)`` of which row i uses the first ``length[i]``. ``weight`` is
        ``(n,)`` for ``channel`` or ``(n, k)`` for ``channel .. channel + k - 1``. Records
        whose weights are all zero are dropped.
        """
        if weight.ndim == 1:
            keep = weight != 0
            weight = weight[:, None]
        else:
            keep = np.any(weight != 0, axis=1)
        count = int(np.count_nonzero(keep))
        if not count:
            return
        if self.hold is not None:  # before the memory is taken
            self.hold(self.table_bytes, self._buffered + count)
        full = np.zeros((count, self.n_channels), np.float32)
        full[:, channel : channel + weight.shape[1]] = weight[keep]
        self._buffer.append((pixel[keep], key[keep], symbols[keep], length[keep], full))
        self._buffered += count
        self.n_records += count
        if self._buffered >= self.buffer_limit:
            self.compact()

    def compact(self) -> None:
        """Merge the buffered records into the table."""
        if not self._buffer:
            return
        buffered = self._buffer
        pixel = np.concatenate([b[0] for b in buffered]).astype(np.int64)
        key = np.concatenate([b[1] for b in buffered])
        length = np.concatenate([b[3] for b in buffered]).astype(np.int32)
        width = max([self.symbols.shape[1]] + [b[2].shape[1] for b in buffered])
        self._add_histories(key, buffered, length, width)

        pair_hash = np.concatenate([self._pair_hash, key + self._salt[pixel]])
        first, group = _group(pair_hash)
        merged = np.empty((len(first), self.n_channels))
        for c in range(self.n_channels):  # a column at a time: one copy of the weights
            column = np.concatenate([self.weight[:, c]] + [b[4][:, c] for b in buffered])
            merged[:, c] = np.bincount(group, weights=column, minlength=len(first))
        del group
        working = self.nbytes + 4 * pair_hash.nbytes + merged.nbytes
        self._pair_hash = pair_hash[first]
        del pair_hash
        self.weight = merged
        self.pixel = np.concatenate([self.pixel, pixel])[first]
        self.pair_key = np.concatenate([self.pair_key, key])[first]
        self._buffer, self._buffered = [], 0
        self.peak_bytes = max(self.peak_bytes, working + self.nbytes)
        if self.limit_bytes is not None and self.table_bytes > self.limit_bytes:
            raise HistoryLimitError(
                f"the path histories of {self.n_pixels} pixels passed {self.limit_bytes} bytes"
            )
        if self.hold is not None:
            self.hold(self.table_bytes, 0)

    def _add_histories(
        self,
        key: np.ndarray,
        buffered: list[tuple[np.ndarray, ...]],
        length: np.ndarray,
        width: int,
    ) -> None:
        if len(self.key):
            at = np.minimum(np.searchsorted(self.key, key), len(self.key) - 1)
            fresh = np.flatnonzero(self.key[at] != key)
        else:
            fresh = np.arange(len(key))
        if width > self.symbols.shape[1]:
            self.symbols = _pad(self.symbols, width)
        if not len(fresh):
            return
        first, _ = _group(key[fresh])
        chosen = fresh[first]
        symbols = np.zeros((len(chosen), width), SYMBOL)
        start = 0
        order = np.argsort(chosen)
        ordered = chosen[order]
        for record in buffered:
            stop = start + len(record[1])
            lo, hi = np.searchsorted(ordered, [start, stop])
            part = record[2]
            symbols[order[lo:hi], : part.shape[1]] = part[ordered[lo:hi] - start]
            start = stop
        keys = np.concatenate([self.key, key[chosen]])
        sort = np.argsort(keys)
        self.key = keys[sort]
        self.symbols = np.concatenate([self.symbols, symbols])[sort]
        self.length = np.concatenate([self.length, length[chosen]])[sort]

    @property
    def nbytes(self) -> int:
        """Bytes held by the merged table."""
        arrays = (
            self.key,
            self.symbols,
            self.length,
            self.pixel,
            self.pair_key,
            self.weight,
            self._pair_hash,
        )
        return sum(a.nbytes for a in arrays)

    @property
    def table_bytes(self) -> int:
        """Size of the merged table by its counts, the same on every machine: 24 B a (pixel,
        multiset) pair and 8 B a channel of it, 12 B a multiset and 2 B a symbol of its width."""
        pair, one = 24 + 8 * self.n_channels, 12 + 2 * self.symbols.shape[1]
        return self.n_pairs * pair + self.n_histories * one

    @property
    def n_histories(self) -> int:
        """Distinct multisets."""
        return len(self.key)

    @property
    def n_pairs(self) -> int:
        """Distinct (pixel, multiset) pairs."""
        return len(self.pixel)

    def expand(self, spectra: np.ndarray, chunk: int = 32) -> NDArray[np.float32]:
        """Multiply by the spectra: ``T[c, p, l] = sum_h W[c, p, h] prod_i spectra[s_hi, l]``.

        ``spectra`` is ``(n_symbols, n)``, fractions; NaN (missing) makes exactly the pixels
        and wavelengths whose paths met that spectrum NaN. Returns
        ``(n_channels, n_pixels, n)``. ``chunk`` wavelengths are shaded at a time.
        """
        self.compact()
        spectra = np.ascontiguousarray(spectra, np.float32)
        valid = np.arange(self.symbols.shape[1])[None, :] < self.length[:, None]
        if valid.any() and self.symbols[valid].max() >= len(spectra):
            raise ValueError(f"spectra has {len(spectra)} rows; histories use a higher symbol")
        n_wl = spectra.shape[1]
        out = np.zeros((self.n_channels, self.n_pixels, n_wl), np.float32)
        if not self.n_pairs:
            return out
        # longest histories first, so that factor i only touches a prefix of the rows
        order = np.argsort(-self.length, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        symbols, length = self.symbols[order], self.length[order]
        # the factors in the order of their symbols, not of the first path that met them, which
        # depends on the tile: the same bytes however a picture is cut
        padding = np.iinfo(SYMBOL).max
        symbols = np.sort(np.where(valid[order], symbols, padding), axis=1)
        n_at_least = [int(np.sum(length > i)) for i in range(symbols.shape[1])]
        column = rank[np.searchsorted(self.key, self.pair_key)]
        matrices: list[Any] = []
        for c in range(self.n_channels):
            used = self.weight[:, c] != 0
            matrices.append(
                sparse.csr_matrix(
                    (self.weight[used, c].astype(np.float32), (self.pixel[used], column[used])),
                    shape=(self.n_pixels, self.n_histories),
                )
            )
        for start in range(0, n_wl, chunk):
            table = spectra[:, start : start + chunk]
            product = np.ones((self.n_histories, table.shape[1]), np.float32)
            for i, n in enumerate(n_at_least):
                product[:n] *= table[symbols[:n, i]]
            for c, matrix in enumerate(matrices):
                out[c, :, start : start + chunk] = matrix @ product
        return out


def _pad(symbols: np.ndarray, width: int) -> np.ndarray:
    out = np.zeros((len(symbols), width), SYMBOL)
    out[:, : symbols.shape[1]] = symbols
    return out
