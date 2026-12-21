"""WP-1.7i item 1: a lazy quick-look decodes every chunk at most once."""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.io.conftest import make_provenance

import orss.io.quicklook as ql
import orss.io.zarr_io as zarr_mod
from orss.io import BandTable, Layer, LayerKind, Product, read_zarr, render_quicklook, write_zarr
from orss.io._blocks import aligned_rows, column_group


def _store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int, int],
    chunks: tuple[int, int, int],
) -> tuple[Path, np.ndarray[Any, Any]]:
    """A float32 reflectance store with the given chunk shape (the writer only makes square
    chunks, so its default is patched for the write)."""
    rng = np.random.default_rng(np.random.SeedSequence(1701))
    data = rng.uniform(0.0, 1.0, shape).astype(np.float32)
    data[2, 3, 0] = np.nan
    table = BandTable(400.0 + 5.0 * np.arange(shape[2]))
    product = Product(
        (Layer("reflectance", data, LayerKind.REFLECTANCE, "1", table),), make_provenance()
    )
    with monkeypatch.context() as patch:
        patch.setattr(zarr_mod, "default_chunk_shape", lambda _shape, _itemsize: chunks)
        return write_zarr(product, tmp_path, "p.zarr"), data


class Spy:
    """Counts decodes of every chunk and records the size of every lazy read."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.chunks: collections.Counter[str] = collections.Counter()
        self.reads: list[tuple[int, ...]] = []
        real_chunk = zarr_mod._StoreGuard.read_chunk
        real_get = zarr_mod.ZarrLayer.__getitem__

        def read_chunk(guard: Any, key: str) -> bytes:
            self.chunks[key] += 1
            return real_chunk(guard, key)

        def getitem(layer: Any, key: Any) -> Any:
            block = real_get(layer, key)
            self.reads.append(tuple(block.shape))
            return block

        monkeypatch.setattr(zarr_mod._StoreGuard, "read_chunk", read_chunk)
        monkeypatch.setattr(zarr_mod.ZarrLayer, "__getitem__", getitem)


@pytest.mark.parametrize(
    ("shape", "chunks", "budget", "label"),
    [
        # reviewer's case, scaled: 1-column chunks of every row and band; one chunk row (16 x
        # 256 x span) is far above the budget, so blocks are groups of whole chunk columns
        ((16, 256, 24), (16, 1, 24), 1 << 13, "column-groups"),
        # chunk rows fit: blocks of whole chunk rows, all columns
        ((64, 48, 8), (8, 16, 8), 1 << 12, "chunk-rows"),
        # chunk rows that do not divide the factor, a ragged last chunk row and column
        ((50, 37, 6), (7, 5, 6), 1 << 11, "ragged"),
        # budget below one chunk: still one chunk per block, never split
        ((32, 32, 6), (16, 16, 6), 64, "chunk-above-budget"),
    ],
)
@pytest.mark.parametrize("max_dim", [1024, 9, 5])
def test_every_chunk_is_decoded_at_most_once_and_reads_stay_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int, int],
    chunks: tuple[int, int, int],
    budget: int,
    label: str,
    max_dim: int,
) -> None:
    """WP-1.7i item 1: a lazy quick-look (identity, and downsampled by mean) decodes each chunk
    at most once (counted at the store guard), reads exactly the chunks of the layer, and no
    single read holds more than max(budget, chunk_rows x chunk_cols x shown-band span) samples;
    the image equals the one rendered from the same data in memory."""
    store, data = _store(tmp_path, monkeypatch, shape, chunks)
    monkeypatch.setattr(ql, "_BLOCK_SAMPLES", budget)
    expected = render_quicklook(
        Layer(
            "reflectance",
            data,
            LayerKind.REFLECTANCE,
            "1",
            BandTable(400.0 + 5.0 * np.arange(shape[2])),
        ),
        max_dim=max_dim,
    )
    spy = Spy(monkeypatch)
    with read_zarr(store) as opened:
        result = render_quicklook(opened["reflectance"], max_dim=max_dim)
    n_chunks = -(-shape[0] // chunks[0]) * -(-shape[1] // chunks[1])
    assert len(spy.chunks) == n_chunks, label
    assert max(spy.chunks.values()) == 1, (label, spy.chunks.most_common(3))
    span = max(result.band_indices) - min(result.band_indices) + 1
    bound = max(budget, chunks[0] * chunks[1] * span)
    assert max(int(np.prod(r)) // r[2] * span for r in spy.reads) <= bound, (label, spy.reads[:3])
    assert result.png == expected.png  # same pixels as from memory (means in other block order)


def test_a_chunk_row_too_large_for_the_budget_is_read_in_groups_of_whole_chunk_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7i item 1: with chunk (16, 4, 24) and a budget of 4096 samples, a block is 16 rows
    by whole multiples of 4 columns: width = floor(4096 / (16 x span)) rounded down to a multiple
    of 4, at least 4; every read's width is a multiple of 4 or the ragged edge."""
    store, _ = _store(tmp_path, monkeypatch, (16, 100, 24), (16, 4, 24))
    monkeypatch.setattr(ql, "_BLOCK_SAMPLES", 4096)
    spy = Spy(monkeypatch)
    with read_zarr(store) as opened:
        result = render_quicklook(opened["reflectance"], max_dim=1024)
    span = max(result.band_indices) - min(result.band_indices) + 1
    group = max(1, 4096 // (16 * span) // 4) * 4
    assert group >= 4
    widths = [r[1] for r in spy.reads]
    assert all(r[0] == 16 for r in spy.reads)
    assert all(w == group or w == 100 - (100 // group) * group for w in widths), (group, widths)
    assert max(spy.chunks.values()) == 1


def test_the_old_blocking_decoded_chunks_many_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7i item 1 (the defect, kept as a measure): reading the same store in blocks of
    unaligned rows decodes each chunk once per block, which is what the old code did (one row
    per block here: 16 decodes of every chunk). The test shows the Spy sees repeated decodes
    when reads are not aligned, so the assertions above can fail."""
    store, _ = _store(tmp_path, monkeypatch, (16, 8, 6), (16, 1, 6))
    spy = Spy(monkeypatch)
    with read_zarr(store) as opened:
        layer = opened["reflectance"]
        for row in range(16):
            layer[row : row + 1, :, 0:2]
    assert max(spy.chunks.values()) == 16


def test_aligned_rows_and_column_group_follow_their_rules() -> None:
    """WP-1.7i item 1: the shared helpers, by hand. Budget 1000, 10 per row: 100 rows fit; chunk
    rows 8 -> 96 (a multiple); chunk rows 150 (one chunk row costs 1500 <= 2000) -> 150; chunk
    rows 300 (3000 > 2000): unaligned 100 when allowed, None when not. No chunks -> 100.
    column_group: chunk 16 x 4, 6 per column, budget 4096 -> 4096 // 96 = 42 -> 40; a budget
    below one chunk column still gives one chunk (4)."""
    assert aligned_rows(None, 10, 1000) == 100
    assert aligned_rows(8, 10, 1000) == 96
    assert aligned_rows(150, 10, 1000) == 150
    assert aligned_rows(300, 10, 1000) == 100
    assert aligned_rows(300, 10, 1000, allow_unaligned=False) is None
    assert aligned_rows(8, 5000, 1000) == 1  # one row exceeds the budget: one row, unaligned
    assert column_group(16, 4, 6, 4096) == 40
    assert column_group(16, 4, 6, 10) == 4
