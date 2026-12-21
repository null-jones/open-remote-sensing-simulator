"""Block sizes for reading a source that may be stored in chunks (shared by the writers and
the quick-look).

A lazy layer decodes a whole chunk to serve any read that touches it, so a reader that walks
the layer in blocks that cut through chunks decodes the same chunk once per block. Blocks that
are whole chunk rows (and, when one chunk row is too large, whole chunk columns) decode every
chunk at most once.
"""

from __future__ import annotations

__all__ = ["aligned_rows", "column_group"]


def aligned_rows(
    chunk_rows: int | None, row_cost: int, budget: int, *, allow_unaligned: bool = True
) -> int | None:
    """Rows per block: as many as fit in ``budget`` (``row_cost`` units per row, at least one),
    rounded down to a whole number of ``chunk_rows`` when the source has chunks and one such
    multiple still fits in twice the budget, so that no source chunk is decoded for two blocks.

    When even one chunk row exceeds twice the budget the rows cannot be aligned: the plain
    count is returned if ``allow_unaligned`` (the caller accepts decoding a chunk more than
    once), otherwise ``None`` (the caller must split the columns: :func:`column_group`).
    """
    fit = max(1, budget // row_cost)
    if not chunk_rows:
        return fit
    if fit >= chunk_rows:
        return fit // chunk_rows * chunk_rows
    if chunk_rows * row_cost <= 2 * budget:
        return chunk_rows
    return fit if allow_unaligned else None


def column_group(chunk_rows: int, chunk_cols: int, per_column_cost: int, budget: int) -> int:
    """Columns per block when a block of ``chunk_rows`` rows is read in groups of whole chunk
    columns: as many whole chunk columns as fit in ``budget`` (``per_column_cost`` units per
    row and column), never fewer than one. The block then costs at most
    ``max(budget, chunk_rows * chunk_cols * per_column_cost)``."""
    fit = budget // (chunk_rows * per_column_cost)
    return max(1, fit // chunk_cols) * chunk_cols
