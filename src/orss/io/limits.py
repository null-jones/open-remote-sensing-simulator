"""Explicit limits that readers check before allocating or parsing anything.

Every file a reader opens is untrusted. Before any array is allocated or memory-mapped, the
declared dimensions and byte counts are compared with these limits; a file that exceeds them
raises :class:`orss.errors.LimitExceededError`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from orss.errors import CorruptProductError, InvalidProductError, LimitExceededError

__all__ = ["DEFAULT_READ_LIMITS", "ReadLimits", "check_layer_size"]

_MIB = 2**20
_GIB = 2**30


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadLimits:
    """Upper bounds for readers. All values are positive integers; all keyword-only.

    Attributes:
        max_rows: most image rows (lines) per layer. Default 65 536.
        max_cols: most image columns (samples) per layer. Default 65 536.
        max_bands: most bands per layer. Default 4 096.
        max_layer_bytes: most bytes of one layer's array (rows x cols x bands x item size),
            whether memory-mapped, read lazily or loaded. Default 32 GiB.
        max_layers: most layers in a product. Default 256.
        max_header_bytes: largest ENVI header. Default 1 MiB.
        max_metadata_bytes: largest JSON metadata or provenance file. Default 16 MiB.
        max_chunk_bytes: largest Zarr chunk, decoded or stored. Default 256 MiB.
        max_files: most files and directories in a Zarr store. Default 1 000 000.
    """

    max_rows: int = 65_536
    max_cols: int = 65_536
    max_bands: int = 4_096
    max_layer_bytes: int = 32 * _GIB
    max_layers: int = 256
    max_header_bytes: int = 1 * _MIB
    max_metadata_bytes: int = 16 * _MIB
    max_chunk_bytes: int = 256 * _MIB
    max_files: int = 1_000_000

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) is not int or value < 1:
                raise InvalidProductError(
                    f"ReadLimits.{f.name} must be a positive int, got {value!r}"
                )


DEFAULT_READ_LIMITS = ReadLimits()
"""The limits used when a reader is not given any."""


def check_layer_size(shape: tuple[int, ...], itemsize: int, limits: ReadLimits, what: str) -> int:
    """Check declared ``(rows, cols[, bands])`` and their byte count against ``limits``.

    Python integers are used throughout, so a hostile size cannot overflow. Returns the
    layer's byte count.

    Raises:
        CorruptProductError: a dimension or the item size is not a positive integer (a
            negative or zero declared size is never valid).
        LimitExceededError: any dimension or the byte count is above its limit.
    """
    for size in (*shape, itemsize):
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise CorruptProductError(
                f"{what}: declared shape {shape} with item size {itemsize} must be positive "
                "integers"
            )
    names = ("rows", "cols", "bands")
    bounds = (limits.max_rows, limits.max_cols, limits.max_bands)
    for axis, (size, bound, label) in enumerate(zip(shape, bounds, names, strict=False)):
        if size > bound:
            raise LimitExceededError(
                f"{what}: {size} {label} (axis {axis}) exceeds the limit of {bound}"
            )
    total = itemsize
    for size in shape:
        total *= size
    if total > limits.max_layer_bytes:
        raise LimitExceededError(
            f"{what}: {total} bytes exceeds the per-layer limit of {limits.max_layer_bytes}"
        )
    return total
