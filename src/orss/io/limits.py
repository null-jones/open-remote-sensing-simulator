"""Explicit limits that readers check before allocating or parsing anything.

Every file a reader opens is untrusted. Before any array is allocated or memory-mapped, the
declared dimensions and byte counts are compared with these limits; a file that exceeds them
raises :class:`orss.errors.LimitExceededError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

from orss.errors import CorruptProductError, InvalidProductError, LimitExceededError

__all__ = [
    "DEFAULT_READ_LIMITS",
    "ZSTD_FRAME_OVERHEAD_BYTES",
    "LimitProblem",
    "ReadLimits",
    "check_layer_size",
    "check_writable_layer",
    "layer_problems",
    "metadata_problems",
    "stored_chunk_limit",
    "zstd_compress_bound",
]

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
        max_total_metadata_bytes: most bytes of all ``zarr.json`` files of one Zarr store
            together. Default 32 MiB (parsing JSON takes several times its size in memory,
            so 32 layers of 16 MiB used to cost 3 GB).
        max_chunk_bytes: largest Zarr chunk *decoded* (``prod(chunk shape) x item size``).
            Default 256 MiB. The largest *stored* chunk file allowed is
            :func:`stored_chunk_limit` of it: the zstd worst case plus the crc32c trailer, so
            an incompressible chunk at the decoded limit is still readable.
        max_files: most files and directories in a Zarr store, and so most chunks. Default
            200 000: the largest legitimate layer under the other defaults (65 536 x 65 536
            float32 in 256 x 256 chunks) has 65 536 chunk files, and opening is linear in
            the count (measured in WP-1.7e: 0.08 s for 20 000 chunks, 0.3 s for 100 000).

    :meth:`untrusted` is a tighter preset for input from people or services you do not
    control (HTTP and MCP adapters).
    """

    max_rows: int = 65_536
    max_cols: int = 65_536
    max_bands: int = 4_096
    max_layer_bytes: int = 32 * _GIB
    max_layers: int = 256
    max_header_bytes: int = 1 * _MIB
    max_metadata_bytes: int = 16 * _MIB
    max_total_metadata_bytes: int = 32 * _MIB
    max_chunk_bytes: int = 256 * _MIB
    max_files: int = 200_000

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) is not int or value < 1:
                raise InvalidProductError(
                    f"ReadLimits.{f.name} must be a positive int, got {value!r}"
                )

    @classmethod
    def untrusted(cls) -> ReadLimits:
        """A tight preset for untrusted uploads (values and reasons):

        * ``max_rows`` = ``max_cols`` = 16 384: a 268-megapixel layer is already far larger
          than any simulated scene;
        * ``max_bands`` = 512: covers hyperspectral sensors (200-500 bands) at the native
          grid;
        * ``max_layer_bytes`` = 2 GiB: one layer fits in memory on a small server;
        * ``max_layers`` = 32: a product has a handful of layers;
        * ``max_header_bytes`` = 64 KiB: an ENVI header with 512 band names is ~20 KiB;
        * ``max_metadata_bytes`` = 1 MiB per JSON file and ``max_total_metadata_bytes`` =
          4 MiB for the store: provenance with a few hundred spectra is well below this;
        * ``max_chunk_bytes`` = 32 MiB: twice the writer's default chunk (16 MiB);
        * ``max_files`` = 20 000: opening such a store takes about 0.1 s and a 16 384 x
          16 384 layer fits in 256 x 256 chunks (4 096 files).
        """
        return cls(
            max_rows=16_384,
            max_cols=16_384,
            max_bands=512,
            max_layer_bytes=2 * _GIB,
            max_layers=32,
            max_header_bytes=64 * 1024,
            max_metadata_bytes=1 * _MIB,
            max_total_metadata_bytes=4 * _MIB,
            max_chunk_bytes=32 * _MIB,
            max_files=20_000,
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


ZSTD_FRAME_OVERHEAD_BYTES = 4
"""The crc32c checksum Zarr's ``crc32c`` codec appends to every stored chunk."""


def zstd_compress_bound(n: int) -> int:
    """zstd's documented worst-case compressed size of ``n`` bytes in one frame
    (``ZSTD_COMPRESSBOUND`` in ``zstd.h``): ``n + n // 256 + (128 KiB - n) // 2048`` for
    ``n < 128 KiB`` (the last term is 0 from there on). It includes the frame header, block
    headers and checksum.
    """
    small = ((128 * 1024 - n) >> 11) if n < 128 * 1024 else 0
    return n + (n >> 8) + small


def stored_chunk_limit(max_chunk_bytes: int) -> int:
    """Largest stored chunk file for a decoded limit: :func:`zstd_compress_bound` of it plus
    the crc32c trailer (:data:`ZSTD_FRAME_OVERHEAD_BYTES`). Data that does not compress grows
    by well under this (about 0.003 %), so a chunk at the decoded limit is always readable."""
    return zstd_compress_bound(max_chunk_bytes) + ZSTD_FRAME_OVERHEAD_BYTES


@dataclass(frozen=True, slots=True)
class LimitProblem:
    """One thing a reader with :class:`ReadLimits` would refuse to read.

    Attributes:
        field: the :class:`ReadLimits` field that is exceeded.
        layer: the layer at fault, or None for the store as a whole.
        size: what the layer or store would need, in the units of the field.
        limit: the field's value.
        message: the whole sentence for a person.
    """

    field: str
    layer: str | None
    size: int
    limit: int
    message: str


def layer_problems(
    name: str, shape: tuple[int, ...], itemsize: int, limits: ReadLimits = DEFAULT_READ_LIMITS
) -> list[LimitProblem]:
    """The dimensions and byte count of a ``(rows, cols[, bands])`` layer against ``limits``."""
    found: list[LimitProblem] = []
    names = ("max_rows", "max_cols", "max_bands")
    for axis, size in enumerate(shape):
        bound = getattr(limits, names[axis])
        if size > bound:
            message = (
                f"layer {name!r}: {size} {('rows', 'columns', 'bands')[axis]} exceeds "
                f"ReadLimits.{names[axis]} = {bound}, which readers apply by default; this "
                "product could not be read back"
            )
            found.append(LimitProblem(names[axis], name, size, bound, message))
    total = itemsize
    for size in shape:
        total *= size
    if total > limits.max_layer_bytes:
        message = (
            f"layer {name!r}: {total} bytes exceeds ReadLimits.max_layer_bytes = "
            f"{limits.max_layer_bytes}, which readers apply by default; this product could not "
            "be read back"
        )
        found.append(LimitProblem("max_layer_bytes", name, total, limits.max_layer_bytes, message))
    return found


def metadata_problems(
    sizes: Mapping[str, int], limits: ReadLimits = DEFAULT_READ_LIMITS
) -> list[LimitProblem]:
    """The byte counts of a store's metadata documents (by name) against ``limits``."""
    found: list[LimitProblem] = []
    for name, size in sizes.items():
        if size > limits.max_metadata_bytes:
            message = (
                f"the metadata {name!r} is {size} bytes, above ReadLimits.max_metadata_bytes = "
                f"{limits.max_metadata_bytes}, which readers apply by default"
            )
            found.append(
                LimitProblem("max_metadata_bytes", None, size, limits.max_metadata_bytes, message)
            )
    total = sum(sizes.values())
    if total > limits.max_total_metadata_bytes:
        message = (
            f"the metadata is {total} bytes together, above "
            f"ReadLimits.max_total_metadata_bytes = {limits.max_total_metadata_bytes}, which "
            "readers apply by default"
        )
        found.append(
            LimitProblem(
                "max_total_metadata_bytes", None, total, limits.max_total_metadata_bytes, message
            )
        )
    return found


def check_writable_layer(
    name: str, shape: tuple[int, ...], itemsize: int, limits: ReadLimits = DEFAULT_READ_LIMITS
) -> None:
    """Refuse a layer that a reader with ``limits`` (default: :data:`DEFAULT_READ_LIMITS`) would
    refuse, naming the limit, so a writer never produces a product nobody can read back.

    Raises:
        InvalidProductError: a dimension or the layer's byte count is above its limit.
    """
    for problem in layer_problems(name, shape, itemsize, limits):
        raise InvalidProductError(problem.message)
