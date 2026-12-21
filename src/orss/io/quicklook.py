"""Quick-look PNG images of a layer: three bands as RGB, or one band as grey.

Algorithm (every step stated so a reader can reproduce a pixel by hand):

1. **Bands.** ``bands=i`` (grey) or ``bands=(r, g, b)`` by 0-based index; or
   ``wavelength_nm=w`` / ``(wr, wg, wb)``, each mapped to the band whose centre is nearest
   (ties to the lower index). Default: a 2-D or single-band layer is grey; a layer with a
   band table and at least three bands uses the bands nearest
   :data:`DEFAULT_RGB_WAVELENGTHS_NM` (640, 550, 460 nm); otherwise you must choose.
2. **Validity.** A sample is invalid if it is NaN or infinite, or equals the layer's integer
   ``nodata``; an integer ``nodata`` is compared in the layer's own integer type (never after
   a conversion to float). Bool layers are 0 and 1.
3. **Downsampling.** ``f = ceil(max(rows, cols) / max_dim)``. Output is
   ``ceil(rows / f) x ceil(cols / f)``; ``f = 1`` keeps every sample unchanged. For ``f > 1``:

   * **mean** (the default; radiance, reflectance, DN and other measured layers): each output
     pixel is the mean of the valid samples in its ``f x f`` block (edge blocks are smaller);
     a block with no valid sample is invalid. Integer samples are averaged in float64.
   * **nearest** (layers of kind ``mask``, whose values are class ids or flags that an
     average would invent; or ``categorical=True``): each output pixel is the single source
     sample at offset ``min(f, remaining) // 2`` into its block (the centre, upper-centre
     for even blocks), in both directions. It is invalid if that sample is invalid. No new
     value is ever produced.
4. **Stretch.** Per channel, ``lo`` and ``hi`` are the ``percentiles`` (default 2 and 98,
   NumPy's linear method, interpolated as ``a (1 - w) + b w`` so it cannot overflow) of the
   channel's valid output pixels. Then ``t = clip((v - lo) / (hi - lo), 0, 1)``; if
   ``hi == lo``, ``t`` is 0 below, 1 above and 0.5 at that value. Integer channels (which
   are integers unless block-averaged) are shifted by their smallest valid value in integer
   arithmetic before the conversion to float, so distinct integers within the stretch range
   stay distinct (uint64 ``2**60 ... 2**60 + 3`` gives four levels). If ``hi - lo`` would
   overflow float64, ``t`` is computed with every term halved.
5. **Gamma.** ``t = t ** (1 / gamma)`` (default ``gamma = 1``; above 1 brightens).
6. **Quantise.** ``floor(255 t + 0.5)`` as uint8. A pixel is shown as no-data if any of its
   channels is invalid: opaque :data:`DEFAULT_NODATA_RGB` magenta (255, 0, 255), or, with
   ``transparent_nodata=True``, an RGBA image with alpha 0 there (and 255 elsewhere).

Grey images are written as RGB (three equal channels) so that no-data magenta stays
distinct. Encoding is pinned (Pillow PNG, ``compress_level`` :data:`PNG_COMPRESS_LEVEL`, no
optimisation, no text, time, gamma or colour-profile chunks), so the same input and options
give the same bytes with the same NumPy, Pillow and zlib builds.

Memory and reads: the bands to show are read together in blocks and reduced as they are read:
rows are summed with ``numpy.add.reduceat``, then columns, so no ``f x f`` expansion exists and
a block that begins or ends inside an output pixel adds its partial sums into running
per-output-pixel sums. Peak working memory is a small multiple (about 5) of one block of source
samples plus the output image, for every aspect ratio and ``max_dim``.

* A layer in memory is read in blocks of whole source rows of about :data:`_BLOCK_SAMPLES`
  samples (at least one row), each row once.
* A lazy layer stored in chunks is read in blocks of whole chunk rows (and, if one chunk row
  of the shown bands exceeds twice :data:`_BLOCK_SAMPLES` samples, one chunk row at a time in
  groups of whole chunk columns), so that **every chunk is decoded at most once**. A block holds
  at most ``max(_BLOCK_SAMPLES, chunk_rows x chunk_cols x shown-band span)`` samples. (Zarr also
  holds each decoded chunk, all bands of it, while serving a block.)
"""

from __future__ import annotations

import io
import math
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from orss.errors import InvalidProductError
from orss.io._blocks import aligned_rows, column_group
from orss.io._fs import atomic_file
from orss.io.product import BandTable, Layer, LayerKind
from orss.io.zarr_io import ZarrLayer

__all__ = [
    "DEFAULT_MAX_DIM",
    "DEFAULT_NODATA_RGB",
    "DEFAULT_PERCENTILES",
    "DEFAULT_RGB_WAVELENGTHS_NM",
    "MAX_DIM_LIMIT",
    "PNG_COMPRESS_LEVEL",
    "Quicklook",
    "render_quicklook",
    "write_quicklook",
]

DEFAULT_PERCENTILES = (2.0, 98.0)
DEFAULT_RGB_WAVELENGTHS_NM = (640.0, 550.0, 460.0)
DEFAULT_MAX_DIM = 1024
"""Default bound on the output's width and height, pixels."""
MAX_DIM_LIMIT = 8192
"""Largest ``max_dim`` accepted."""
DEFAULT_NODATA_RGB = (255, 0, 255)
PNG_COMPRESS_LEVEL = 6
_BLOCK_SAMPLES = 1 << 22

type Source = Layer | ZarrLayer | NDArray[Any]


@dataclass(frozen=True, slots=True)
class Quicklook:
    """A rendered quick-look: PNG bytes plus what was shown.

    Attributes:
        png: the encoded PNG, ready to send or write.
        width, height: output size, pixels.
        mode: ``"RGB"`` or ``"RGBA"``.
        band_indices: the band shown in each channel (one index for grey; empty for a
            2-D source).
        wavelength_nm: centres of those bands, nm, or ``None`` without a band table.
        stretch: ``(lo, hi)`` per channel in data units (NaN if the channel had no valid
            pixel).
        downsample_factor: ``f`` (1 = full resolution).
        downsample: ``"mean"`` or ``"nearest"`` (how ``f > 1`` was reduced).
        percentiles, gamma: the options used.
    """

    png: bytes
    width: int
    height: int
    mode: Literal["RGB", "RGBA"]
    band_indices: tuple[int, ...]
    wavelength_nm: tuple[float, ...] | None
    stretch: tuple[tuple[float, float], ...]
    downsample_factor: int
    percentiles: tuple[float, float]
    gamma: float
    downsample: Literal["mean", "nearest"] = "mean"


type _Read = Callable[[int, int, int, int, int | None, int | None], Any]
"""``read(r0, r1, c0, c1, b0, b1)``: rows ``r0:r1``, columns ``c0:c1`` (``None`` for 2-D: the
bands ``b0:b1``). A block that spans every column is read with ``:`` for the columns."""


def _reader(data: Any, three_d: bool, cols: int) -> _Read:
    def read(r0: int, r1: int, c0: int, c1: int, b0: int | None, b1: int | None) -> Any:
        columns = slice(None) if c0 == 0 and c1 == cols else slice(c0, c1)
        if three_d:
            return data[r0:r1, columns, b0:b1]
        return data[r0:r1] if columns == slice(None) else data[r0:r1, columns]

    return read


def _source_parts(
    source: object, band_table: BandTable | None, nodata: int | None
) -> tuple[tuple[int, ...], BandTable | None, int | None, _Read, bool, tuple[int, int] | None]:
    """Shape, band table, integer nodata, reader, whether the source is categorical, and the
    source's (chunk rows, chunk columns) when it is stored in chunks (a lazy layer)."""
    if isinstance(source, Layer | ZarrLayer):
        if band_table is not None or nodata is not None:
            raise InvalidProductError(
                "band_table and nodata come from the layer; pass them only with a plain array"
            )
        layer_nodata = source.nodata if isinstance(source.nodata, int) else None
        categorical = source.kind is LayerKind.MASK
        target = source.data if isinstance(source, Layer) else source
        chunks = (
            (int(source.chunks[0]), int(source.chunks[1]))
            if isinstance(source, ZarrLayer)
            else None
        )
        return (
            source.shape,
            source.bands,
            layer_nodata,
            _reader(target, len(source.shape) == 3, source.shape[1]),
            categorical,
            chunks,
        )
    if isinstance(source, np.ndarray):
        if source.ndim not in (2, 3) or min(source.shape) < 1:
            raise InvalidProductError(
                "a quick-look needs a (rows, cols) or (rows, cols, bands) array, "
                f"got {source.shape}"
            )
        if source.dtype.kind not in "biuf":
            raise InvalidProductError(f"cannot show an array of dtype {source.dtype}")
        if band_table is not None:
            if not isinstance(band_table, BandTable) or source.ndim != 3:
                raise InvalidProductError("band_table must be a BandTable for a 3-D array")
            if len(band_table) != source.shape[2]:
                raise InvalidProductError(
                    f"band_table has {len(band_table)} bands, the array {source.shape[2]}"
                )
        if nodata is not None and (isinstance(nodata, bool) or not isinstance(nodata, int)):
            raise InvalidProductError(f"nodata must be an int (floats use NaN), got {nodata!r}")
        shape = tuple(int(n) for n in source.shape)
        return shape, band_table, nodata, _reader(source, source.ndim == 3, shape[1]), False, None
    raise InvalidProductError(
        f"quick-look source must be a Layer, ZarrLayer or numpy array, got {type(source).__name__}"
    )


def _as_tuple(value: Any) -> tuple[Any, ...]:
    """A scalar (Python or NumPy) as a 1-tuple, a sequence or 1-D array as a tuple."""
    if isinstance(value, str | bytes) or np.ndim(value) == 0:
        return (value,)
    return tuple(value)


def _select_bands(
    shape: tuple[int, ...],
    table: BandTable | None,
    bands: int | Sequence[int] | None,
    wavelength_nm: float | Sequence[float] | None,
) -> tuple[int, ...] | None:
    """Band index per channel, or ``None`` for a 2-D source."""
    if len(shape) == 2:
        if bands is not None or wavelength_nm is not None:
            raise InvalidProductError("a 2-D source has no bands to choose")
        return None
    n_bands = shape[2]
    if bands is not None and wavelength_nm is not None:
        raise InvalidProductError("pass either bands or wavelength_nm, not both")
    if bands is not None:
        chosen = _as_tuple(bands)
        if len(chosen) not in (1, 3):
            raise InvalidProductError(f"choose one band or three, got {len(chosen)}")
        for index in chosen:
            if isinstance(index, bool) or not isinstance(index, int | np.integer):
                raise InvalidProductError(f"band indices must be ints, got {index!r}")
            if not 0 <= int(index) < n_bands:
                raise InvalidProductError(
                    f"band index {index} is out of range: the layer has bands 0 to {n_bands - 1}"
                )
        return tuple(int(i) for i in chosen)
    if wavelength_nm is not None:
        if table is None:
            raise InvalidProductError("choosing by wavelength needs a band table")
        targets = tuple(
            float(w) if isinstance(w, int | float | np.integer | np.floating) else w
            for w in _as_tuple(wavelength_nm)
        )
        if len(targets) not in (1, 3):
            raise InvalidProductError(f"choose one wavelength or three, got {len(targets)}")
        return tuple(table.nearest_band(w) for w in targets)
    if n_bands == 1:
        return (0,)
    if table is not None and n_bands >= 3:
        return tuple(table.nearest_band(w) for w in DEFAULT_RGB_WAVELENGTHS_NM)
    raise InvalidProductError(
        f"the layer has {n_bands} bands and no band table: pass bands=i or bands=(r, g, b)"
    )


@dataclass(slots=True)
class _Plane:
    """One reduced channel: ``values`` (the source's integer dtype, or float64) and ``valid``."""

    values: NDArray[Any]
    valid: NDArray[np.bool_]


def _row_blocks(rows: int, cols: int, span: int, factor: int) -> Iterator[tuple[int, int]]:
    """``(r0, r1)`` row blocks of at most ``_BLOCK_SAMPLES`` samples (at least one row), for a
    source without chunks (an in-memory array).

    A block's length is a multiple of ``factor``, or it is shorter than ``factor`` and ends at
    a multiple (so that, for the in-memory sources, a block is whole output rows whenever it
    can be).
    """
    per_block = max(1, _BLOCK_SAMPLES // (cols * span))
    step = per_block // factor * factor if per_block >= factor else per_block
    r0 = 0
    while r0 < rows:
        r1 = min(r0 + step, rows)
        if step % factor:
            r1 = min(r1, (r0 // factor + 1) * factor)
        yield r0, r1
        r0 = r1


def _segments(length: int, origin: int, step: int) -> Iterator[tuple[int, int]]:
    """``(a, b)`` covering ``0:length`` of a window that starts at source index ``origin``, cut
    where the source index is a multiple of ``step``."""
    a = 0
    while a < length:
        b = min(length, ((origin + a) // step + 1) * step - origin)
        yield a, b
        a = b


def _blocks(
    rows: int,
    cols: int,
    span: int,
    factor: int,
    chunks: tuple[int, int] | None,
    origin: tuple[int, int] = (0, 0),
) -> Iterator[tuple[int, int, int, int]]:
    """``(r0, r1, c0, c1)`` blocks that cover the layer once, in reading order.

    Without chunks: :func:`_row_blocks` with every column. With the source's chunks
    ``(chunk_rows, chunk_cols)``: blocks of whole chunk rows (:func:`aligned_rows`) holding
    every column while that fits the budget, otherwise one chunk row at a time in groups of
    whole chunk columns (:func:`column_group`). Every block then lies within whole chunks, so a
    source chunk is decoded for one block only. A block holds at most
    ``max(_BLOCK_SAMPLES, chunk_rows * chunk_cols * span)`` samples (one chunk row of
    one chunk column, when a single chunk column of the shown bands is above the budget).
    """
    if chunks is None:
        for r0, r1 in _row_blocks(rows, cols, span, factor):
            yield r0, r1, 0, cols
        return
    chunk_rows, chunk_cols = chunks
    if origin != (0, 0):  # a window: one chunk row at a time, cut on the source's chunks
        width = column_group(chunk_rows, chunk_cols, span, _BLOCK_SAMPLES)
        for r0, r1 in _segments(rows, origin[0], chunk_rows):
            for c0, c1 in _segments(cols, origin[1], width):
                yield r0, r1, c0, c1
        return
    step = aligned_rows(chunk_rows, cols * span, _BLOCK_SAMPLES, allow_unaligned=False)
    if step is not None:
        for r0 in range(0, rows, step):
            yield r0, min(r0 + step, rows), 0, cols
        return
    group = column_group(chunk_rows, chunk_cols, span, _BLOCK_SAMPLES)
    for r0 in range(0, rows, chunk_rows):
        for c0 in range(0, cols, group):
            yield r0, min(r0 + chunk_rows, rows), c0, min(c0 + group, cols)


def _valid_mask(values: NDArray[Any], nodata: int | None) -> NDArray[np.bool_]:
    """Finite and not ``nodata``; the integer ``nodata`` is compared in the array's own dtype."""
    valid = np.isfinite(values) if values.dtype.kind == "f" else np.ones(values.shape, dtype=bool)
    if nodata is not None:
        valid &= values != nodata
    return valid


def _nearest_positions(length: int, factor: int) -> NDArray[np.intp]:
    """Source index chosen for each output pixel by nearest downsampling (see module doc)."""
    starts = np.arange(0, length, factor, dtype=np.intp)
    picks: NDArray[np.intp] = starts + np.minimum(factor, length - starts) // 2
    return picks


def _reduce_planes(
    read: _Read,
    bands: tuple[int, ...] | None,
    shape: tuple[int, int],
    factor: int,
    nodata: int | None,
    *,
    nearest: bool,
    chunks: tuple[int, int] | None = None,
    origin: tuple[int, int] = (0, 0),
) -> list[_Plane]:
    """Reduce the shown bands together, reading every source sample once (see module doc)."""
    rows, cols = shape
    out_rows, out_cols = -(-rows // factor), -(-cols // factor)
    chosen: tuple[int | None, ...] = (None,) if bands is None else bands
    b0 = None if bands is None else min(bands)
    b1 = None if bands is None else max(bands) + 1
    span = 1 if b0 is None or b1 is None else b1 - b0
    n = len(chosen)
    identity = factor == 1
    pick_rows = _nearest_positions(rows, factor) if nearest and not identity else None
    pick_cols = _nearest_positions(cols, factor) if nearest and not identity else None
    # Mean path: running sums scaled by 2**-shift (exact) so the sums of up to f*f values of
    # magnitude up to float64's maximum cannot overflow.
    shift = (factor * factor).bit_length()
    scale = 2.0**-shift
    sums = [np.zeros((out_rows, out_cols)) for _ in range(n)] if pick_rows is None else []
    counts = [np.zeros((out_rows, out_cols), np.int64) for _ in range(n)] if sums else []
    direct = identity or pick_rows is not None
    planes: list[_Plane] = []
    for r0, r1, c0, c1 in _blocks(rows, cols, span, factor, chunks, origin):
        oy, ox = origin
        block = np.asarray(read(r0 + oy, r1 + oy, c0 + ox, c1 + ox, b0, b1))
        if block.dtype == np.bool_:
            block = block.view(np.uint8)
        if direct and not planes:
            planes = [
                _Plane(
                    np.empty((out_rows, out_cols), block.dtype),
                    np.zeros((out_rows, out_cols), bool),
                )
                for _ in range(n)
            ]
        for k, band in enumerate(chosen):
            sub = block if band is None or b0 is None else block[:, :, band - b0]
            if identity:
                planes[k].values[r0:r1, c0:c1] = sub
                planes[k].valid[r0:r1, c0:c1] = _valid_mask(sub, nodata)
            elif pick_rows is not None and pick_cols is not None:
                i0, i1 = np.searchsorted(pick_rows, [r0, r1])
                j0, j1 = np.searchsorted(pick_cols, [c0, c1])
                picked = sub[pick_rows[i0:i1] - r0][:, pick_cols[j0:j1] - c0]
                planes[k].values[i0:i1, j0:j1] = picked
                planes[k].valid[i0:i1, j0:j1] = _valid_mask(picked, nodata)
            else:
                _accumulate(sub, nodata, factor, scale, (r0, c0), sums[k], counts[k])
    if direct:
        return planes
    result = []
    for total, number in zip(sums, counts, strict=True):
        has = number > 0
        mean = np.zeros_like(total)
        np.divide(total, number, out=mean, where=has)
        result.append(_Plane(mean * 2.0**shift, has))
    return result


def _group_starts(origin: int, length: int, factor: int) -> NDArray[np.intp]:
    """Starts, within a block that begins at source index ``origin``, of the groups of
    ``factor`` source samples that make one output sample each (the first group may be partial
    when the block begins inside an output sample)."""
    starts = np.arange((-origin) % factor, length, factor, dtype=np.intp)
    if starts.size == 0 or starts[0] != 0:
        starts = np.concatenate([np.zeros(1, dtype=np.intp), starts])
    return starts


def _accumulate(
    sub: NDArray[Any],
    nodata: int | None,
    factor: int,
    scale: float,
    origin: tuple[int, int],
    sums: NDArray[np.float64],
    counts: NDArray[np.int64],
) -> None:
    """Add a block's per-output-pixel sums and counts of valid samples into the accumulators.

    ``origin`` is the block's first (row, column) in the source. Samples are summed in the
    groups of ``factor`` that make one output pixel (a block may begin or end inside one: its
    partial sum is added to the running sum), rows first with ``add.reduceat``, then columns;
    the largest temporaries are one float64 copy of the block and its validity mask.
    """
    valid = _valid_mask(sub, nodata)
    values = sub.astype(np.float64)
    values[~valid] = 0.0
    values *= scale
    row_starts = _group_starts(origin[0], values.shape[0], factor)
    col_starts = _group_starts(origin[1], values.shape[1], factor)
    by_row = np.add.reduceat(values, row_starts, axis=0)
    del values
    count_by_row = np.add.reduceat(valid, row_starts, axis=0, dtype=np.int64)
    r0, c0 = origin[0] // factor, origin[1] // factor
    n_rows, n_cols = row_starts.size, col_starts.size
    sums[r0 : r0 + n_rows, c0 : c0 + n_cols] += np.add.reduceat(by_row, col_starts, axis=1)
    counts[r0 : r0 + n_rows, c0 : c0 + n_cols] += np.add.reduceat(count_by_row, col_starts, axis=1)


def _percentile(ordered: NDArray[np.float64], percent: float) -> float:
    """NumPy's linear percentile of sorted data, written ``a (1 - w) + b w`` (no overflow)."""
    virtual = (ordered.size - 1) * (percent / 100.0)
    below = math.floor(virtual)
    above = min(below + 1, ordered.size - 1)
    weight = virtual - below
    return float(ordered[below]) * (1.0 - weight) + float(ordered[above]) * weight


def _stretch(
    plane: _Plane,
    percentiles: tuple[float, float],
    gamma: float,
    fixed: tuple[float, float] | None = None,
) -> tuple[NDArray[np.uint8], tuple[float, float]]:
    """8-bit levels of a plane (0 where invalid) and its ``(lo, hi)`` in data units."""
    valid = plane.valid
    if not valid.any():
        return np.zeros(valid.shape, dtype=np.uint8), (math.nan, math.nan)
    values = plane.values
    offset = 0.0
    if values.dtype.kind == "f":
        values = values.astype(np.float64)
    else:
        # Shift by the smallest valid value in unsigned 64-bit arithmetic (wrapping, exact for
        # int64 and uint64 alike) before converting, so large neighbours stay distinct.
        wide = np.uint64 if values.dtype.kind == "u" else np.int64
        smallest = values[valid].min().astype(wide)
        with np.errstate(over="ignore"):
            shifted = values.astype(np.uint64) - np.asarray(smallest).astype(np.uint64)
        values = shifted.astype(np.float64)
        offset = float(smallest)
    if fixed is None:
        ordered = np.sort(values[valid])
        lo, hi = (_percentile(ordered, p) for p in percentiles)
    else:
        lo, hi = fixed[0] - offset, fixed[1] - offset
    with np.errstate(invalid="ignore", over="ignore"):
        if hi > lo:
            if math.isfinite(hi - lo):
                t = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
            else:  # the range exceeds float64's maximum: halve every term
                t = np.clip((values * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5), 0.0, 1.0)
        else:
            t = np.where(values > hi, 1.0, np.where(values < lo, 0.0, 0.5))
        if gamma != 1.0:
            t = t ** (1.0 / gamma)
        quantised = np.floor(t * 255.0 + 0.5)
    quantised = np.where(valid & np.isfinite(quantised), quantised, 0.0)
    return quantised.astype(np.uint8), (offset + lo, offset + hi)


def _fixed_stretch(
    stretch: Sequence[tuple[float, float]] | None, channels: int
) -> list[tuple[float, float] | None]:
    """One ``(lo, hi)`` or ``None`` (use percentiles) per channel."""
    if stretch is None:
        return [None] * channels
    pairs = [(float(lo), float(hi)) for lo, hi in stretch]
    if len(pairs) == 1:
        pairs *= channels
    if len(pairs) != channels:
        raise InvalidProductError(
            f"stretch must give one (lo, hi) pair or one per channel ({channels}), got {len(pairs)}"
        )
    for lo, hi in pairs:
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise InvalidProductError(f"stretch limits must be finite with lo < hi, got {lo, hi}")
    return list(pairs)


def _check_window(window: Sequence[int], rows: int, cols: int) -> tuple[int, int, int, int]:
    row, col, height, width = window
    for name, value, low, high in (
        ("row", row, 0, rows - 1),
        ("col", col, 0, cols - 1),
        ("rows", height, 1, rows - row),
        ("cols", width, 1, cols - col),
    ):
        if type(value) is not int or not low <= value <= high:
            raise InvalidProductError(f"window {name} must be from {low} to {high}, got {value!r}")
    return row, col, height, width


def _check_options(
    percentiles: Sequence[float], gamma: float, nodata_rgb: Sequence[int], max_dim: int
) -> tuple[tuple[float, float], float, tuple[int, int, int]]:
    try:
        lo, hi = (float(p) for p in percentiles)
    except (TypeError, ValueError) as exc:
        raise InvalidProductError("percentiles must be two numbers (low, high)") from exc
    if not (0.0 <= lo < hi <= 100.0):
        raise InvalidProductError(f"percentiles must satisfy 0 <= low < high <= 100, got {lo, hi}")
    if isinstance(gamma, bool) or not isinstance(gamma, int | float):
        raise InvalidProductError(f"gamma must be a number, got {gamma!r}")
    if not (math.isfinite(gamma) and gamma > 0.0):
        raise InvalidProductError(f"gamma must be finite and > 0, got {gamma!r}")
    rgb = tuple(nodata_rgb)
    if len(rgb) != 3 or not all(type(c) is int and 0 <= c <= 255 for c in rgb):
        raise InvalidProductError(f"nodata_rgb must be three ints 0-255, got {nodata_rgb!r}")
    if type(max_dim) is not int or not 1 <= max_dim <= MAX_DIM_LIMIT:
        raise InvalidProductError(
            f"max_dim must be an int from 1 to {MAX_DIM_LIMIT}, got {max_dim!r}"
        )
    return (lo, hi), float(gamma), (rgb[0], rgb[1], rgb[2])


def render_quicklook(
    source: Source,
    *,
    bands: int | Sequence[int] | None = None,
    wavelength_nm: float | Sequence[float] | None = None,
    band_table: BandTable | None = None,
    nodata: int | None = None,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    gamma: float = 1.0,
    nodata_rgb: Sequence[int] = DEFAULT_NODATA_RGB,
    transparent_nodata: bool = False,
    max_dim: int = DEFAULT_MAX_DIM,
    categorical: bool | None = None,
    stretch: Sequence[tuple[float, float]] | None = None,
    window: tuple[int, int, int, int] | None = None,
) -> Quicklook:
    """Render a quick-look PNG in memory (see the module docstring for the algorithm).

    Args:
        source: a :class:`Layer`, a :class:`ZarrLayer` (read lazily), or a NumPy array
            ``(rows, cols)`` / ``(rows, cols, bands)``.
        bands: one band index (grey) or three (R, G, B), 0-based.
        wavelength_nm: one or three wavelengths, nm; nearest band centre each.
        band_table, nodata: only with a plain array (a layer carries its own).
        percentiles: ``(low, high)`` stretch percentiles, default (2, 98).
        gamma: display gamma, default 1.
        nodata_rgb: colour of invalid pixels, default magenta (255, 0, 255).
        transparent_nodata: make invalid pixels transparent instead (RGBA output).
        max_dim: largest output width or height, default 1024, at most 8192.
        categorical: downsample by nearest sample instead of mean. Default ``None``: true for a
            layer of kind ``mask``, false otherwise (see the module docstring).
        stretch: fixed ``(lo, hi)`` limits in data units, one pair for every channel or one per
            channel, instead of ``percentiles``.
        window: ``(row, col, rows, cols)`` of the part of the source to show; downsampling
            blocks start at its top left corner. Only the chunks it touches are read.

    Raises:
        InvalidProductError: invalid source or options.
        CorruptProductError: a lazy Zarr layer's chunks cannot be read.
    """
    (plo, phi), gamma_value, rgb = _check_options(percentiles, gamma, nodata_rgb, max_dim)
    shape, table, invalid_value, read, is_mask, chunks = _source_parts(source, band_table, nodata)
    if categorical is not None and not isinstance(categorical, bool):
        raise InvalidProductError(f"categorical must be True, False or None, got {categorical!r}")
    nearest = is_mask if categorical is None else categorical
    channels = _select_bands(shape, table, bands, wavelength_nm)
    rows, cols = shape[0], shape[1]
    origin = (0, 0)
    if window is not None:
        row, col, rows, cols = _check_window(window, rows, cols)
        origin = (row, col)
    factor = max(1, -(-max(rows, cols) // max_dim))
    reduced = _reduce_planes(
        read,
        channels,
        (rows, cols),
        factor,
        invalid_value,
        nearest=nearest,
        chunks=chunks,
        origin=origin,
    )
    fixed = _fixed_stretch(stretch, len(reduced))
    stretched = [
        _stretch(plane, (plo, phi), gamma_value, limits)
        for plane, limits in zip(reduced, fixed, strict=True)
    ]
    planes = [plane for plane, _ in stretched]
    if len(planes) == 1:
        planes = planes * 3
    invalid = np.zeros(reduced[0].valid.shape, dtype=bool)
    for channel in reduced:
        invalid |= ~channel.valid
    rgb_image = np.stack(planes, axis=-1)
    if transparent_nodata:
        alpha = np.where(invalid, 0, 255).astype(np.uint8)
        rgb_image[invalid] = 0
        image = np.concatenate([rgb_image, alpha[..., None]], axis=-1)
        mode: Literal["RGB", "RGBA"] = "RGBA"
    else:
        rgb_image[invalid] = rgb
        image = rgb_image
        mode = "RGB"
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image)).save(
        buffer, format="PNG", compress_level=PNG_COMPRESS_LEVEL, optimize=False
    )
    wavelengths = (
        None if table is None or channels is None else tuple(table.centre_nm[i] for i in channels)
    )
    return Quicklook(
        png=buffer.getvalue(),
        width=int(image.shape[1]),
        height=int(image.shape[0]),
        mode=mode,
        band_indices=() if channels is None else channels,
        wavelength_nm=wavelengths,
        stretch=tuple(limits for _, limits in stretched),
        downsample_factor=factor,
        percentiles=(plo, phi),
        gamma=gamma_value,
        downsample="nearest" if nearest and factor > 1 else "mean",
    )


def write_quicklook(
    image: Quicklook, directory: str | os.PathLike[str], name: str, *, overwrite: bool = False
) -> Path:
    """Write a rendered quick-look's PNG bytes to ``directory / name``, atomically.

    Raises:
        InvalidProductError (including a bad ``directory``), UnsafePathError,
        TargetExistsError, ProductWriteError.
    """
    if not isinstance(image, Quicklook):
        raise InvalidProductError(f"expected a Quicklook, got {type(image).__name__}")
    with atomic_file(directory, name, overwrite=overwrite) as handle:
        handle.write(image.png)
    return Path(directory).resolve() / name
