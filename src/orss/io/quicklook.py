"""Quick-look PNG images of a layer: three bands as RGB, or one band as grey.

Algorithm (every step stated so a reader can reproduce a pixel by hand):

1. **Bands.** ``bands=i`` (grey) or ``bands=(r, g, b)`` by 0-based index; or
   ``wavelength_nm=w`` / ``(wr, wg, wb)``, each mapped to the band whose centre is nearest
   (ties to the lower index). Default: a 2-D or single-band layer is grey; a layer with a
   band table and at least three bands uses the bands nearest
   :data:`DEFAULT_RGB_WAVELENGTHS_NM` (640, 550, 460 nm); otherwise you must choose.
2. **Validity.** A sample is invalid if it is NaN or infinite, or equals the layer's integer
   ``nodata``. Bool layers are 0 and 1.
3. **Downsampling.** ``f = ceil(max(rows, cols) / max_dim)``. Each output pixel is the mean of
   the valid samples in its ``f x f`` block (edge blocks are smaller); a block with no valid
   sample is invalid. ``f = 1`` keeps every sample unchanged. Output is
   ``ceil(rows / f) x ceil(cols / f)``.
4. **Stretch.** Per channel, ``lo`` and ``hi`` are the ``percentiles`` (default 2 and 98,
   NumPy's linear method) of the channel's valid output pixels. Then
   ``t = clip((v - lo) / (hi - lo), 0, 1)``; if ``hi == lo``, ``t`` is 0 below, 1 above and
   0.5 at that value.
5. **Gamma.** ``t = t ** (1 / gamma)`` (default ``gamma = 1``; above 1 brightens).
6. **Quantise.** ``floor(255 t + 0.5)`` as uint8. A pixel is shown as no-data if any of its
   channels is invalid: opaque :data:`DEFAULT_NODATA_RGB` magenta (255, 0, 255), or, with
   ``transparent_nodata=True``, an RGBA image with alpha 0 there (and 255 elsewhere).

Grey images are written as RGB (three equal channels) so that no-data magenta stays
distinct. Encoding is pinned (Pillow PNG, ``compress_level`` :data:`PNG_COMPRESS_LEVEL`, no
optimisation, no text, time, gamma or colour-profile chunks), so the same input and options
give the same bytes with the same NumPy, Pillow and zlib builds.

Memory: bands are read in row blocks and reduced as they are read, so a quick-look of a
large or memory-mapped cube needs memory of the order of the output image.
"""

from __future__ import annotations

import io
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from orss.errors import InvalidProductError
from orss.io._fs import atomic_file
from orss.io.product import BandTable, Layer
from orss.io.zarr_io import ZarrLayer

__all__ = [
    "DEFAULT_MAX_DIM",
    "DEFAULT_NODATA_RGB",
    "DEFAULT_PERCENTILES",
    "DEFAULT_RGB_WAVELENGTHS_NM",
    "MAX_DIM_LIMIT",
    "PNG_COMPRESS_LEVEL",
    "Quicklook",
    "quicklook",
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
        downsample_factor: ``f`` of the block mean (1 = full resolution).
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


def _source_parts(
    source: object, band_table: BandTable | None, nodata: int | None
) -> tuple[tuple[int, ...], BandTable | None, int | None, Callable[[int | None, int, int], Any]]:
    if isinstance(source, Layer | ZarrLayer):
        if band_table is not None or nodata is not None:
            raise InvalidProductError(
                "band_table and nodata come from the layer; pass them only with a plain array"
            )
        layer_nodata = source.nodata if isinstance(source.nodata, int) else None
        if isinstance(source, Layer):
            data = source.data

            def read(band: int | None, r0: int, r1: int) -> Any:
                return data[r0:r1] if band is None else data[r0:r1, :, band]

            return source.shape, source.bands, layer_nodata, read

        zarr_layer = source

        def read_zarr(band: int | None, r0: int, r1: int) -> Any:
            return zarr_layer[r0:r1] if band is None else zarr_layer[r0:r1, :, band]

        return source.shape, source.bands, layer_nodata, read_zarr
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
        array = source

        def read_array(band: int | None, r0: int, r1: int) -> Any:
            return array[r0:r1] if band is None else array[r0:r1, :, band]

        return tuple(int(n) for n in source.shape), band_table, nodata, read_array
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


def _reduce_channel(
    read: Callable[[int | None, int, int], Any],
    band: int | None,
    rows: int,
    cols: int,
    factor: int,
    nodata: int | None,
) -> NDArray[np.float64]:
    """Block-mean of valid samples, NaN where a block has none; rows read in blocks."""
    out_rows, out_cols = -(-rows // factor), -(-cols // factor)
    result = np.empty((out_rows, out_cols), dtype=np.float64)
    step = factor * max(1, _BLOCK_SAMPLES // (factor * cols))
    padded_cols = out_cols * factor
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        values = np.asarray(read(band, r0, r1)).astype(np.float64)
        valid = np.isfinite(values)
        if nodata is not None:
            valid &= values != nodata
        if factor == 1:
            result[r0:r1] = np.where(valid, values, np.nan)
            continue
        block_out = -(-(r1 - r0) // factor)
        sums = np.zeros((block_out * factor, padded_cols), dtype=np.float64)
        counts = np.zeros((block_out * factor, padded_cols), dtype=np.float64)
        sums[: r1 - r0, :cols] = np.where(valid, values, 0.0)
        counts[: r1 - r0, :cols] = valid
        shape4 = (block_out, factor, out_cols, factor)
        total = sums.reshape(shape4).sum(axis=(1, 3))
        number = counts.reshape(shape4).sum(axis=(1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(number > 0, total / number, np.nan)
        out0 = r0 // factor
        result[out0 : out0 + block_out] = mean
    return result


def _stretch(
    channel: NDArray[np.float64], percentiles: tuple[float, float], gamma: float
) -> tuple[NDArray[np.uint8], tuple[float, float]]:
    finite = channel[np.isfinite(channel)]
    if finite.size == 0:
        return np.zeros(channel.shape, dtype=np.uint8), (math.nan, math.nan)
    lo, hi = (float(v) for v in np.percentile(finite, percentiles))
    with np.errstate(invalid="ignore"):
        if hi > lo:
            t = np.clip((channel - lo) / (hi - lo), 0.0, 1.0)
        else:
            t = np.where(channel > hi, 1.0, np.where(channel < lo, 0.0, 0.5))
        if gamma != 1.0:
            t = t ** (1.0 / gamma)
        quantised = np.floor(t * 255.0 + 0.5)
    quantised = np.where(np.isfinite(quantised), quantised, 0.0)
    return quantised.astype(np.uint8), (lo, hi)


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


def quicklook(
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

    Raises:
        InvalidProductError: invalid source or options.
        CorruptProductError: a lazy Zarr layer's chunks cannot be read.
    """
    (plo, phi), gamma_value, rgb = _check_options(percentiles, gamma, nodata_rgb, max_dim)
    shape, table, invalid_value, read = _source_parts(source, band_table, nodata)
    channels = _select_bands(shape, table, bands, wavelength_nm)
    rows, cols = shape[0], shape[1]
    factor = max(1, -(-max(rows, cols) // max_dim))
    per_band = [None] if channels is None else list(channels)
    reduced = [_reduce_channel(read, b, rows, cols, factor, invalid_value) for b in per_band]
    stretched = [_stretch(channel, (plo, phi), gamma_value) for channel in reduced]
    planes = [plane for plane, _ in stretched]
    if len(planes) == 1:
        planes = planes * 3
    invalid = np.zeros(reduced[0].shape, dtype=bool)
    for channel in reduced:
        invalid |= ~np.isfinite(channel)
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
    )


def write_quicklook(
    image: Quicklook, directory: str | os.PathLike[str], name: str, *, overwrite: bool = False
) -> Path:
    """Write a rendered quick-look's PNG bytes to ``directory / name``, atomically.

    Raises:
        InvalidProductError, UnsafePathError, TargetExistsError, ProductWriteError.
    """
    if not isinstance(image, Quicklook):
        raise InvalidProductError(f"expected a Quicklook, got {type(image).__name__}")
    with atomic_file(directory, name, overwrite=overwrite) as handle:
        handle.write(image.png)
    return Path(directory).resolve() / name
