"""Reading a project's products for a viewer: list, describe, spectra, images and legends.

A *product* is a Zarr store written by :func:`orss.io.write_zarr` somewhere under a project's
``outputs/``. Its ``product_id`` is its path below ``outputs/`` with ``/`` written as ``~``
(path components cannot contain ``~``), so it can be a single URL segment.

Every function takes the project directory (resolved from a workspace slug by the caller),
treats the store as untrusted, reads only what it needs, and returns frozen models with no
absolute path. Values that are not finite, or equal a layer's ``nodata``, are ``None``.
"""

import io
import math
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from orss.errors import (
    InvalidProductError,
    LimitExceededError,
    OrssError,
    ProductError,
    ProductNotFoundError,
)
from orss.io import Quicklook, ZarrLayer, ZarrProduct, read_zarr, render_quicklook
from orss.services._common import (
    DEFAULT_PAGE,
    check_page_limit,
    decode_cursor,
    encode_cursor,
    escape_text,
)
from orss.services.jobs._layout import PARTIAL_MARKER_NAME
from orss.services.projects import resolve_in_project

__all__ = [
    "MAX_LABEL_CLASSES",
    "MAX_REGION_SAMPLES",
    "LabelLegend",
    "LayerInfo",
    "ProductDetails",
    "ProductList",
    "ProductSummary",
    "RegionSpectrum",
    "Spectrum",
    "describe_product",
    "label_image",
    "label_legend",
    "list_products",
    "pixel_spectrum",
    "region_spectrum",
    "render_layer",
]

MAX_REGION_SAMPLES: Final = 250_000_000
"""Most values (pixels x bands) one region spectrum reads: a 1000 x 1000 x 200 cube fits."""
MAX_LABEL_CLASSES: Final = 4096
"""Most distinct values of a label layer that get a legend."""
_MAX_WALK_ENTRIES: Final = 10_000
_MAX_DEPTH: Final = 4
_BLOCK_ROWS: Final = 128
_SEPARATOR = "~"

# Kelly's colours of maximum contrast, without black and white.
_PALETTE: Final[tuple[tuple[int, int, int], ...]] = (
    (255, 179, 0), (128, 62, 117), (255, 104, 0), (166, 189, 215), (193, 0, 32),
    (206, 162, 98), (129, 112, 102), (0, 125, 52), (246, 118, 142), (0, 83, 138),
    (255, 122, 92), (83, 55, 122), (255, 142, 0), (179, 40, 81), (244, 200, 0),
    (127, 24, 13), (147, 170, 0), (89, 51, 21), (241, 58, 19), (35, 44, 22),
)  # fmt: skip


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ProductSummary(_Model):
    product_id: str = Field(description="Path below outputs/ with '/' written as '~'.")
    path: str = Field(description="Project-relative path, for example outputs/job-1/cube.zarr.")
    partial: bool = Field(description="The job that wrote it did not succeed.")
    rows: int | None = None
    cols: int | None = None
    layers: tuple[str, ...] = ()
    problem: str | None = Field(default=None, description="Why the product cannot be read.")


class ProductList(_Model):
    products: tuple[ProductSummary, ...]
    total: int
    has_more: bool
    next_cursor: str | None


class LayerInfo(_Model):
    name: str
    kind: str
    unit: str
    dtype: str
    shape: tuple[int, ...] = Field(description="(rows, cols) or (rows, cols, bands).")
    bands: int | None
    wavelength_nm: tuple[float, ...] | None = Field(description="Band centres.")
    fwhm_nm: tuple[float, ...] | None
    band_names: tuple[str, ...] | None
    nodata: int | Literal["NaN"] | None
    description: str
    is_label: bool = Field(description="Integer or bool mask: use the label image and legend.")


class ProductDetails(_Model):
    product_id: str
    path: str
    partial: bool
    rows: int
    cols: int
    layers: tuple[LayerInfo, ...]
    provenance: dict[str, JsonValue]
    georeference: dict[str, JsonValue] | None


class Spectrum(_Model):
    layer: str
    unit: str
    row: int
    col: int
    wavelength_nm: tuple[float, ...] | None
    values: tuple[float | None, ...] = Field(description="One per band; null where missing.")


class RegionSpectrum(_Model):
    layer: str
    unit: str
    row: int
    col: int
    rows: int
    cols: int
    wavelength_nm: tuple[float, ...] | None
    mean: tuple[float | None, ...] = Field(description="Per band, over the valid pixels.")
    std: tuple[float | None, ...] = Field(
        description="Per band, population standard deviation (ddof=0) of the valid pixels."
    )
    count: tuple[int, ...] = Field(description="Per band, number of valid pixels.")


class LabelClass(_Model):
    value: int
    color: str = Field(description="#rrggbb, the colour of this value in the label image.")
    pixel_count: int


class LabelLegend(_Model):
    layer: str
    band: int | None
    classes: tuple[LabelClass, ...]
    nodata: int | None = Field(description="Drawn transparent, not listed in classes.")


def _color(value: int) -> tuple[int, int, int]:
    return _PALETTE[value % len(_PALETTE)]


def _hex(value: int) -> str:
    return "#" + bytes(_color(value)).hex()


# ---------------------------------------------------------------------- finding and opening


def _scrubbed(exc: OrssError, project: Path) -> OrssError:
    text = str(exc).replace(os.path.realpath(project), "<project>")
    exc.args = (text.replace(str(project), "<project>"),)
    return exc


def _find_stores(outputs: Path) -> list[str]:
    """Ids of the directories under ``outputs`` that hold a ``zarr.json``; links are skipped."""
    found: list[str] = []
    stack: list[tuple[Path, tuple[str, ...]]] = [(outputs, ())]
    seen = 0
    while stack and seen < _MAX_WALK_ENTRIES:
        directory, parts = stack.pop()
        try:
            with os.scandir(directory) as scan:
                entries = sorted(scan, key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(".") or not entry.is_dir(follow_symlinks=False):
                continue
            seen += 1
            below = (*parts, entry.name)
            child = Path(entry.path)
            if (child / "zarr.json").is_file():
                found.append(_SEPARATOR.join(below))
            elif len(below) < _MAX_DEPTH:
                stack.append((child, below))
    return sorted(found)


def _relative(product_id: str) -> str:
    return product_id.replace(_SEPARATOR, "/")


def _is_partial(project: Path, product_id: str) -> bool:
    top = product_id.split(_SEPARATOR, 1)[0]
    return (project / "outputs" / top / PARTIAL_MARKER_NAME).is_file()


@contextmanager
def _open(project: Path, product_id: str) -> Iterator[ZarrProduct]:
    relative = _relative(product_id)
    try:
        if not isinstance(product_id, str) or "/" in product_id:
            raise ProductNotFoundError(f"no product {escape_text(repr(product_id), 100)}")
        path = resolve_in_project(project, "outputs", relative)
        if not (path / "zarr.json").is_file():
            raise ProductNotFoundError(
                f"no product {escape_text(repr(product_id), 100)}; list the project's products"
            )
        with read_zarr(path) as product:
            yield product
    except ProductError as exc:
        raise _scrubbed(exc, project) from None


def _layer(product: ZarrProduct, name: str) -> ZarrLayer:
    if name not in product:
        raise ProductNotFoundError(
            f"no layer {escape_text(repr(name), 100)}; layers are {list(product.names)}"
        )
    return product[name]


def list_products(
    project: str | os.PathLike[str], *, limit: int = DEFAULT_PAGE, cursor: str | None = None
) -> ProductList:
    """A page of the products under ``outputs/``, sorted by id.

    Raises:
        InvalidProjectError: a bad ``limit`` or ``cursor``.
    """
    root = Path(project)
    check_page_limit(limit)
    ids = _find_stores(root / "outputs")
    start = 0
    if cursor is not None:
        after = str(decode_cursor(cursor, "products"))
        start = sum(1 for i in ids if i <= after)
    page = ids[start : start + limit]
    summaries = []
    for product_id in page:
        summary = ProductSummary(
            product_id=product_id,
            path=f"outputs/{_relative(product_id)}",
            partial=_is_partial(root, product_id),
        )
        try:
            with _open(root, product_id) as product:
                summary = summary.model_copy(
                    update={"rows": product.rows, "cols": product.cols, "layers": product.names}
                )
        except OrssError as exc:
            summary = summary.model_copy(update={"problem": escape_text(exc, 500)})
        summaries.append(summary)
    more = start + limit < len(ids)
    return ProductList(
        products=tuple(summaries),
        total=len(ids),
        has_more=more,
        next_cursor=encode_cursor("products", page[-1]) if more else None,
    )


def _layer_info(layer: ZarrLayer) -> LayerInfo:
    bands = layer.bands
    nodata = layer.nodata
    return LayerInfo(
        name=layer.name,
        kind=layer.kind.value,
        unit=layer.unit,
        dtype=layer.dtype.name,
        shape=layer.shape,
        bands=layer.n_bands,
        wavelength_nm=None if bands is None else bands.centre_nm,
        fwhm_nm=None if bands is None else bands.fwhm_nm,
        band_names=None if bands is None else bands.names,
        nodata="NaN" if isinstance(nodata, float) else nodata,
        description=layer.description,
        is_label=_is_label(layer),
    )


def _is_label(layer: ZarrLayer) -> bool:
    return layer.dtype.kind in "iub" and (len(layer.shape) == 2 or layer.kind.value == "mask")


def _plain_object(value: Mapping[str, Any]) -> dict[str, JsonValue]:
    """A frozen JSON mapping as plain dictionaries and lists."""
    return {str(k): _plain(v) for k, v in value.items()}


def _plain(value: Any) -> JsonValue:
    if isinstance(value, str | bool | int | float) or value is None:
        return value
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return _plain_object(value)


def describe_product(project: str | os.PathLike[str], product_id: str) -> ProductDetails:
    """Layers, band tables, geometry and provenance of one product.

    Raises:
        ProductNotFoundError, or another ProductError for an unreadable store.
    """
    root = Path(project)
    with _open(root, product_id) as product:
        georeference = product.georeference
        return ProductDetails(
            product_id=product_id,
            path=f"outputs/{_relative(product_id)}",
            partial=_is_partial(root, product_id),
            rows=product.rows,
            cols=product.cols,
            layers=tuple(_layer_info(product[name]) for name in product.names),
            provenance=_plain_object(product.provenance.to_dict()),
            georeference=None if georeference is None else _plain_object(georeference),
        )


# ---------------------------------------------------------------------- spectra


def _check_index(value: int, name: str, size: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < size:
        raise InvalidProductError(f"{name} must be an integer from 0 to {size - 1}; got {value}")


def _cube(product: ZarrProduct, name: str) -> ZarrLayer:
    layer = _layer(product, name)
    if len(layer.shape) != 3:
        raise InvalidProductError(f"layer {name!r} is 2-D and has no spectrum")
    return layer


def _valid(values: NDArray[Any], layer: ZarrLayer) -> NDArray[np.bool_]:
    valid = np.isfinite(values) if values.dtype.kind == "f" else np.ones(values.shape, dtype=bool)
    if isinstance(layer.nodata, int):
        valid &= values != layer.nodata
    return valid


def _optional(values: NDArray[Any], keep: NDArray[np.bool_]) -> tuple[float | None, ...]:
    return tuple(
        float(v) if k and math.isfinite(v) else None for v, k in zip(values, keep, strict=True)
    )


def _wavelengths(layer: ZarrLayer) -> tuple[float, ...] | None:
    return None if layer.bands is None else layer.bands.centre_nm


def pixel_spectrum(
    project: str | os.PathLike[str], product_id: str, layer: str, row: int, col: int
) -> Spectrum:
    """The values of one pixel in every band (one chunk is read).

    Raises:
        ProductNotFoundError (no product or layer), InvalidProductError (2-D layer, or a pixel
        outside the image).
    """
    with _open(Path(project), product_id) as product:
        cube = _cube(product, layer)
        _check_index(row, "row", cube.shape[0])
        _check_index(col, "col", cube.shape[1])
        values = cube[row, col, :]
        return Spectrum(
            layer=layer,
            unit=cube.unit,
            row=row,
            col=col,
            wavelength_nm=_wavelengths(cube),
            values=_optional(values.astype(np.float64), _valid(values, cube)),
        )


def region_spectrum(
    project: str | os.PathLike[str],
    product_id: str,
    layer: str,
    row: int,
    col: int,
    rows: int,
    cols: int,
) -> RegionSpectrum:
    """Mean and standard deviation per band over the ``rows`` x ``cols`` rectangle whose top left
    pixel is ``(row, col)``, read in blocks.

    Raises:
        ProductNotFoundError, InvalidProductError (a rectangle outside the image),
        LimitExceededError (more than ``MAX_REGION_SAMPLES`` values).
    """
    with _open(Path(project), product_id) as product:
        cube = _cube(product, layer)
        height, width, bands = cube.shape
        _check_index(row, "row", height)
        _check_index(col, "col", width)
        for name, size, most in (("rows", rows, height - row), ("cols", cols, width - col)):
            if not 1 <= size <= most:
                raise InvalidProductError(f"{name} must be from 1 to {most}; got {size}")
        if rows * cols * bands > MAX_REGION_SAMPLES:
            raise LimitExceededError(
                f"a region of {rows} x {cols} pixels x {bands} bands exceeds "
                f"{MAX_REGION_SAMPLES} values; choose a smaller rectangle"
            )
        count = np.zeros(bands, dtype=np.int64)
        mean = np.zeros(bands)
        m2 = np.zeros(bands)
        step = max(1, min(cube.chunks[0], _BLOCK_ROWS))
        start = row
        while start < row + rows:
            stop = min(row + rows, (start // step + 1) * step)  # whole chunk rows
            block = cube[start:stop, col : col + cols, :].reshape(-1, bands)
            valid = _valid(block, cube)
            data = np.where(valid, block, 0).astype(np.float64)
            n = valid.sum(axis=0)
            block_mean = data.sum(axis=0) / np.maximum(n, 1)
            data -= block_mean
            data[~valid] = 0.0
            block_m2 = np.einsum("ij,ij->j", data, data)
            # Chan, Golub and LeVeque's pairwise update of mean and sum of squares.
            total = count + n
            delta = block_mean - mean
            weight = n / np.maximum(total, 1)
            mean = mean + delta * weight
            m2 = m2 + block_m2 + delta * delta * count * weight
            count = total
            start = stop
        keep = count > 0
        return RegionSpectrum(
            layer=layer,
            unit=cube.unit,
            row=row,
            col=col,
            rows=rows,
            cols=cols,
            wavelength_nm=_wavelengths(cube),
            mean=_optional(mean, keep),
            std=_optional(np.sqrt(m2 / np.maximum(count, 1)), keep),
            count=tuple(int(n) for n in count),
        )


# ---------------------------------------------------------------------- images


def render_layer(
    project: str | os.PathLike[str],
    product_id: str,
    layer: str,
    *,
    bands: tuple[int, ...] | None = None,
    wavelength_nm: tuple[float, ...] | None = None,
    percentiles: tuple[float, float] = (2.0, 98.0),
    gamma: float = 1.0,
    max_dim: int = 1024,
) -> Quicklook:
    """:func:`orss.io.render_quicklook` of one layer (no-data transparent).

    Raises:
        ProductNotFoundError, InvalidProductError (bad bands or options).
    """
    with _open(Path(project), product_id) as product:
        return render_quicklook(
            _layer(product, layer),
            bands=bands,
            wavelength_nm=wavelength_nm,
            percentiles=percentiles,
            gamma=gamma,
            max_dim=max_dim,
            transparent_nodata=True,
        )


def _label_plane(layer: ZarrLayer, band: int | None) -> NDArray[Any]:
    if not _is_label(layer):
        raise InvalidProductError(f"layer {layer.name!r} is not a label layer (integer or bool)")
    if layer.shape[0] * layer.shape[1] > MAX_REGION_SAMPLES:
        raise LimitExceededError(f"layer {layer.name!r} is too large to colour")
    if len(layer.shape) == 3:
        if band is None:
            raise InvalidProductError(f"layer {layer.name!r} has bands: give band=")
        _check_index(band, "band", layer.shape[2])
        return layer[:, :, band]
    if band is not None:
        raise InvalidProductError(f"layer {layer.name!r} is 2-D and has no bands")
    return layer[:, :]


def _nodata_int(layer: ZarrLayer) -> int | None:
    return layer.nodata if isinstance(layer.nodata, int) else None


def label_image(
    project: str | os.PathLike[str],
    product_id: str,
    layer: str,
    *,
    band: int | None = None,
    max_dim: int = 1024,
) -> tuple[bytes, int]:
    """A label layer as an RGBA PNG coloured by value (see :func:`label_legend`), downsampled by
    taking the centre sample of each block; returns ``(png, downsample_factor)``."""
    if not 1 <= max_dim <= 8192:
        raise InvalidProductError(f"max_dim must be from 1 to 8192; got {max_dim}")
    with _open(Path(project), product_id) as product:
        source = _layer(product, layer)
        plane = _label_plane(source, band)
        nodata = _nodata_int(source)
    factor = max(1, -(-max(plane.shape) // max_dim))
    picks = [np.minimum(np.arange(0, size, factor) + factor // 2, size - 1) for size in plane.shape]
    small = plane[np.ix_(*picks)].astype(np.int64)
    palette = np.array(_PALETTE, dtype=np.uint8)
    rgba = np.empty((*small.shape, 4), dtype=np.uint8)
    rgba[..., :3] = palette[small % len(_PALETTE)]
    rgba[..., 3] = 255
    if nodata is not None:
        rgba[small == nodata] = 0
    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format="PNG")
    return buffer.getvalue(), factor


def label_legend(
    project: str | os.PathLike[str], product_id: str, layer: str, *, band: int | None = None
) -> LabelLegend:
    """The values present in a label layer, their colours and pixel counts. Products record no
    class names, so none are given.

    Raises:
        LimitExceededError: more than ``MAX_LABEL_CLASSES`` distinct values.
    """
    with _open(Path(project), product_id) as product:
        source = _layer(product, layer)
        values, counts = np.unique(_label_plane(source, band), return_counts=True)
        nodata = _nodata_int(source)
    if len(values) > MAX_LABEL_CLASSES:
        raise LimitExceededError(
            f"layer {layer!r} has {len(values)} distinct values; a legend holds at most "
            f"{MAX_LABEL_CLASSES}"
        )
    return LabelLegend(
        layer=layer,
        band=band,
        nodata=nodata,
        classes=tuple(
            LabelClass(value=int(v), color=_hex(int(v)), pixel_count=int(c))
            for v, c in zip(values, counts, strict=True)
            if nodata is None or int(v) != nodata
        ),
    )
