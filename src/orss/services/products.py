"""Reading a project's products for a viewer: list, describe, spectra, images and legends.

A *product* is a Zarr store written by :func:`orss.io.write_zarr` somewhere under a project's
``outputs/``. Its ``product_id`` is its path below ``outputs/`` with ``/`` written as ``~``
(path components cannot contain ``~``), so it can be a single URL segment.

Every function takes the project directory (resolved from a workspace slug by the caller),
treats the store as untrusted, reads only what it needs, and returns frozen models with no
absolute path. Values that are not finite, or equal a layer's ``nodata``, are ``None``.

**Class names.** A writer may record the names of a label layer's ids in the provenance:
``extra["class_names"] = {"<layer name>": {"<id as a decimal string>": "<name>"}}``. The legend
returns them; without them ``name`` is ``None``.
"""

import hashlib
import io
import json
import math
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from orss import _os
from orss.errors import (
    InvalidCursorError,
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
from orss.services.colour import true_colour_bands
from orss.services.jobs import PARTIAL_MARKER_NAME
from orss.services.projects import resolve_in_project
from orss.truth.names import instance_name

__all__ = [
    "MAX_LABEL_CLASSES",
    "MAX_REGION_SAMPLES",
    "ClassSpectrum",
    "GroundFrame",
    "ImageInfo",
    "LabelLegend",
    "LayerImage",
    "LayerInfo",
    "ProductDetails",
    "ProductList",
    "ProductSummary",
    "RegionSpectrum",
    "Spectrum",
    "class_spectrum",
    "describe_product",
    "label_image",
    "label_legend",
    "list_products",
    "pixel_spectrum",
    "product_revision",
    "region_spectrum",
    "render_layer",
    "renderer_noise",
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
    scene: str | None = Field(default=None, description="Title of the scene it pictures.")
    sensor: str | None = Field(default=None, description="Title of the sensor.")
    air: str | None = Field(default=None, description="Title of the atmosphere.")
    time_utc: str | None = Field(default=None, description="Time the sun was computed for.")
    altitude_m: float | None = Field(
        default=None, description="Height of the camera above the ground plane, m."
    )
    view_zenith_deg: float | None = Field(
        default=None, description="Tilt of the view from straight down, degrees."
    )
    view_azimuth_deg: float | None = Field(
        default=None, description="Compass direction the view is tilted from, degrees."
    )
    sun_elevation_deg: float | None = Field(
        default=None, description="Height of the sun above the horizon, degrees."
    )
    quick: bool | None = Field(default=None, description="A preview: coarse and noisy.")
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
    true_colour_bands: tuple[int, ...] | None = Field(
        default=None, description="Bands to show as red, green and blue for true colour."
    )
    nodata: int | Literal["NaN"] | None
    description: str
    is_label: bool = Field(description="Integer or bool mask: use the label image and legend.")


class GroundFrame(_Model):
    """Where each pixel is on the ground, for carrying a pixel from one image to another.

    ``x = transform[0] + transform[1] * u + transform[2] * v`` and
    ``y = transform[3] + transform[4] * u + transform[5] * v`` for the point ``u`` pixels right
    and ``v`` down from the image's upper left corner (a pixel's centre is at half units),
    metres. Only images with the same ``crs`` share positions. It is of the flat ground the camera
    looks at: things raised above it lean away from the image centre."""

    crs: str
    transform: list[float] = Field(min_length=6, max_length=6)


class ProductDetails(_Model):
    product_id: str
    path: str
    partial: bool
    rows: int
    cols: int
    layers: tuple[LayerInfo, ...]
    provenance: dict[str, JsonValue]
    georeference: dict[str, JsonValue] | None
    ground: GroundFrame | None = Field(
        default=None, description="Null where it is not known where the pixels lie."
    )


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


class ClassSpectrum(_Model):
    layer: str
    unit: str
    class_name: str
    pixels: int = Field(description="Pixels the mask gives to the class.")
    wavelength_nm: tuple[float, ...] | None
    mean: tuple[float | None, ...]
    std: tuple[float | None, ...] = Field(
        description="Per band, population standard deviation (ddof=0) of the valid pixels."
    )
    count: tuple[int, ...] = Field(description="Per band, number of valid pixels.")


class ImageInfo(_Model):
    """What an image shows. Image pixel ``i`` is centred on source pixel
    ``row + i * f + (f - 1) / 2`` (``col`` likewise), ``f`` being ``downsample_factor``; the last
    block holds only what is left of the window."""

    band_indices: tuple[int, ...] = Field(description="One (grey), three (RGB) or none (2-D).")
    wavelength_nm: tuple[float, ...] | None
    stretch: tuple[tuple[float | None, float | None], ...] = Field(
        description="(lo, hi) actually used per channel, in data units; null without data."
    )
    downsample_factor: int
    row: int = Field(description="Top row of the window shown.")
    col: int
    rows: int = Field(description="Source rows shown (not image pixels).")
    cols: int
    width: int = Field(description="Image width, pixels.")
    height: int
    widened: bool = Field(
        default=False,
        description="The percentile limits were closer together than the sampling noise or a "
        "few per cent of the value, so they were set further apart.",
    )


class LayerImage(_Model):
    png: bytes
    info: ImageInfo


class LabelClass(_Model):
    value: int
    name: str | None = Field(description="Class name, if the product records one.")
    color: str = Field(description="#rrggbb, the colour of this value in the label image.")
    pixel_count: int


class LabelLegend(_Model):
    layer: str
    band: int | None
    classes: tuple[LabelClass, ...]
    nodata: int | None = Field(description="Drawn transparent, not listed in classes.")


def _colors(values: NDArray[np.int64]) -> NDArray[np.uint8]:
    """RGB per value, depending on the value only: 0 to 19 take the palette; any other value is
    scrambled by an odd multiplier modulo 2**24, which gives different colours to any two values
    less than 2**24 apart."""
    mixed = (values * 0x9E3779) & 0xFFFFFF
    rgb = np.stack((mixed >> 16, (mixed >> 8) & 0xFF, mixed & 0xFF), axis=-1).astype(np.uint8)
    listed = (values >= 0) & (values < len(_PALETTE))
    rgb[listed] = np.array(_PALETTE, dtype=np.uint8)[values[listed]]
    return rgb


# ---------------------------------------------------------------------- finding and opening


def _scrubbed(exc: OrssError, project: Path) -> OrssError:
    text = _os.replace_path(str(exc), os.path.realpath(project), "<project>")
    exc.args = (_os.replace_path(text, str(project), "<project>"),)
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


def _written_ns(project: Path, product_id: str) -> int:
    """When the store was written; 0 if that cannot be told."""
    try:
        return (project / "outputs" / _relative(product_id) / "zarr.json").stat().st_mtime_ns
    except OSError:
        return 0


def _is_partial(project: Path, product_id: str) -> bool:
    top = product_id.split(_SEPARATOR, 1)[0]
    return (project / "outputs" / top / PARTIAL_MARKER_NAME).is_file()


@contextmanager
def open_product(project: Path, product_id: str) -> Iterator[ZarrProduct]:
    """The product of a project, open for reading.

    Raises:
        ProductNotFoundError, UnsafePathError.
    """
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


def product_revision(project: str | os.PathLike[str], product_id: str) -> str:
    """A token that changes when the store is replaced or its metadata rewritten (from the file
    identities of its directory and ``zarr.json`` files), for caches. A chunk edited in place
    does not change it.

    Raises:
        ProductNotFoundError, UnsafePathError.
    """
    root = Path(project)
    with open_product(root, product_id):
        pass
    store = resolve_in_project(root, "outputs", _relative(product_id))
    digest = hashlib.sha256()
    for path in (store, store / "zarr.json", *sorted(store.glob("*/zarr.json"))):
        info = path.lstat()
        digest.update(f"{info.st_dev}:{info.st_ino}:{info.st_mtime_ns}:{info.st_size};".encode())
    return digest.hexdigest()


def _layer(product: ZarrProduct, name: str) -> ZarrLayer:
    if name not in product:
        raise ProductNotFoundError(
            f"no layer {escape_text(repr(name), 100)}; layers are {list(product.names)}"
        )
    return product[name]


#: what a cursor of :func:`list_products` holds: minus the write time, and the product's id
_CURSOR_POSITION = re.compile(r"(-?[0-9]{1,30}):(.+)")


def list_products(
    project: str | os.PathLike[str], *, limit: int = DEFAULT_PAGE, cursor: str | None = None
) -> ProductList:
    """A page of the products under ``outputs/``, newest first (by when the store was
    written; ties by id).

    Raises:
        InvalidProjectError: a bad ``limit``.
        InvalidCursorError: a ``cursor`` this listing did not give.
    """
    root = Path(project)
    check_page_limit(limit)
    ages = {i: -_written_ns(root, i) for i in _find_stores(root / "outputs")}
    ids = sorted(ages, key=lambda i: (ages[i], i))
    start = 0
    if cursor is not None:
        position = _CURSOR_POSITION.fullmatch(str(decode_cursor(cursor, "products")))
        if position is None:
            raise InvalidCursorError(
                "cursor is malformed; pass back the next_cursor of a previous page unchanged"
            )
        after = (int(position[1]), position[2])
        start = sum(1 for i in ids if (ages[i], i) <= after)
    page = ids[start : start + limit]
    summaries = []
    for product_id in page:
        summary = ProductSummary(
            product_id=product_id,
            path=f"outputs/{_relative(product_id)}",
            partial=_is_partial(root, product_id),
        )
        try:
            with open_product(root, product_id) as product:
                extra = product.provenance.extra if product.provenance else {}
                summary = summary.model_copy(
                    update={
                        "rows": product.rows,
                        "cols": product.cols,
                        "layers": product.names,
                        **_made_with(extra),
                    }
                )
        except OrssError as exc:
            summary = summary.model_copy(update={"problem": escape_text(exc, 500)})
        summaries.append(summary)
    more = start + limit < len(ids)
    return ProductList(
        products=tuple(summaries),
        total=len(ids),
        has_more=more,
        next_cursor=encode_cursor("products", f"{ages[page[-1]]}:{page[-1]}") if more else None,
    )


def _made_with(extra: Mapping[str, Any]) -> dict[str, Any]:
    """What a run recorded of itself, as fields of :class:`ProductSummary`. A record from an
    older version, or a damaged one, leaves a field out."""
    found: dict[str, Any] = {}
    settings = extra.get("settings")
    if isinstance(settings, Mapping):
        for field in ("scene", "sensor", "air"):
            if isinstance(value := settings.get(field), str) and value:
                found[field] = value
    acquisition = extra.get("acquisition")
    zenith = None
    if isinstance(acquisition, Mapping):
        if isinstance(time := acquisition.get("time_utc"), str):
            found["time_utc"] = time
        zenith = _number(acquisition.get("solar_zenith_deg"))
        for field, key in (
            ("altitude_m", "sensor_altitude_m"),
            ("view_zenith_deg", "view_zenith_deg"),
            ("view_azimuth_deg", "view_azimuth_deg"),
        ):
            if (value := _number(acquisition.get(key))) is not None:
                found[field] = value
    if zenith is None and isinstance(settings, Mapping):
        zenith = _number(settings.get("sun_zenith_deg"))
    if zenith is not None:
        found["sun_elevation_deg"] = 90.0 - zenith
    if isinstance(preview := extra.get("preview"), bool):
        found["quick"] = preview
    return found


def _number(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _ground_frame(
    extra: Mapping[str, Any], georeference: Mapping[str, Any] | None
) -> GroundFrame | None:
    """The map transform of a product with a place; else, for a camera that looks straight down
    at flat ground, the scene's own frame from the camera the run recorded."""
    if georeference is not None:
        mapped = georeference.get("map")
        if not isinstance(mapped, Mapping) or not isinstance(mapped.get("crs"), Mapping):
            return None
        transform = mapped.get("transform")
        if not isinstance(transform, list | tuple) or len(transform) != 6:
            return None
        x0, a, b, y0, d, e = (_number(v) for v in transform)
        if x0 is None or a is None or b is None or y0 is None or d is None or e is None:
            return None
        crs = json.dumps(_plain(mapped["crs"]), sort_keys=True)
        return GroundFrame(crs=crs, transform=[x0, a, b, y0, d, e])
    camera, acquisition = extra.get("camera"), extra.get("acquisition")
    if not isinstance(camera, Mapping) or not isinstance(acquisition, Mapping):
        return None
    offset = acquisition.get("scene_centre_offset_m")
    if _number(acquisition.get("view_zenith_deg")) != 0 or not (
        isinstance(offset, list | tuple) and len(offset) == 2
    ):
        return None
    rows, columns = _number(camera.get("rows")), _number(camera.get("columns"))
    gsd = _number(camera.get("nadir_gsd_m"))
    tx, ty = (_number(v) for v in offset)
    if rows is None or columns is None or gsd is None or tx is None or ty is None:
        return None
    heading = math.radians(_number(acquisition.get("image_top_azimuth_deg")) or 0.0)
    cos, sin = math.cos(heading), math.sin(heading)
    return GroundFrame(
        crs="scene",
        transform=[
            tx - gsd * (columns * cos - rows * sin) / 2,
            gsd * cos,
            -gsd * sin,
            ty + gsd * (columns * sin + rows * cos) / 2,
            -gsd * sin,
            -gsd * cos,
        ],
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
        true_colour_bands=None
        if bands is None
        else true_colour_bands(bands.centre_nm, bands.fwhm_nm),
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
    with open_product(root, product_id) as product:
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
            ground=_ground_frame(product.provenance.extra, georeference),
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
    """The values of one pixel in every band (one chunk is read). A 2-D layer gives one value
    and no wavelength.

    Raises:
        ProductNotFoundError (no product or layer), InvalidProductError (a pixel outside the
        image).
    """
    with open_product(Path(project), product_id) as product:
        cube = _layer(product, layer)
        _check_index(row, "row", cube.shape[0])
        _check_index(col, "col", cube.shape[1])
        # A slice keeps the 2-D case an array of one value.
        values = cube[row, col, :] if len(cube.shape) == 3 else cube[row, col : col + 1]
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
    with open_product(Path(project), product_id) as product:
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
        mean, std, count = _statistics(cube, row, col, rows, cols)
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
            std=_optional(std, keep),
            count=tuple(int(n) for n in count),
        )


def _statistics(
    cube: ZarrLayer,
    row: int,
    col: int,
    rows: int,
    cols: int,
    chosen: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Mean, population standard deviation and number of valid pixels per band over a
    rectangle, read in blocks; ``chosen`` (rows x cols) keeps only some of its pixels."""
    bands = cube.shape[2]
    count = np.zeros(bands, dtype=np.int64)
    mean = np.zeros(bands)
    m2 = np.zeros(bands)
    step = max(1, min(cube.chunks[0], _BLOCK_ROWS))
    start = row
    while start < row + rows:
        stop = min(row + rows, (start // step + 1) * step)  # whole chunk rows
        block = cube[start:stop, col : col + cols, :].reshape(-1, bands)
        valid = _valid(block, cube)
        if chosen is not None:
            valid &= chosen[start - row : stop - row].reshape(-1, 1)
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
    return mean, np.sqrt(m2 / np.maximum(count, 1)), count


def class_spectrum(
    project: str | os.PathLike[str],
    product_id: str,
    layer: str,
    class_name: str | Sequence[str],
    *,
    mask: str = "class_mask",
) -> ClassSpectrum:
    """Mean and standard deviation per band over the pixels that the label layer ``mask`` gives
    to ``class_name``, or to any of several names (those of :func:`label_legend`; case is
    ignored).

    Raises:
        ProductNotFoundError, InvalidProductError (no pixel of that class; the message lists
        the classes there are), LimitExceededError (as :func:`region_spectrum`).
    """
    legend = label_legend(project, product_id, mask)
    asked = [class_name] if isinstance(class_name, str) else list(class_name)
    # a class without a name is asked for by its number, as the legend lists it
    keys = {c.value: c.name.casefold() if c.name else str(c.value) for c in legend.classes}
    unknown = [n for n in asked if n.casefold() not in keys.values()]
    if unknown or not asked:
        names = sorted({c.name or str(c.value) for c in legend.classes})
        raise InvalidProductError(
            f"no class {escape_text(repr((unknown or [''])[0]), 100)} in this image's {mask}; "
            f"names there are {names[:50]}"
        )
    wanted = {n.casefold() for n in asked}
    found = [c for c in legend.classes if keys[c.value] in wanted]
    with open_product(Path(project), product_id) as product:
        cube = _cube(product, layer)
        height, width, bands = cube.shape
        if height * width * bands > MAX_REGION_SAMPLES:
            raise LimitExceededError(
                f"layer {layer!r} has more than {MAX_REGION_SAMPLES} values; ask for a region"
            )
        plane = _label_plane(_layer(product, mask), None)
        chosen = np.isin(plane, [c.value for c in found])
        at_rows, at_cols = np.nonzero(chosen)
        row, col = int(at_rows.min()), int(at_cols.min())
        rows, cols = int(at_rows.max()) - row + 1, int(at_cols.max()) - col + 1
        mean, std, count = _statistics(
            cube, row, col, rows, cols, chosen[row : row + rows, col : col + cols]
        )
        keep = count > 0
        return ClassSpectrum(
            layer=layer,
            unit=cube.unit,
            class_name=", ".join(dict.fromkeys(c.name or str(c.value) for c in found)),
            pixels=int(chosen.sum()),
            wavelength_nm=_wavelengths(cube),
            mean=_optional(mean, keep),
            std=_optional(std, keep),
            count=tuple(int(n) for n in count),
        )


def renderer_noise(
    project: str | os.PathLike[str],
    product_id: str,
    *,
    region: tuple[int, int, int, int] | None = None,
    class_name: str | Sequence[str] | None = None,
    mask: str = "class_mask",
) -> tuple[tuple[float, float], ...]:
    """``(wavelength_nm, root mean square relative standard error of one pixel)`` for each
    noise layer of the product, over ``region`` (row, col, rows, cols) or the pixels of
    ``class_name``; the whole image when neither is given. Empty where the run estimated no
    noise."""
    with open_product(Path(project), product_id) as product:
        names = [n for n in product.names if _NOISE_LAYER.fullmatch(n)]
        chosen = None
        if class_name is not None and names:
            table = _class_names(product.provenance.extra, mask)
            asked = [class_name] if isinstance(class_name, str) else class_name
            wanted = {n.casefold() for n in asked}
            ids = [int(k) for k, v in table.items() if str(v).casefold() in wanted]
            ids += [int(n) for n in wanted if re.fullmatch(r"-?\d{1,9}", n) and n not in table]
            chosen = np.isin(_label_plane(_layer(product, mask), None), ids)
        found = []
        for name in names:
            plane = product[name]
            if len(plane.shape) != 2 or plane.shape[0] * plane.shape[1] > MAX_REGION_SAMPLES:
                continue
            values = np.asarray(plane[:, :], dtype=np.float64)
            if region is not None:
                row, col, rows, cols = region
                values = values[row : row + rows, col : col + cols]
            elif chosen is not None:
                values = values[chosen]
            values = values[np.isfinite(values)]
            if values.size:
                match = _NOISE_LAYER.fullmatch(name)
                assert match is not None  # noqa: S101 - filtered above
                found.append((float(match[1]), float(np.sqrt(np.mean(values**2)))))
        return tuple(sorted(found))


# ---------------------------------------------------------------------- images


#: The least a percentile stretch may span, as a fraction of the value in its middle.
MIN_CONTRAST = 0.05
#: ... and in standard errors of the sampling noise. Pure noise spans about four between its
#: 2nd and 98th percentiles, so this leaves its standard deviation at most 1/20 of the range.
MIN_NOISE_SPANS = 20.0
_WIDENED_KINDS: Final = frozenset({"radiance", "reflectance"})
_NOISE_LAYER = re.compile(r"radiance_noise_(\d+)nm")


def _noise_name(product: ZarrProduct, wavelength_nm: float | None) -> str | None:
    """The noise layer nearest ``wavelength_nm``, if the product records any."""
    found = {int(m[1]): name for name in product.names if (m := _NOISE_LAYER.fullmatch(name))}
    if not found or wavelength_nm is None:
        return None
    return found[min(found, key=lambda w: abs(w - wavelength_nm))]


def _relative_noise(product: ZarrProduct, name: str) -> float:
    """Median relative standard error of a noise layer; 0 if it cannot be used."""
    plane = product[name]
    if len(plane.shape) != 2 or plane.shape[0] * plane.shape[1] > MAX_REGION_SAMPLES:
        return 0.0
    values = np.asarray(plane[:, :], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else 0.0


def _quicklook_whites(product: ZarrProduct) -> dict[int, float]:
    """Radiance shown as white in the run's quicklook.png, by band index, where recorded."""
    try:
        record: Any = product.provenance.extra["quicklook_stretch"]
        pairs = zip(record["bands"], record["radiance_white_w_m2_sr_nm"], strict=True)
        return {int(band): float(white) for band, white in pairs if float(white) > 0.0}
    except (KeyError, TypeError, ValueError, OverflowError):
        return {}


def _widened(
    product: ZarrProduct, look: Quicklook, whites: Mapping[int, float]
) -> list[tuple[float, float]] | None:
    """Stretch limits that do not blow sampling noise up into contrast, or ``None`` if those
    of ``look`` already do not. A widened range stays between zero and the quicklook's white;
    a channel without values gets a placeholder."""
    wavelengths: tuple[float | None, ...] = look.wavelength_nm or (None,) * len(look.stretch)
    noises: dict[str, float] = {}
    limits: list[tuple[float, float]] = []
    widened = False
    for index, (low, high) in enumerate(look.stretch):
        if not (math.isfinite(low) and math.isfinite(high)):
            limits.append((0.0, 1.0))
            continue
        middle = low / 2 + high / 2
        name = _noise_name(product, wavelengths[index])
        if name is not None and name not in noises:
            noises[name] = _relative_noise(product, name)
        noise = 0.0 if name is None else noises[name]
        least = max(MIN_CONTRAST, MIN_NOISE_SPANS * noise) * abs(middle)
        if high - low < least:
            start, end = middle - least / 2, middle + least / 2
            white = whites.get(look.band_indices[index], math.inf)
            if start < 0.0 <= low:
                start, end = 0.0, end - start
            if end > white:
                start, end = max(0.0, start - (end - white)), white
            start, end = min(start, low), max(end, high)
            widened = widened or (start, end) != (low, high)
            low, high = start, end
        if not low < high:
            low, high = middle - 0.5, middle + 0.5
        limits.append((low, high))
    return limits if widened else None


def render_layer(
    project: str | os.PathLike[str],
    product_id: str,
    layer: str,
    *,
    bands: tuple[int, ...] | None = None,
    wavelength_nm: tuple[float, ...] | None = None,
    percentiles: tuple[float, float] | None = None,
    stretch: Sequence[tuple[float, float]] | None = None,
    gamma: float = 1.0,
    window: tuple[int | None, int | None, int | None, int | None] = (None, None, None, None),
    max_dim: int = 1024,
) -> LayerImage:
    """:func:`orss.io.render_quicklook` of one layer (no-data transparent), or of the window
    ``(row, col, rows, cols)`` of it (``None``: from the top left, to the far edge).

    Without ``percentiles`` or ``stretch`` the range is that of the 2nd to 98th percentile,
    widened for radiance and reflectance so that sampling noise does not look like contrast.

    Raises:
        ProductNotFoundError, InvalidProductError (bad bands, window or options).
    """
    with open_product(Path(project), product_id) as product:
        source = _layer(product, layer)
        height, width = source.shape[:2]
        row = 0 if window[0] is None else window[0]
        col = 0 if window[1] is None else window[1]
        rows = height - row if window[2] is None else window[2]
        cols = width - col if window[3] is None else window[3]
        whole = (row, col, rows, cols) == (0, 0, height, width)

        def draw(limits: Sequence[tuple[float, float]] | None) -> Quicklook:
            return render_quicklook(
                source,
                bands=bands,
                wavelength_nm=wavelength_nm,
                percentiles=(2.0, 98.0) if percentiles is None else percentiles,
                stretch=limits,
                gamma=gamma,
                window=None if whole else (row, col, rows, cols),
                max_dim=max_dim,
                transparent_nodata=True,
            )

        look = draw(stretch)
        wider = None
        if stretch is None and percentiles is None and source.kind.value in _WIDENED_KINDS:
            whites = _quicklook_whites(product) if source.kind.value == "radiance" else {}
            wider = _widened(product, look, whites)
        empty = [not math.isfinite(low) for low, _ in look.stretch]
        if wider is not None:
            look = draw(wider)
    info = ImageInfo(
        band_indices=look.band_indices,
        wavelength_nm=look.wavelength_nm,
        stretch=tuple(
            (None, None)
            if none
            else (None if math.isnan(lo) else lo, None if math.isnan(hi) else hi)
            for (lo, hi), none in zip(look.stretch, empty, strict=True)
        ),
        downsample_factor=look.downsample_factor,
        row=row,
        col=col,
        rows=rows,
        cols=cols,
        width=look.width,
        height=look.height,
        widened=wider is not None,
    )
    return LayerImage(png=look.png, info=info)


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
    taking the centre sample of each block, as quick-looks of masks do; returns
    ``(png, downsample_factor)``."""
    if not 1 <= max_dim <= 8192:
        raise InvalidProductError(f"max_dim must be from 1 to 8192; got {max_dim}")
    with open_product(Path(project), product_id) as product:
        source = _layer(product, layer)
        plane = _label_plane(source, band)
        nodata = _nodata_int(source)
    factor = max(1, -(-max(plane.shape) // max_dim))
    picks = []
    for size in plane.shape:
        starts = np.arange(0, size, factor)
        picks.append(starts + np.minimum(factor, size - starts) // 2)
    small = plane[np.ix_(*picks)].astype(np.int64)
    rgba = np.empty((*small.shape, 4), dtype=np.uint8)
    rgba[..., :3] = _colors(small)
    rgba[..., 3] = 255
    if nodata is not None:
        rgba[small == nodata] = 0
    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format="PNG")
    return buffer.getvalue(), factor


def _class_names(extra: Mapping[str, Any], layer: str) -> Mapping[str, Any]:
    tables = extra.get("class_names")
    table = tables.get(layer) if isinstance(tables, Mapping) else None
    return table if isinstance(table, Mapping) else {}


def label_legend(
    project: str | os.PathLike[str], product_id: str, layer: str, *, band: int | None = None
) -> LabelLegend:
    """The values present in a label layer, their colours, pixel counts and, where the product
    records them (see the module docstring), names.

    Raises:
        LimitExceededError: more than ``MAX_LABEL_CLASSES`` distinct values.
    """
    with open_product(Path(project), product_id) as product:
        source = _layer(product, layer)
        values, counts = np.unique(_label_plane(source, band), return_counts=True)
        nodata = _nodata_int(source)
        names = _class_names(product.provenance.extra, layer)
        labels = product.provenance.extra.get("labels")
    # scattered copies are named by ranges of ids, not one by one
    ranged = labels if layer == "instance_mask" and isinstance(labels, Mapping) else None
    if len(values) > MAX_LABEL_CLASSES:
        raise LimitExceededError(
            f"layer {layer!r} has {len(values)} distinct values; a legend holds at most "
            f"{MAX_LABEL_CLASSES}"
        )
    colors = _colors(values.astype(np.int64))
    classes = []
    for value, count, color in zip(values, counts, colors, strict=True):
        if nodata is not None and int(value) == nodata:
            continue
        name = names.get(str(int(value)))
        if name is None and ranged is not None:
            name = instance_name(ranged, int(value))
        classes.append(
            LabelClass(
                value=int(value),
                name=escape_text(name, 200) if isinstance(name, str) else None,
                color="#" + color.tobytes().hex(),
                pixel_count=int(count),
            )
        )
    return LabelLegend(layer=layer, band=band, nodata=nodata, classes=tuple(classes))
