"""A run's product as files other software opens: GeoTIFF, ENVI, labels and the picture.

The values are the product's, unchanged. Each export is a new folder with a readable name
(project, sensor, sun time); nothing is ever written over. A cube is read and written in blocks
of rows, so memory does not grow with the image (at most one row of the store's chunks, or
:data:`BLOCK_BYTES`). A product with a place on the map gives georeferenced GeoTIFFs; one
without gives files with no position at all, and says its ground pixel size in words.

The files of a project's export lie in ``<project>/outputs/exports/<name>/``; those of a run
directory beside it.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import unicodedata
import zipfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from orss.errors import (
    DiskSpaceError,
    InvalidProductError,
    ProductNotFoundError,
    ProductWriteError,
    UnsafePathError,
)
from orss.io import (
    ZarrLayer,
    ZarrProduct,
    envi,
    read_zarr,
    render_quicklook,
    write_envi,
    write_geotiff_cube,
)
from orss.io.limits import DEFAULT_READ_LIMITS
from orss.services.jobs import PARTIAL_MARKER_NAME
from orss.services.products import open_product
from orss.services.projects import resolve_in_project
from orss.services.run.output import (
    PRODUCT_NAME,
    QUICKLOOK_NAME,
    staging_directory,
    sweep_dead_runs,
)
from orss.services.run.product import free_disk_bytes

__all__ = [
    "BLOCK_BYTES",
    "JOB_BYTES",
    "ExportCube",
    "ExportFile",
    "ExportOptions",
    "ExportRequest",
    "ExportResult",
    "PictureLook",
    "export_download",
    "export_options",
    "export_product",
    "export_run",
    "export_size",
    "show_export",
]

BLOCK_BYTES: Final = 16 * 2**20
"""Most bytes of one block of rows, unless one row of the store's chunks is larger."""
JOB_BYTES: Final = 150 * 10**6
"""An export of more than this may take over two seconds: interfaces run it as a job."""
_FOLDER: Final = "exports"
_MARGIN_BYTES: Final = 100 * 10**6
"""Free space left over after an export; less and it is refused."""
_ATTRIBUTION: Final = "ATTRIBUTION.md"
_EXPORT_ID: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,150}")
_MAX_EXPORTS_OF_A_NAME: Final = 1000

Progress = Callable[[float], None]
Check = Callable[[], None]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PictureLook(_Model):
    """The picture as a viewer shows it. Without ``lo`` and ``hi`` the 2nd to 98th
    percentile is used."""

    layer: str = "radiance"
    bands: tuple[int, ...] | None = Field(default=None, max_length=3)
    lo: tuple[float, ...] | None = Field(default=None, max_length=3)
    hi: tuple[float, ...] | None = Field(default=None, max_length=3)
    gamma: float = 1.0


class ExportRequest(_Model):
    """What to export."""

    format: Literal["geotiff", "envi"] = "geotiff"
    layer: str | None = Field(
        default="radiance",
        description="A layer with bands, such as radiance; null writes no cube.",
    )
    interleave: Literal["bil", "bsq"] = Field(default="bil", description="Of an ENVI cube.")
    labels: bool = Field(default=False, description="The label layers, each a GeoTIFF.")
    other_layers: tuple[str, ...] = Field(
        default=(),
        description="Layers that are neither a cube with wavelengths nor labels, such as "
        "abundance, saturated, shadow_fraction, height or noise; each a GeoTIFF.",
    )
    picture: bool = Field(default=False, description="A PNG of the picture.")
    look: PictureLook | None = Field(
        default=None, description="How the picture looks; null: the run's quicklook.png."
    )


class ExportCube(_Model):
    layer: str
    unit: str
    bands: int
    dtype: str
    bytes: int = Field(description="Size of the values: the GeoTIFF and ENVI data file.")


class ExportOptions(_Model):
    """What a product offers for export, with sizes before anything is written."""

    cubes: tuple[ExportCube, ...]
    label_layers: tuple[str, ...]
    label_bytes: int
    other_layers: tuple[ExportCube, ...]
    picture_bytes: int = Field(description="At most; the PNG is compressed.")
    georeferenced: bool
    ground: str = Field(description="The ground pixel size, in words.")


class ExportFile(_Model):
    name: str
    bytes: int


class ExportResult(_Model):
    """An export that was written."""

    export_id: str = Field(description="The folder's name.")
    path: str = Field(description="The folder, relative to the project; else its name.")
    files: tuple[ExportFile, ...]
    bytes: int
    download_name: str = Field(description="What a download of the folder is called.")
    notes: tuple[str, ...]


# ---------------------------------------------------------------------- what there is


def _cube_names(product: ZarrProduct) -> list[str]:
    return [
        name
        for name in product.names
        if len(product[name].shape) == 3
        and product[name].bands is not None
        and product[name].kind.value != "mask"
    ]


def _label_names(product: ZarrProduct) -> list[str]:
    return [
        name
        for name in product.names
        if len(product[name].shape) == 2 and product[name].dtype.kind in "iub"
    ]


def _layer_bytes(layer: ZarrLayer) -> int:
    return int(np.prod(layer.shape)) * layer.dtype.itemsize


def _extra(product: ZarrProduct) -> Mapping[str, Any]:
    return product.provenance.extra if product.provenance is not None else {}


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if np.isfinite(value) else None


def _ground_words(product: ZarrProduct) -> str:
    extra = _extra(product)
    gsd_m = _number(_mapping(extra.get("camera")).get("nadir_gsd_m"))
    if gsd_m is None:
        return "The ground pixel size is not recorded."
    size = f"{gsd_m:.2f} m" if gsd_m >= 0.995 else f"{gsd_m * 100:.3g} cm"
    zenith_deg = _number(_mapping(extra.get("acquisition")).get("view_zenith_deg")) or 0.0
    words = f"One pixel is about {size} of ground straight below the camera"
    return words + (", more where it looks at an angle." if zenith_deg > 0.5 else ".")


def _offered(product: ZarrProduct, name: str) -> ExportCube:
    layer = product[name]
    return ExportCube(
        layer=name,
        unit=layer.unit,
        bands=layer.shape[2] if len(layer.shape) == 3 else 1,
        dtype=layer.dtype.name,
        bytes=_layer_bytes(layer),
    )


def _options(product: ZarrProduct) -> ExportOptions:
    cubes = _cube_names(product)
    labels = _label_names(product)
    others = [name for name in product.names if name not in cubes and name not in labels]
    return ExportOptions(
        cubes=tuple(_offered(product, name) for name in cubes),
        other_layers=tuple(_offered(product, name) for name in others),
        label_layers=tuple(labels),
        label_bytes=sum(_layer_bytes(product[name]) for name in labels),
        picture_bytes=product.rows * product.cols * 3,
        georeferenced=product.georeference is not None,
        ground=_ground_words(product),
    )


def export_options(project: str | os.PathLike[str], product_id: str) -> ExportOptions:
    """What the product of a project can be exported as, and how large each part is.

    Raises:
        ProductNotFoundError, or another ProductError for an unreadable store.
    """
    with open_product(Path(project), product_id) as product:
        return _options(product)


def export_size(options: ExportOptions, request: ExportRequest) -> int:
    """Bytes of the values ``request`` writes (the picture's is an upper bound).

    Raises:
        InvalidProductError: no such layer, or nothing asked for.
    """
    total = 0
    if request.layer is not None:
        sizes = {cube.layer: cube.bytes for cube in options.cubes}
        if request.layer not in sizes:
            raise InvalidProductError(
                f"no cube {request.layer!r} to export; layers with bands are {list(sizes)}"
            )
        total += sizes[request.layer]
    if request.labels:
        total += options.label_bytes
    if request.picture:
        total += options.picture_bytes
    if request.other_layers:
        others = {layer.layer: layer.bytes for layer in options.other_layers}
        for name in set(request.other_layers):
            if name not in others:
                raise InvalidProductError(
                    f"no other layer {name!r} to export; other layers are {list(others)}"
                )
            total += others[name]
    if (
        request.layer is None
        and not request.picture
        and not request.labels
        and not request.other_layers
    ):
        raise InvalidProductError("nothing to export: choose a layer, the labels or the picture")
    return total


# ---------------------------------------------------------------------- names


def _slug(text: object, limit: int = 40) -> str:
    """``text`` as part of a file name on any system: ascii letters, digits and ``-``."""
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:limit].strip("-")


def _when(product: ZarrProduct) -> str:
    acquisition = _mapping(_extra(product).get("acquisition"))
    time = acquisition.get("time_utc")
    if isinstance(time, str) and (found := re.match(r"(\d{4}-\d\d-\d\d)T(\d\d):(\d\d)", time)):
        return f"{found[1]}-{found[2]}{found[3]}utc"
    zenith_deg = _number(acquisition.get("solar_zenith_deg"))
    return "" if zenith_deg is None else f"sun{round(90 - zenith_deg)}deg"


def _digest(product: ZarrProduct) -> str:
    """SHA-256 of the provenance, as in the ENVI header."""
    record = product.provenance
    return "" if record is None else hashlib.sha256(record.to_json_bytes()).hexdigest()


def _stem(product: ZarrProduct, name: str, run: str, partial: bool) -> str:
    extra = _extra(product)
    sensor = _mapping(extra.get("settings")).get("sensor")
    parts = [_slug(name) or "orss", _slug(sensor or ""), _when(product)]
    if extra.get("preview") is True:
        parts.append("preview")
    if partial:
        parts.append("partial")
    parts.append(_slug(run, 6))
    return "_".join(p for p in parts if p)


# ---------------------------------------------------------------------- writing


class _Steps:
    """Progress by values written, and the chance to stop between blocks."""

    def __init__(self, total: int, progress: Progress | None, check: Check | None) -> None:
        self.total = max(total, 1)
        self.done = 0
        self._progress = progress
        self._check = check

    def check(self) -> None:
        if self._check is not None:
            self._check()

    def add(self, count: int) -> None:
        self.done += count
        if self._progress is not None:
            self._progress(min(self.done / self.total, 1.0))
        self.check()


def _block_rows(layer: ZarrLayer) -> int:
    """Rows of one block: whole rows of chunks, so that no chunk is decoded twice."""
    chunk = layer.chunks[0]
    row_bytes = int(np.prod(layer.shape[1:])) * layer.dtype.itemsize
    return int(chunk * max(1, BLOCK_BYTES // (chunk * row_bytes)))


def _blocks(layer: ZarrLayer, rows: int, steps: _Steps) -> Iterator[NDArray[Any]]:
    height = layer.shape[0]
    for start in range(0, height, rows):
        steps.check()
        block = layer[start : min(start + rows, height)]
        yield block
        steps.add(block.nbytes)


class _Gathered:
    """A cube for the ENVI writer. The store holds all bands of a pixel together, in chunks of
    rows, so what the writer asks in other pieces is gathered first: for band order (BSQ) as
    many bands as fit in a block, and for line order (BIL) with long rows one row of chunks,
    rather than decoding the same chunks for each piece."""

    def __init__(self, layer: ZarrLayer, steps: _Steps, interleave: Literal["bil", "bsq"]) -> None:
        self._layer = layer
        self._steps = steps
        rows, cols, bands = layer.shape
        plane = rows * cols * layer.dtype.itemsize
        self._group = max(1, BLOCK_BYTES * 2 // plane) if interleave == "bsq" else 0
        chunk_bytes = layer.chunks[0] * cols * bands * layer.dtype.itemsize
        self._by_rows = interleave == "bil" and chunk_bytes > envi.WRITE_BLOCK_BYTES
        self._cached: tuple[int, NDArray[Any]] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._layer, name)

    def _chunk_row(self, row: int) -> tuple[int, NDArray[Any]]:
        """The row of chunks that holds ``row``, and its first row."""
        start = row - row % self._layer.chunks[0]
        if self._cached is None or self._cached[0] != start:
            self._cached = None
            self._steps.check()
            stop = min(start + self._layer.chunks[0], self._layer.shape[0])
            self._cached = (start, self._layer[start:stop])
        return self._cached

    def _from_chunk_rows(self, rows: slice, cols: slice, bands: slice) -> NDArray[Any]:
        row, stop, _ = rows.indices(self._layer.shape[0])
        parts = []
        while row < stop:
            start, held = self._chunk_row(row)
            end = min(stop, start + held.shape[0])
            parts.append(held[row - start : end - start, cols, bands])
            row = end
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def read_block(
        self, rows: slice, cols: slice = slice(None), bands: slice = slice(None)
    ) -> NDArray[Any]:
        first, last, _ = bands.indices(self._layer.shape[2])
        if self._by_rows:
            block = self._from_chunk_rows(rows, cols, bands)
        elif self._group == 0 or last - first != 1:
            block = self._layer.read_block(rows, cols, bands)
        else:
            start = first - first % self._group
            if self._cached is None or self._cached[0] != start:
                self._cached = None
                stop = min(start + self._group, self._layer.shape[2])
                planes = np.empty((*self._layer.shape[:2], stop - start), dtype=self._layer.dtype)
                step = self._layer.chunks[0]
                for r0 in range(0, planes.shape[0], step):
                    self._steps.check()
                    part = slice(r0, min(r0 + step, planes.shape[0]))
                    planes[part] = self._layer[part, :, start:stop]
                self._cached = (start, planes)
            block = self._cached[1][rows, cols, first - start : last - start]
        self._steps.add(block.nbytes)
        return block


class _OneLayer:
    """A product of one layer, as a writer sees it."""

    def __init__(self, product: ZarrProduct, layer: _Gathered, name: str) -> None:
        self.names = (name,)
        self.layers = (layer,)
        self.provenance = product.provenance
        self.georeference = product.georeference
        self._layer = layer

    def __getitem__(self, name: str) -> Any:
        return self._layer

    def __contains__(self, name: object) -> bool:
        return name in self.names


def _band_items(layer: ZarrLayer) -> list[dict[str, str]]:
    bands = layer.bands
    assert bands is not None  # noqa: S101 - only cubes with bands are exported
    items = []
    for index, centre_nm in enumerate(bands.centre_nm):
        name = bands.names[index] if bands.names is not None else f"{centre_nm:g} nm"
        item = {"DESCRIPTION": name, "UNITTYPE": layer.unit, "wavelength": repr(float(centre_nm))}
        if bands.fwhm_nm is not None:
            item["fwhm"] = repr(float(bands.fwhm_nm[index]))
        item["wavelength_units"] = "nm"
        items.append(item)
    return items


def _nodata_text(layer: ZarrLayer) -> str | None:
    if isinstance(layer.nodata, float):
        return "nan"
    return None if layer.nodata is None else str(layer.nodata)


def _items(product: ZarrProduct, name: str) -> list[dict[str, str]]:
    """The GDAL metadata of each band of ``name``."""
    layer = product[name]
    if layer.bands is not None:
        return _band_items(layer)
    count = layer.shape[2] if len(layer.shape) == 3 else 1
    materials = _mapping(_extra(product).get("labels")).get(name)
    if not isinstance(materials, list | tuple) or len(materials) != count:
        materials = [name] if count == 1 else [f"{name} {i + 1}" for i in range(count)]
    return [{"DESCRIPTION": str(m), "UNITTYPE": layer.unit} for m in materials]


def _write_geotiff(
    product: ZarrProduct, name: str, target: Path, steps: _Steps, origin: str
) -> None:
    layer = product[name]
    rows = _block_rows(layer)
    shape = layer.shape if len(layer.shape) == 3 else (*layer.shape, 1)
    blocks = _blocks(layer, rows, steps)
    if len(layer.shape) == 2:
        blocks = (block[:, :, None] for block in blocks)
    text = f"ORSS {name} ({layer.unit})"
    if layer.bands is not None:
        text += "; band centres in nm: " + ", ".join(f"{c:g}" for c in layer.bands.centre_nm)
    if product.georeference is None:
        text += "; no place on the map. " + _ground_words(product)
    text += f"; {origin}provenance sha256 {_digest(product)}"
    write_geotiff_cube(
        target,
        blocks,
        shape,  # type: ignore[arg-type]
        layer.dtype,
        product.georeference,
        block_rows=rows,
        band_items=_items(product, name),
        unit=layer.unit,
        nodata=_nodata_text(layer),
        description=text,
    )


def _write_envi(
    product: ZarrProduct, name: str, folder: Path, interleave: Literal["bil", "bsq"], steps: _Steps
) -> list[str]:
    """Write the ENVI files of ``name`` into ``folder``; returns notes."""
    layer = _Gathered(product[name], steps, interleave)
    only = _OneLayer(product, layer, name)
    notes = []
    drop = False
    if product.georeference is not None:
        block = _mapping(product.georeference.get("map"))
        transform = block.get("transform")
        drop = transform is None or float(transform[2]) != 0.0 or float(transform[4]) != 0.0
        if drop:
            notes.append(
                "The ENVI header cannot hold this map position (the view is tilted or turned); "
                "a GeoTIFF export keeps it."
            )
    try:
        bundle = write_envi(
            only, name, folder, f"{name}.envi", interleave=interleave, drop_georeference=drop
        )
    except ProductWriteError as exc:
        # the writer wraps whatever its source raises: what stopped the export is raised as it was
        if exc.__cause__ is not None and not isinstance(exc.__cause__, OSError):
            raise exc.__cause__ from None
        raise
    for file in bundle.iterdir():
        file.replace(folder / file.name)
    bundle.rmdir()
    return notes


def _write_labels(product: ZarrProduct, folder: Path, stem: str, steps: _Steps) -> None:
    names: dict[str, dict[str, str]] = {}
    recorded = _mapping(_extra(product).get("class_names"))
    for name in _label_names(product):
        layer = product[name]
        values = layer[:, :]
        if values.dtype == np.bool_:
            values = values.astype(np.uint8)
        item = {"DESCRIPTION": name}
        write_geotiff_cube(
            folder / f"{stem}_labels_{name}.tif",
            [values[:, :, None]],
            (*layer.shape, 1),  # type: ignore[arg-type]
            values.dtype,
            product.georeference,
            block_rows=layer.shape[0],
            band_items=[item],
            unit=layer.unit,
            nodata=_nodata_text(layer),
            description=f"ORSS {name}",
        )
        table = _mapping(recorded.get(name))
        if table:
            names[name] = {str(key): str(value) for key, value in table.items()}
        steps.add(values.nbytes)
    if names:
        (folder / f"{stem}_labels.json").write_text(
            json.dumps(names, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def _write_picture(
    product: ZarrProduct, run_dir: Path, target: Path, look: PictureLook | None
) -> None:
    saved = run_dir / QUICKLOOK_NAME
    if look is None and saved.is_file() and not saved.is_symlink():
        shutil.copyfile(saved, target)
        return
    look = look or PictureLook()
    if look.layer not in product.names:
        raise InvalidProductError(f"no layer {look.layer!r}; layers are {list(product.names)}")
    if (look.lo is None) != (look.hi is None) or len(look.lo or ()) != len(look.hi or ()):
        raise InvalidProductError("give lo and hi together, as many of each")
    drawn = render_quicklook(
        product[look.layer],
        bands=look.bands,
        stretch=None if look.lo is None else list(zip(look.lo, look.hi or (), strict=True)),
        gamma=look.gamma,
        max_dim=8192,
        transparent_nodata=True,
    )
    target.write_bytes(drawn.png)


def _write_all(
    product: ZarrProduct,
    run_dir: Path,
    folder: Path,
    stem: str,
    request: ExportRequest,
    steps: _Steps,
    origin: str,
    partial: bool,
) -> list[str]:
    notes: list[str] = []
    if partial:
        notes.append("The run did not finish successfully: this result may be incomplete.")
    if request.layer is not None:
        if request.format == "geotiff":
            target = folder / f"{stem}_{request.layer}.tif"
            _write_geotiff(product, request.layer, target, steps, origin)
        else:
            notes += _write_envi(product, request.layer, folder, request.interleave, steps)
    for name in dict.fromkeys(request.other_layers):
        _write_geotiff(product, name, folder / f"{stem}_{name}.tif", steps, origin)
    if request.labels:
        _write_labels(product, folder, stem, steps)
    if request.picture:
        _write_picture(product, run_dir, folder / f"{stem}_picture.png", request.look)
        steps.add(product.rows * product.cols * 3)
    credit = run_dir / _ATTRIBUTION
    if credit.is_file() and not credit.is_symlink():
        shutil.copyfile(credit, folder / _ATTRIBUTION)
    if product.georeference is None:
        notes.append(
            "No place on the map, so the files have no position. " + _ground_words(product)
        )
    if _extra(product).get("preview") is True:
        notes.append("From a preview: coarse and noisy, not for measurements.")
    return notes


def _free_name(stem: str) -> Iterator[str]:
    yield stem
    for number in range(2, _MAX_EXPORTS_OF_A_NAME):
        yield f"{stem}-{number}"


def _keep(staging: Path, parent: Path, stem: str) -> Path:
    """Move the finished files into a new folder of ``parent`` that no other export has."""
    for name in _free_name(stem):
        final = parent / name
        try:
            final.mkdir()  # reserves the name: nothing is ever written over
        except FileExistsError:
            continue
        try:
            for file in list(staging.iterdir()):
                if file.name != ".lock":
                    file.replace(final / file.name)
        except BaseException:
            shutil.rmtree(final, ignore_errors=True)  # this export's own, just made
            raise
        return final
    raise InvalidProductError(f"there are too many exports called {stem}; delete some")


def _write(
    product: ZarrProduct,
    run_dir: Path,
    parent: Path,
    stem: str,
    request: ExportRequest,
    progress: Progress | None,
    check: Check | None,
    origin: str,
    partial: bool,
) -> tuple[Path, tuple[str, ...]]:
    size = export_size(_options(product), request)
    try:
        return _write_staged(
            product, run_dir, parent, stem, request, size, progress, check, origin, partial
        )
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            raise DiskSpaceError(
                "the disk became full while the export was written; free some space or export less"
            ) from exc
        raise ProductWriteError(
            f"the export could not be written ({exc.strerror or type(exc).__name__})"
        ) from exc


def _write_staged(
    product: ZarrProduct,
    run_dir: Path,
    parent: Path,
    stem: str,
    request: ExportRequest,
    size: int,
    progress: Progress | None,
    check: Check | None,
    origin: str,
    partial: bool,
) -> tuple[Path, tuple[str, ...]]:
    parent.mkdir(parents=True, exist_ok=True)
    free = free_disk_bytes(parent)
    if size + _MARGIN_BYTES > free:
        raise DiskSpaceError(
            f"the export needs about {size / 1e6:.0f} MB and only {free / 1e6:.0f} MB is free; "
            "free some space or export less"
        )
    sweep_dead_runs(parent, "export")
    steps = _Steps(size, progress, check)
    staging = parent / f".export.partial-{secrets.token_hex(8)}"
    with staging_directory(staging) as folder:
        steps.check()
        notes = _write_all(product, run_dir, folder, stem, request, steps, origin, partial)
        steps.check()
        final = _keep(folder, parent, stem)
    return final, tuple(notes)


def _files(folder: Path) -> list[Path]:
    """The files of an export, the credits last."""
    found = (p for p in folder.iterdir() if p.is_file() and not p.is_symlink())
    return sorted(found, key=lambda p: (p.name == _ATTRIBUTION, p.name))


def _result(folder: Path, path: str, notes: tuple[str, ...]) -> ExportResult:
    files = tuple(ExportFile(name=p.name, bytes=p.stat().st_size) for p in _files(folder))
    return ExportResult(
        export_id=folder.name,
        path=path,
        files=files,
        bytes=sum(f.bytes for f in files),
        download_name=files[0].name if len(files) == 1 else f"{folder.name}.zip",
        notes=notes,
    )


def export_product(
    project: str | os.PathLike[str],
    product_id: str,
    request: ExportRequest,
    *,
    progress: Progress | None = None,
    check: Check | None = None,
) -> ExportResult:
    """Write ``request`` of a project's product into a new folder of ``outputs/exports/``.

    Args:
        progress: called with the fraction done, 0 to 1.
        check: called between blocks; raise in it to stop. Nothing is then left behind.

    Raises:
        ProductNotFoundError, InvalidProductError (no such layer, nothing asked for),
        DiskSpaceError, ProductWriteError, ProductReadError, UnsafePathError.
    """
    root = Path(project)
    parent = resolve_in_project(root, "outputs", _FOLDER)
    with open_product(root, product_id) as product:
        store = resolve_in_project(root, "outputs", product_id.replace("~", "/"))
        job = product_id.split("~", 1)[0]
        partial = (root / "outputs" / job / PARTIAL_MARKER_NAME).is_file()
        final, notes = _write(
            product,
            store.parent,
            parent,
            _stem(product, root.resolve().name, job.removeprefix("job-"), partial),
            request,
            progress,
            check,
            f"{'job' if job.startswith('job-') else 'run'} {job}; ",
            partial,
        )
    return _result(final, f"outputs/{_FOLDER}/{final.name}", notes)


def export_run(
    output_dir: str | os.PathLike[str],
    request: ExportRequest,
    destination: str | os.PathLike[str] | None = None,
    *,
    progress: Progress | None = None,
    check: Check | None = None,
) -> tuple[Path, ExportResult]:
    """Export the run in ``output_dir`` into a new folder inside ``destination`` (by default
    beside the run's directory: a file inside it would stand in the way of running again with
    ``--overwrite``). Returns the folder's path and what was written.

    Raises:
        As :func:`export_product`.
    """
    run_dir = Path(output_dir).resolve()
    parent = run_dir.parent if destination is None else Path(destination)
    if not (run_dir / PRODUCT_NAME / "zarr.json").is_file():
        raise ProductNotFoundError(
            f"{Path(output_dir).name} holds no run (no {PRODUCT_NAME}); give the folder that "
            "`orss run -o` wrote"
        )
    with read_zarr(run_dir / PRODUCT_NAME, limits=DEFAULT_READ_LIMITS) as product:
        partial = (run_dir / PARTIAL_MARKER_NAME).is_file()
        stem = _stem(product, run_dir.name, _digest(product), partial)
        final, notes = _write(product, run_dir, parent, stem, request, progress, check, "", partial)
    return final, _result(final, final.name, notes)


# ---------------------------------------------------------------------- download and show


def _export_folder(project: str | os.PathLike[str], export_id: str) -> Path:
    if not isinstance(export_id, str) or not _EXPORT_ID.fullmatch(export_id):
        raise UnsafePathError("no such export")
    folder = resolve_in_project(project, "outputs", f"{_FOLDER}/{export_id}")
    if not folder.is_dir():
        raise ProductNotFoundError(f"no export {export_id!r}; export the product again")
    return folder


class _Pipe:
    """A file that zipfile writes into and a generator empties."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def write(self, data: bytes) -> int:
        self.parts.append(bytes(data))
        return len(data)

    def flush(self) -> None:
        pass

    def take(self) -> Iterator[bytes]:
        parts, self.parts = self.parts, []
        yield from parts


def _zipped(files: list[Path], folder: str) -> Iterator[bytes]:
    pipe = _Pipe()
    with zipfile.ZipFile(pipe, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:  # type: ignore[call-overload]
        for file in files:
            info = zipfile.ZipInfo.from_file(file, f"{folder}/{file.name}")
            with file.open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
                while piece := source.read(1 << 20):
                    target.write(piece)
                    yield from pipe.take()
            yield from pipe.take()
    yield from pipe.take()


def export_download(
    project: str | os.PathLike[str], export_id: str
) -> tuple[str, Path | None, Iterator[bytes] | None]:
    """What a download of an export is: ``(file name, the file, None)`` for a folder of one
    file, else ``(name.zip, None, the zip's bytes, made as they are read)``.

    Raises:
        ProductNotFoundError, UnsafePathError.
    """
    folder = _export_folder(project, export_id)
    files = _files(folder)
    if not files:
        raise ProductNotFoundError(f"export {export_id!r} has no files")
    if len(files) == 1:
        return files[0].name, files[0], None
    return f"{export_id}.zip", None, _zipped(files, export_id)


def _file_browser() -> list[str]:
    commands = {"darwin": ["/usr/bin/open"], "win32": [_explorer()]}
    if sys.platform in commands:
        return commands[sys.platform]
    found = shutil.which("xdg-open")
    return [found] if found else []


def _explorer() -> str:
    return str(Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "explorer.exe")


def show_export(project: str | os.PathLike[str], export_id: str) -> None:
    """Open the export's folder in Finder, Explorer or the system's file browser. Only a folder
    of the project's exports can be opened: the name is checked, no path is taken.

    Raises:
        ProductNotFoundError, UnsafePathError, InvalidProductError (no file browser).
    """
    folder = _export_folder(project, export_id)
    command = _file_browser()
    if not command:
        raise InvalidProductError("this system has no program to show a folder with")
    with contextlib.suppress(subprocess.TimeoutExpired):
        try:
            subprocess.run([*command, str(folder)], check=False, timeout=10)  # noqa: S603
        except OSError as exc:
            raise InvalidProductError(f"the folder could not be shown ({exc.strerror})") from exc
