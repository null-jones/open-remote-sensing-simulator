"""The numbers of a product in short answers, for a caller that reads text and no files.

The values are those of :mod:`orss.services.products`, which the HTTP routes return, at the
bands chosen here; nothing is rounded or interpolated.
"""

import os
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from orss.errors import InvalidProductError, ProductNotFoundError
from orss.services.products import (
    ClassSpectrum,
    ProductDetails,
    RegionSpectrum,
    Spectrum,
    class_spectrum,
    describe_product,
    label_legend,
    list_products,
    pixel_spectrum,
    region_spectrum,
    renderer_noise,
)

__all__ = ["DEFAULT_BANDS", "read_numbers"]

DEFAULT_BANDS = 40
"""Most bands in an answer unless all, or particular wavelengths, are asked for."""
_DEFAULT_LAYERS = ("surface_reflectance", "radiance")
_MOST_NAMES = 60
"""Most materials the overview lists, the largest ones."""
_SPREAD_NOTE = "std is the spread between pixels, not noise."
_NOISE_NOTE = (
    "renderer_noise is the radiance's Monte Carlo noise of one pixel (root mean square over "
    "those asked), not of their mean."
)
_NOISY_LAYERS = ("radiance", "toa_reflectance", "dn")
"""The layers the radiance's noise says something about."""
_MOST_CHARS = 5800
"""An overview is kept under this, so the answer over MCP is under 6000 characters."""
_NAME_CHARS = 60


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NoiseEstimate(_Model):
    wavelength_nm: float
    relative_standard_error: float


class Numbers(_Model):
    """One answer. A pixel has ``values``; a region or class has ``mean``, ``std`` and ``count``;
    a call that asks for neither says what there is to ask for."""

    product_id: str
    partial: bool | None = None
    layer: str | None = None
    unit: str | None = None
    row: int | None = None
    col: int | None = None
    rows: int | None = None
    cols: int | None = None
    class_name: str | None = None
    pixels: int | None = None
    wavelength_nm: tuple[float, ...] | None = None
    values: tuple[float | None, ...] | None = None
    mean: tuple[float | None, ...] | None = None
    std: tuple[float | None, ...] | None = None
    count: int | tuple[int, ...] | None = None
    bands_total: int | None = None
    band_names: tuple[str, ...] | None = None
    bands_note: str | None = None
    renderer_noise: tuple[NoiseEstimate, ...] | None = None
    notes: str | None = None
    # the answer to a call that asks for no pixel, region or class
    image_rows: int | None = None
    image_cols: int | None = None
    layers: dict[str, str] | None = None
    classes: dict[str, int] | None = None
    materials: dict[str, int] | None = None


def _product_id(project: Path, product: str | None) -> str:
    """``product``, which may be a product id or the job id that made it; else the newest one
    of a finished job."""
    if product is not None and "~" in product:
        return product
    if product is not None:
        store = project / "outputs" / product / "product.zarr" / "zarr.json"
        plain = product not in (".", "..") and "/" not in product and "\\" not in product
        if plain and store.is_file():  # a run's job id: found however old
            return f"{product}~product.zarr"
    cursor = None
    while True:
        page = list_products(project, limit=100, cursor=cursor)
        for summary in page.products:
            if product is None:
                if not summary.partial and summary.problem is None:
                    return summary.product_id
            elif product in summary.product_id.split("~") or product == summary.product_id:
                return summary.product_id
        cursor = page.next_cursor
        if cursor is None:
            break
    if product is not None:
        return product  # the products service says that there is none
    raise ProductNotFoundError(
        "the project has no finished image yet: start_run makes one, watch_job follows it"
    )


def _chosen(
    centres: tuple[float, ...] | None,
    bands: int,
    wavelengths_nm: tuple[float, ...] | None,
    all_bands: bool,
) -> tuple[list[int], str | None]:
    """The bands to answer with and, if not all, why."""
    if wavelengths_nm is not None:
        if centres is None:
            raise InvalidProductError("this layer has no wavelengths; leave wavelengths_nm out")
        grid = np.asarray(centres)
        near = sorted({int(np.argmin(np.abs(grid - w))) for w in wavelengths_nm})
        return near, "the bands nearest to the wavelengths asked for"
    if all_bands or bands <= DEFAULT_BANDS:
        return list(range(bands)), None
    picked = np.unique(np.round(np.linspace(0, bands - 1, DEFAULT_BANDS)).astype(int))
    note = (
        f"{len(picked)} of {bands} bands, evenly spaced; all_bands=true or wavelengths_nm "
        "gives others"
    )
    return [int(i) for i in picked], note


def _overview(project: Path, product_id: str) -> Numbers:
    details = describe_product(project, product_id)
    names = [layer.name for layer in details.layers]
    counts: dict[str, dict[str, int]] = {}
    for mask in ("class_mask", "material_id"):
        if mask in names:
            legend = label_legend(project, product_id, mask)
            largest = sorted(legend.classes, key=lambda c: -c.pixel_count)[:_MOST_NAMES]
            counts[mask] = {c.name or str(c.value): c.pixel_count for c in largest}
    overview = Numbers(
        product_id=product_id,
        partial=details.partial or None,
        image_rows=details.rows,
        image_cols=details.cols,
        layers={
            layer.name: f"{layer.unit}, {layer.bands} bands"
            for layer in details.layers
            if layer.bands is not None and not layer.is_label
        },
        classes=counts.get("class_mask"),
        materials=counts.get("material_id"),
        notes="Ask with row and col (a pixel), also rows and cols (a region), class_name or "
        "materials.",
    )
    return _shortened(overview)


def _shortened(overview: Numbers) -> Numbers:
    """``overview`` without the smallest classes and materials, if their names are too long."""
    tables = {"classes": dict(overview.classes or {}), "materials": dict(overview.materials or {})}
    cut = overview
    while len(cut.model_dump_json(exclude_none=True)) > _MOST_CHARS and any(tables.values()):
        longest = max(tables.values(), key=lambda t: sum(map(len, t)))
        longest.popitem()  # they are in order of size, the smallest last
        note = f"{overview.notes} Some names are left out to keep this short."
        cut = overview.model_copy(
            update={**{k: v or None for k, v in tables.items()}, "notes": note}
        )
    return cut


def _band_names(details: ProductDetails, layer: str, bands: int) -> tuple[str, ...] | None:
    """What the bands of a layer without wavelengths are: the materials of ``abundance``."""
    extra = details.provenance.get("extra")
    labels = extra.get("labels") if isinstance(extra, dict) else None
    names = labels.get(layer) if isinstance(labels, dict) else None
    if not isinstance(names, list) or len(names) != bands:
        return None
    return tuple(str(name)[:_NAME_CHARS] for name in names)


def read_numbers(
    project: str | os.PathLike[str],
    *,
    product: str | None = None,
    layer: str | None = None,
    row: int | None = None,
    col: int | None = None,
    rows: int | None = None,
    cols: int | None = None,
    class_name: str | None = None,
    materials: tuple[str, ...] | None = None,
    wavelengths_nm: tuple[float, ...] | None = None,
    all_bands: bool = False,
) -> Numbers:
    """The spectrum of a pixel (``row``, ``col``), or the statistics of a region (also ``rows``
    and ``cols``), of the pixels of ``class_name`` in ``class_mask``, or of the pixels whose
    main material (``material_id``) is one of ``materials``; with none of these, what the
    product holds.

    ``layer`` defaults to the surface reflectance, else the radiance. At most
    :data:`DEFAULT_BANDS` bands are given unless ``all_bands`` or ``wavelengths_nm`` asks.

    Raises:
        ProductNotFoundError, InvalidProductError, LimitExceededError: as the functions of
        :mod:`orss.services.products`, and for arguments that do not go together.
    """
    root = Path(project)
    place = (row, col, rows, cols)
    by_name = [v for v in (class_name, materials) if v is not None]
    if by_name and (len(by_name) > 1 or any(v is not None for v in place)):
        raise InvalidProductError(
            "give one of class_name, materials or a place (row, col), not both"
        )
    if (row is None) != (col is None) or (rows is None) != (cols is None):
        raise InvalidProductError("row and col go together, and so do rows and cols")
    if rows is not None and row is None:
        raise InvalidProductError("a region needs row and col as well as rows and cols")
    product_id = _product_id(root, product)
    if row is None and not by_name:
        return _overview(root, product_id)
    details = describe_product(root, product_id)
    names = [found.name for found in details.layers]
    if layer is None:
        layer = next((n for n in _DEFAULT_LAYERS if n in names), "radiance")

    of_class = None
    region: tuple[int, int, int, int] | None = None
    source: ClassSpectrum | Spectrum | RegionSpectrum
    mask = "class_mask" if materials is None else "material_id"
    asked = materials if class_name is None else class_name
    if asked is not None:
        source = of_class = class_spectrum(root, product_id, layer, asked, mask=mask)
    else:
        assert row is not None  # noqa: S101 - checked above
        assert col is not None  # noqa: S101
        if rows is None or cols is None:
            source = pixel_spectrum(root, product_id, layer, row, col)
            region = (row, col, 1, 1)
        else:
            source = region_spectrum(root, product_id, layer, row, col, rows, cols)
            region = (row, col, rows, cols)

    centres = source.wavelength_nm
    of_bands = source.values if isinstance(source, Spectrum) else source.mean
    keep, note = _chosen(centres, len(of_bands), wavelengths_nm, all_bands)

    def kept(name: str) -> tuple[float, ...] | None:
        found = getattr(source, name, None)
        return None if found is None else tuple(found[i] for i in keep)

    count = kept("count")
    noise = (
        renderer_noise(root, product_id, region=region, class_name=asked, mask=mask)
        if layer in _NOISY_LAYERS
        else ()
    )
    names_of_bands = None if centres is not None else _band_names(details, layer, len(of_bands))
    notes = [_NOISE_NOTE] if noise else []
    if "values" not in type(source).model_fields:
        notes.insert(0, _SPREAD_NOTE)
    return Numbers(
        product_id=product_id,
        partial=details.partial or None,
        layer=layer,
        unit=source.unit,
        row=row,
        col=col,
        rows=rows,
        cols=cols,
        class_name=None if of_class is None else of_class.class_name[:300],
        pixels=None if of_class is None else of_class.pixels,
        wavelength_nm=None if centres is None else tuple(centres[i] for i in keep),
        values=kept("values"),
        mean=kept("mean"),
        std=kept("std"),
        count=None
        if count is None
        else (int(count[0]) if len(set(count)) == 1 else tuple(int(c) for c in count)),
        bands_total=len(of_bands) if note else None,
        bands_note=note,
        band_names=None if names_of_bands is None else tuple(names_of_bands[i] for i in keep),
        renderer_noise=tuple(
            NoiseEstimate(wavelength_nm=w, relative_standard_error=v) for w, v in noise
        )
        or None,
        notes=" ".join(notes) or None,
    )
