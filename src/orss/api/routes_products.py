"""Products for the image viewer."""

import json
from typing import Annotated, Any

from fastapi import APIRouter, Query, Response

from orss.api.context import ContextDep
from orss.services.products import (
    LabelLegend,
    ProductDetails,
    ProductList,
    RegionSpectrum,
    Spectrum,
    describe_product,
    label_image,
    label_legend,
    list_products,
    pixel_spectrum,
    region_spectrum,
    render_layer,
)

__all__ = ["router"]

router = APIRouter()

_PRODUCT = "/projects/{slug}/products/{product_id}"
_LAYER = _PRODUCT + "/layers/{layer}"
_HEADER = {"schema": {"type": "string"}}
_PNG: dict[int | str, dict[str, Any]] = {
    200: {
        "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}},
        "headers": {
            "X-Orss-Downsample": _HEADER,
            "X-Orss-Bands": _HEADER,
            "X-Orss-Wavelengths-Nm": _HEADER,
            "X-Orss-Stretch": _HEADER,
        },
    }
}


@router.get("/projects/{slug}/products", operation_id="listProducts")
def products(
    slug: str, context: ContextDep, limit: int = 50, cursor: str | None = None
) -> ProductList:
    return list_products(context.project(slug), limit=limit, cursor=cursor)


@router.get(_PRODUCT, operation_id="getProduct")
def product(slug: str, product_id: str, context: ContextDep) -> ProductDetails:
    return describe_product(context.project(slug), product_id)


@router.get(
    f"{_LAYER}/image.png",
    operation_id="getLayerImage",
    response_class=Response,
    responses=_PNG,
)
def image(
    slug: str,
    product_id: str,
    layer: str,
    context: ContextDep,
    band: Annotated[list[int] | None, Query(max_length=3)] = None,
    wavelength_nm: Annotated[list[float] | None, Query(max_length=3)] = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
    gamma: float = 1.0,
    max_dim: int = 1024,
) -> Response:
    project = context.project(slug)
    with context.heavy:
        look = render_layer(
            project,
            product_id,
            layer,
            bands=None if band is None else tuple(band),
            wavelength_nm=None if wavelength_nm is None else tuple(wavelength_nm),
            percentiles=(p_low, p_high),
            gamma=gamma,
            max_dim=max_dim,
        )
    stretch = [[None if v != v else v for v in pair] for pair in look.stretch]  # NaN to null
    return Response(
        look.png,
        media_type="image/png",
        headers={
            "X-Orss-Downsample": str(look.downsample_factor),
            "X-Orss-Bands": json.dumps(look.band_indices),
            "X-Orss-Wavelengths-Nm": json.dumps(look.wavelength_nm),
            "X-Orss-Stretch": json.dumps(stretch),
        },
    )


@router.get(f"{_LAYER}/pixel", operation_id="getPixelSpectrum")
def pixel(
    slug: str, product_id: str, layer: str, row: int, col: int, context: ContextDep
) -> Spectrum:
    return pixel_spectrum(context.project(slug), product_id, layer, row, col)


@router.get(f"{_LAYER}/region", operation_id="getRegionSpectrum")
def region(
    slug: str,
    product_id: str,
    layer: str,
    row: int,
    col: int,
    rows: int,
    cols: int,
    context: ContextDep,
) -> RegionSpectrum:
    project = context.project(slug)
    with context.heavy:
        return region_spectrum(project, product_id, layer, row, col, rows, cols)


@router.get(
    f"{_LAYER}/labels.png",
    operation_id="getLabelImage",
    response_class=Response,
    responses={200: {"content": _PNG[200]["content"]}},
)
def labels(
    slug: str,
    product_id: str,
    layer: str,
    context: ContextDep,
    band: int | None = None,
    max_dim: int = 1024,
) -> Response:
    project = context.project(slug)
    with context.heavy:
        png, factor = label_image(project, product_id, layer, band=band, max_dim=max_dim)
    return Response(png, media_type="image/png", headers={"X-Orss-Downsample": str(factor)})


@router.get(f"{_LAYER}/legend", operation_id="getLabelLegend")
def legend(
    slug: str, product_id: str, layer: str, context: ContextDep, band: int | None = None
) -> LabelLegend:
    project = context.project(slug)
    with context.heavy:
        return label_legend(project, product_id, layer, band=band)
