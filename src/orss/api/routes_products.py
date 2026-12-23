"""Products for the image viewer."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response
from starlette.concurrency import run_in_threadpool

import orss
from orss.api.conditional import unchanged
from orss.api.context import Context, ContextDep
from orss.api.errors import ApiError
from orss.errors import OrssError
from orss.services.picks import PixelPicks, pick_pixels
from orss.services.products import (
    ImageInfo,
    LabelLegend,
    LayerImage,
    ProductDetails,
    ProductList,
    RegionSpectrum,
    Spectrum,
    describe_product,
    label_image,
    label_legend,
    list_products,
    pixel_spectrum,
    product_revision,
    region_spectrum,
    render_layer,
)
from orss.services.typed import TypedShare, typed_share

__all__ = ["router"]

router = APIRouter()

_PRODUCT = "/projects/{slug}/products/{product_id}"
_LAYER = _PRODUCT + "/layers/{layer}"
_HEADER = {"schema": {"type": "string"}}
_PNG_CONTENT = {"image/png": {"schema": {"type": "string", "format": "binary"}}}
_IMAGE_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "content": _PNG_CONTENT,
        "headers": {
            "ETag": _HEADER,
            "X-Orss-Downsample": _HEADER,
            "X-Orss-Bands": _HEADER,
            "X-Orss-Wavelengths-Nm": _HEADER,
            "X-Orss-Stretch": _HEADER,
            "X-Orss-Widened": _HEADER,
        },
    },
    304: {"description": "The client's copy (If-None-Match) is current."},
}


@router.get("/projects/{slug}/products", operation_id="listProducts")
def products(
    slug: str, context: ContextDep, limit: int = 50, cursor: str | None = None
) -> ProductList:
    return list_products(context.project(slug), limit=limit, cursor=cursor)


@router.get(_PRODUCT, operation_id="getProduct")
def product(slug: str, product_id: str, context: ContextDep) -> ProductDetails:
    return describe_product(context.project(slug), product_id)


@router.get(_PRODUCT + "/picks", operation_id="getProductPicks")
async def picks(slug: str, product_id: str, request: Request, context: ContextDep) -> PixelPicks:
    """A few pixels on clearly different materials, to look at first."""

    def work() -> PixelPicks:
        return pick_pixels(context.project(slug), product_id)

    return await context.heavy.run(request, work)


@router.get(_PRODUCT + "/typed", operation_id="getTypedShare")
async def typed(
    slug: str,
    product_id: str,
    row: int,
    col: int,
    request: Request,
    context: ContextDep,
    rows: int = 1,
    cols: int = 1,
) -> TypedShare:
    """How much of a pixel or area wears a spectrum that was typed in, not measured."""

    def work() -> TypedShare:
        return typed_share(context.project(slug), product_id, row, col, rows, cols)

    return await context.heavy.run(request, work)


def _cache_headers(context: Context, slug: str, product_id: str, key: object) -> dict[str, str]:
    """``ETag`` from the store's identity and the request; ``immutable`` for the products of a
    job that succeeded, which nothing writes again."""
    revision = product_revision(context.project(slug), product_id)
    text = json.dumps([orss.__version__, revision, key])
    job_id = product_id.split("~", 1)[0]
    try:
        job = context.runner.status(job_id, log_lines=0)
        finished = job.state == "succeeded" and job.project == slug
    except OrssError:  # not a job's directory
        finished = False
    return {
        "ETag": f'"{hashlib.sha256(text.encode()).hexdigest()[:32]}"',
        "Cache-Control": "private, max-age=31536000, immutable"
        if finished
        else "private, no-cache",
    }


@dataclass(frozen=True)
class _ImageQuery:
    band: Annotated[list[int] | None, Query(max_length=3)] = None
    wavelength_nm: Annotated[list[float] | None, Query(max_length=3)] = None
    p_low: float | None = None
    p_high: float | None = None
    lo: Annotated[list[float] | None, Query(max_length=3)] = None
    hi: Annotated[list[float] | None, Query(max_length=3)] = None
    gamma: float = 1.0
    row: int | None = None
    col: int | None = None
    rows: int | None = None
    cols: int | None = None
    max_dim: int = 1024


ImageQuery = Annotated[_ImageQuery, Depends(_ImageQuery)]


async def _image(
    request: Request, context: Context, slug: str, product_id: str, layer: str, q: _ImageQuery
) -> tuple[LayerImage | None, dict[str, str]]:
    """The rendered image (``None`` when the client's copy is current) and its cache headers."""
    if (q.lo is None) != (q.hi is None) or len(q.lo or ()) != len(q.hi or ()):
        raise ApiError(422, "invalid_request", "Give lo and hi together, as many of each.")
    stretch = None if q.lo is None or q.hi is None else list(zip(q.lo, q.hi, strict=True))
    key = [slug, product_id, layer, repr(q)]
    headers = await run_in_threadpool(_cache_headers, context, slug, product_id, key)
    if unchanged(request, headers["ETag"]):
        return None, headers
    image = context.images.get(headers["ETag"])
    if image is None:

        def render() -> LayerImage:
            return render_layer(
                context.project(slug),
                product_id,
                layer,
                bands=None if q.band is None else tuple(q.band),
                wavelength_nm=None if q.wavelength_nm is None else tuple(q.wavelength_nm),
                percentiles=None
                if q.p_low is None and q.p_high is None
                else (
                    2.0 if q.p_low is None else q.p_low,
                    98.0 if q.p_high is None else q.p_high,
                ),
                stretch=stretch,
                gamma=q.gamma,
                window=(q.row, q.col, q.rows, q.cols),
                max_dim=q.max_dim,
            )

        image = await context.heavy.run(request, render)
        context.images.put(headers["ETag"], image)
    return image, headers


@router.get(
    f"{_LAYER}/image.png",
    operation_id="getLayerImage",
    response_class=Response,
    responses=_IMAGE_RESPONSES,
)
async def image_png(
    slug: str,
    product_id: str,
    layer: str,
    query: ImageQuery,
    request: Request,
    context: ContextDep,
) -> Response:
    image, headers = await _image(request, context, slug, product_id, layer, query)
    if image is None:
        return Response(status_code=304, headers=headers)
    info = image.info
    headers |= {
        "X-Orss-Downsample": str(info.downsample_factor),
        "X-Orss-Bands": json.dumps(info.band_indices),
        "X-Orss-Wavelengths-Nm": json.dumps(info.wavelength_nm),
        "X-Orss-Stretch": json.dumps(info.stretch),
        "X-Orss-Widened": json.dumps(info.widened),
    }
    return Response(image.png, media_type="image/png", headers=headers)


@router.get(f"{_LAYER}/image.json", operation_id="getLayerImageInfo", response_model=ImageInfo)
async def image_info(
    slug: str,
    product_id: str,
    layer: str,
    query: ImageQuery,
    request: Request,
    response: Response,
    context: ContextDep,
) -> ImageInfo | Response:
    """What ``image.png`` with the same parameters shows, including the stretch limits used."""
    image, headers = await _image(request, context, slug, product_id, layer, query)
    if image is None:
        return Response(status_code=304, headers=headers)
    response.headers.update(headers)
    return image.info


@router.get(f"{_LAYER}/pixel", operation_id="getPixelSpectrum")
def pixel(
    slug: str, product_id: str, layer: str, row: int, col: int, context: ContextDep
) -> Spectrum:
    return pixel_spectrum(context.project(slug), product_id, layer, row, col)


@router.get(f"{_LAYER}/region", operation_id="getRegionSpectrum")
async def region(
    slug: str,
    product_id: str,
    layer: str,
    row: int,
    col: int,
    rows: int,
    cols: int,
    request: Request,
    context: ContextDep,
) -> RegionSpectrum:
    def work() -> RegionSpectrum:
        return region_spectrum(context.project(slug), product_id, layer, row, col, rows, cols)

    return await context.heavy.run(request, work)


@router.get(
    f"{_LAYER}/labels.png",
    operation_id="getLabelImage",
    response_class=Response,
    responses={200: {"content": _PNG_CONTENT}, 304: _IMAGE_RESPONSES[304]},
)
async def labels(
    slug: str,
    product_id: str,
    layer: str,
    request: Request,
    context: ContextDep,
    band: int | None = None,
    max_dim: int = 1024,
) -> Response:
    key = [slug, product_id, layer, "labels", band, max_dim]
    headers = await run_in_threadpool(_cache_headers, context, slug, product_id, key)
    if unchanged(request, headers["ETag"]):
        return Response(status_code=304, headers=headers)
    work: Callable[[], tuple[bytes, int]] = lambda: label_image(  # noqa: E731
        context.project(slug), product_id, layer, band=band, max_dim=max_dim
    )
    png, factor = await context.heavy.run(request, work)
    headers["X-Orss-Downsample"] = str(factor)
    return Response(png, media_type="image/png", headers=headers)


@router.get(f"{_LAYER}/legend", operation_id="getLabelLegend")
async def legend(
    slug: str,
    product_id: str,
    layer: str,
    request: Request,
    context: ContextDep,
    band: int | None = None,
) -> LabelLegend:
    def work() -> LabelLegend:
        return label_legend(context.project(slug), product_id, layer, band=band)

    return await context.heavy.run(request, work)
