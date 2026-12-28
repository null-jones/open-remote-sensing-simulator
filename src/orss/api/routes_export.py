"""A product as files: what there is, writing it, downloading it and showing its folder."""

from urllib.parse import quote

from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse, StreamingResponse

from orss.api.context import ContextDep
from orss.api.errors import ApiError
from orss.services.export import (
    ExportOptions,
    ExportRequest,
    export_download,
    export_options,
    show_export,
)
from orss.services.export_job import ExportStarted, begin_export

__all__ = ["router"]

router = APIRouter()

_PRODUCT = "/projects/{slug}/products/{product_id}/export"
_EXPORT = "/projects/{slug}/exports/{export_id}"


class ExportOffer(ExportOptions):
    """What the product can be exported as, and whether this computer's folder can be shown."""

    can_show: bool


def _local(context: ContextDep) -> bool:
    """The person at the browser sits at this computer: a server that asks for no token listens
    only on it, and ``orss studio`` does so too."""
    return context.token is None or context.studio is not None


@router.get(_PRODUCT, operation_id="getExportOptions")
def options(slug: str, product_id: str, context: ContextDep) -> ExportOffer:
    found = export_options(context.project(slug), product_id)
    return ExportOffer(**found.model_dump(), can_show=_local(context))


@router.post(_PRODUCT, operation_id="exportProduct")
async def export(
    slug: str, product_id: str, body: ExportRequest, request: Request, context: ContextDep
) -> ExportStarted:
    """Write the files; a large export is a job whose result names them."""

    def work() -> ExportStarted:
        return begin_export(context.runner, slug, context.project(slug), product_id, body)

    return await context.heavy.run(request, work)


@router.get(
    f"{_EXPORT}/download",
    operation_id="downloadExport",
    response_class=Response,
    responses={200: {"content": {"application/octet-stream": {}}}},
)
def download(slug: str, export_id: str, context: ContextDep) -> Response:
    """The one file of the export, or all its files as a zip."""
    name, file, pieces = export_download(context.project(slug), export_id)
    if file is not None:
        return FileResponse(file, filename=name, media_type="application/octet-stream")
    assert pieces is not None  # noqa: S101 - one or the other
    return StreamingResponse(
        pieces,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename*=utf-8''{quote(name)}"},
    )


@router.post(f"{_EXPORT}/show", operation_id="showExport", status_code=204)
def show(slug: str, export_id: str, context: ContextDep) -> Response:
    """Open the export's folder in the file browser of the computer ORSS runs on."""
    if not _local(context):
        raise ApiError(403, "forbidden", "Folders can be shown only on the computer ORSS runs on.")
    show_export(context.project(slug), export_id)
    return Response(status_code=204)
