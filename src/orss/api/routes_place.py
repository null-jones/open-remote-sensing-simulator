"""A place from a map file: the file sent in pieces, its plan, and what a box of it holds.

Adapter only: :mod:`orss.services.place_upload` and :mod:`orss.services.place_plan`. The scene is
made by the job ``scene.from_map``.
"""

import base64
import binascii
from typing import Annotated

from fastapi import APIRouter, Path, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from orss.api.context import ContextDep
from orss.api.errors import ApiError
from orss.services.place_map import KeptMap
from orss.services.place_plan import (
    PLAN_SIDE_M,
    BoxRequest,
    BoxSummary,
    MapPlan,
    MapStreets,
)
from orss.services.place_upload import PIECE_BYTES, UploadStatus

__all__ = ["router"]

router = APIRouter()

_UPLOADS = "/projects/{slug}/maps/uploads"
_MOST_TEXT = 4 * ((PIECE_BYTES + 2) // 3)
"""Characters of a full piece written as base64."""


class UploadStart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    size_bytes: int = Field(description="Size of the whole file.")


class UploadPiece(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: str = Field(max_length=_MOST_TEXT, description="The piece's bytes, base64.")


@router.post(_UPLOADS, operation_id="startMapUpload", status_code=201)
def start(slug: str, body: UploadStart, context: ContextDep) -> UploadStatus:
    return context.uploads.start(context.project(slug), body.size_bytes)


@router.put(_UPLOADS + "/{upload_id}/pieces/{index}", operation_id="sendMapPiece")
def piece(
    slug: str,
    upload_id: str,
    index: Annotated[int, Path(ge=0)],
    body: UploadPiece,
    context: ContextDep,
) -> UploadStatus:
    try:
        data = base64.b64decode(body.data, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(422, "invalid_request", "data: not base64") from None
    return context.uploads.add(context.project(slug), upload_id, index, data)


@router.post(_UPLOADS + "/{upload_id}/finish", operation_id="finishMapUpload")
async def finish(slug: str, upload_id: str, request: Request, context: ContextDep) -> KeptMap:
    root = context.project(slug)
    return await context.maps.run(
        request, lambda: context.uploads.finish(root, upload_id, context.places.keep)
    )


@router.delete(_UPLOADS + "/{upload_id}", operation_id="cancelMapUpload", status_code=204)
def cancel(slug: str, upload_id: str, context: ContextDep) -> Response:
    context.uploads.cancel(context.project(slug), upload_id)
    return Response(status_code=204)


@router.get("/projects/{slug}/maps/{name}/plan", operation_id="getMapPlan")
async def plan(
    slug: str,
    name: str,
    request: Request,
    context: ContextDep,
    east_m: Annotated[float, Query(ge=-1e6, le=1e6, allow_inf_nan=False)] = 0.0,
    north_m: Annotated[float, Query(ge=-1e6, le=1e6, allow_inf_nan=False)] = 0.0,
    span_m: Annotated[float, Query(gt=0, le=1e6, allow_inf_nan=False)] = PLAN_SIDE_M,
) -> MapPlan:
    root = context.project(slug)
    return await context.maps.run(
        request, lambda: context.places.plan(root, name, east_m, north_m, span_m)
    )


@router.get("/projects/{slug}/maps/{name}/streets", operation_id="getMapStreets")
async def streets(slug: str, name: str, request: Request, context: ContextDep) -> MapStreets:
    root = context.project(slug)
    return await context.maps.run(request, lambda: context.places.streets(root, name))


@router.post("/projects/{slug}/maps/{name}/box", operation_id="summariseMapBox")
async def box(
    slug: str, name: str, body: BoxRequest, request: Request, context: ContextDep
) -> BoxSummary:
    root = context.project(slug)
    return await context.maps.run(request, lambda: context.places.box(root, name, body))
