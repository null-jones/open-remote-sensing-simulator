"""The 3D view of a scene: a description and a GLB."""

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from orss.api.context import Context, ContextDep
from orss.services.material_library import (
    MaterialLibraryBuilding,
    material_library_building,
    material_library_share,
    material_library_warming,
)
from orss.services.scene3d import SceneView, SceneViewInfo, build_view, view_revision

__all__ = ["router"]

router = APIRouter()

_BASE = "/projects/{slug}/view3d"
_GLB = "model/gltf-binary"
#: how often a request waiting for the material library looks again
_POLL_S = 0.5


class MaterialLibraryState(BaseModel):
    """What the server is doing about the material library."""

    building: bool
    """It is being built (only the first time), and views of measured materials wait."""
    share: float | None = None
    """How much of the build is done, 0 to 1, where known."""


Detail = Annotated[
    Literal["first", "full"],
    Query(
        description="`first` answers as soon as it can, with layered surfaces baked coarsely "
        "unless the full view is already at hand (`coarse` says which)."
    ),
]
Texture = Annotated[int, Query(ge=64, le=2048, description="Longest side of the ground texture.")]


async def _view(
    request: Request,
    context: Context,
    slug: str,
    scene: str | None,
    run: str | None,
    texture: int,
    detail: str,
) -> SceneView:
    """The view from the cache, or built in a slot of the heavy queue."""
    root = context.project(slug)
    key = await run_in_threadpool(view_revision, root, scene=scene, run=run, texture_px=texture)
    key = f"{slug}/{scene or ''}/{run or ''}/{key}"
    view = context.views.get(key)
    coarse = view is None and detail == "first"
    if coarse:
        key = f"{key}/first"
        view = context.views.get(key)
    if view is None:

        def build() -> SceneView:
            return build_view(root, scene=scene, run=run, texture_px=texture, coarse=coarse)

        while True:
            try:
                view = await context.heavy.run(request, build)
                break
            except MaterialLibraryBuilding:
                # Waited for outside the queue, so other requests are not held up. Another
                # request may be the one building, or the background task.
                while not await request.is_disconnected():
                    await asyncio.sleep(_POLL_S)
                    if not (material_library_warming() or material_library_building()):
                        break
        context.views.put(key, view)
    return view


def _headers(view: SceneView) -> dict[str, str]:
    tag = view.info.revision + ("-first" if view.info.coarse else "")
    return {"ETag": f'"{tag}"', "Cache-Control": "private, no-cache"}


def _unchanged(request: Request, headers: dict[str, str]) -> bool:
    wanted = request.headers.get("if-none-match", "")
    return headers["ETag"] in (tag.strip().removeprefix("W/") for tag in wanted.split(","))


@router.get("/material-library", operation_id="getMaterialLibrary")
async def material_library() -> MaterialLibraryState:
    """Whether the material library is being built, to say why a view takes long."""
    return MaterialLibraryState(
        building=material_library_building(), share=material_library_share()
    )


@router.get(
    _BASE,
    operation_id="getSceneView",
    response_model=SceneViewInfo,
    responses={304: {"description": "The client's copy (If-None-Match) is current."}},
)
async def info(
    slug: str,
    request: Request,
    response: Response,
    context: ContextDep,
    scene: str | None = None,
    run: str | None = None,
    texture: Texture = 1024,
    detail: Detail = "full",
) -> SceneViewInfo | Response:
    """What the 3D view of a saved scene (``scene``) or run (``run``) contains."""
    view = await _view(request, context, slug, scene, run, texture, detail)
    headers = _headers(view)
    if _unchanged(request, headers):
        return Response(status_code=304, headers=headers)
    response.headers.update(headers)
    return view.info


@router.get(
    f"{_BASE}/model.glb",
    operation_id="getSceneModel",
    response_class=Response,
    responses={
        200: {"content": {_GLB: {"schema": {"type": "string", "format": "binary"}}}},
        304: {"description": "The client's copy (If-None-Match) is current."},
    },
)
async def model(
    slug: str,
    request: Request,
    context: ContextDep,
    scene: str | None = None,
    run: str | None = None,
    texture: Texture = 1024,
    detail: Detail = "full",
) -> Response:
    """The view as a binary glTF, positions relative to the description's ``origin_m``."""
    view = await _view(request, context, slug, scene, run, texture, detail)
    headers = _headers(view)
    if _unchanged(request, headers):
        return Response(status_code=304, headers=headers)
    return Response(view.glb, media_type=_GLB, headers=headers)
