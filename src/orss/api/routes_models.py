"""Published models: what a scene still needs, and fetching it.

Progress and cancelling are those of any job (``/jobs/{job_id}``, ``/events``, ``/cancel``).
Requests name a project's scene or ids of the index; the user's own models are never listed.
"""

from typing import Annotated

from fastapi import APIRouter, Query

from orss.api.context import ContextDep
from orss.api.models import FetchModels, ModelNeeded, ModelsNeeded
from orss.services.jobs import JobStatus
from orss.services.model_jobs import ModelFetchParameters, running_model_fetch, start_model_fetch

__all__ = ["router"]

router = APIRouter()

_Name = Annotated[str, Query(max_length=64)]


@router.get("/models/needed", operation_id="listNeededModels")
def needed(context: ContextDep, project: _Name, scene: _Name) -> ModelsNeeded:
    """The published models the scene names and lacks, and what fetching them downloads."""
    # imported here: the recipes need numpy, which opening the server does not
    from orss.services.models import scene_models
    from orss.services.recipes import asset_library

    library = asset_library(published=True)
    assert library is not None  # noqa: S101 - published, or there is no data folder
    found = scene_models(context.project(project), scene, library)
    return ModelsNeeded(
        models=tuple(ModelNeeded.model_validate(m, from_attributes=True) for m in found.models),
        total_bytes=found.total_bytes,
        job=running_model_fetch(context.runner),
    )


@router.post("/models/fetch", operation_id="fetchModels", status_code=202)
def fetch(body: FetchModels, context: ContextDep) -> JobStatus:
    parameters = ModelFetchParameters(scene=body.scene, models=body.models, fine=body.fine)
    root = None if body.project is None else context.project(body.project)
    return start_model_fetch(context.runner, parameters, project=body.project, root=root)
