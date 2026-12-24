"""Published models: what a scene still needs, and fetching it.

Progress and cancelling are those of any job (``/jobs/{job_id}``, ``/events``, ``/cancel``).
Requests name a project's scene or ids of the index; the user's own models are never listed.
"""

from typing import Annotated

from fastapi import APIRouter, Query

from orss.api.context import ContextDep
from orss.api.models import (
    FetchModels,
    ModelNeeded,
    ModelsNeeded,
    SimpleShapesResult,
    UseSimpleShapes,
)
from orss.services.jobs import JobStatus
from orss.services.model_jobs import ModelFetchParameters, running_model_fetch, start_model_fetch

__all__ = ["router"]

router = APIRouter()

_Name = Annotated[str, Query(max_length=64)]


@router.get("/models/needed", operation_id="listNeededModels")
def needed(context: ContextDep, project: _Name, scene: _Name) -> ModelsNeeded:
    """The published models the scene names and lacks, and what fetching them downloads."""
    # imported here: the recipes need numpy, which opening the server does not
    from orss.services.car_park_example import can_use_simple_shapes
    from orss.services.models import library_with_published, scene_models

    library = library_with_published()
    root = context.project(project)
    found = scene_models(root, scene, library)
    return ModelsNeeded(
        models=tuple(ModelNeeded.model_validate(m, from_attributes=True) for m in found.models),
        total_bytes=found.total_bytes,
        unknown_paths=found.unknown_paths,
        job=running_model_fetch(context.runner),
        simple_shapes=bool(found.models) and can_use_simple_shapes(root, scene),
    )


@router.post("/models/simple-shapes", operation_id="useSimpleShapes", status_code=201)
def simple_shapes(body: UseSimpleShapes, context: ContextDep) -> SimpleShapesResult:
    """Write the car park example's scene again without published models: for a computer that
    cannot reach the site. Undo by restoring ``previous``."""
    from orss.services.car_park_example import use_simple_shapes

    done = use_simple_shapes(context.project(body.project), body.scene, author="studio")
    return SimpleShapesResult(revision=done.revision, previous=done.previous)


@router.post("/models/fetch", operation_id="fetchModels", status_code=202)
def fetch(body: FetchModels, context: ContextDep) -> JobStatus:
    parameters = ModelFetchParameters(scene=body.scene, models=body.models, fine=body.fine)
    root = None if body.project is None else context.project(body.project)
    return start_model_fetch(context.runner, parameters, project=body.project, root=root)
