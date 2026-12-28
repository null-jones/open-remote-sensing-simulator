"""Projects and their documents."""

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request, Response

from orss.api.context import ContextDep
from orss.api.errors import error_response
from orss.api.models import (
    CarParkExample,
    DocumentPatch,
    DocumentRestore,
    DocumentWrite,
    ExampleProjects,
    ModelNeeded,
    ModelsNeeded,
    ProjectCreate,
    ProjectRename,
    UnusedExample,
)
from orss.services import (
    DeleteResult,
    DiffResult,
    DocumentContent,
    DocumentList,
    HistoryResult,
    PatchResult,
    ProjectDescription,
    ProjectFootprint,
    ProjectList,
    ProjectSummary,
    SaveResult,
    diff_documents,
    document_history,
    get_document,
    list_documents,
    patch_document,
    restore_revision,
    save_document,
)
from orss.services.errors_info import ServiceErrorInfo
from orss.services.example_projects import ExampleName, example_projects, unused_example
from orss.services.jobs import delete_project
from orss.services.projects import IssueInfo
from orss.services.terrain_import import (
    ProjectTerrain,
    ProjectTerrainRequest,
    import_project_terrain,
)

__all__ = ["router"]

router = APIRouter()

Kind = Literal["scene", "sensor", "atmosphere", "run", "dataset"]
_DOCUMENT = "/projects/{slug}/documents/{kind}/{name}"


def _invalid(message: str, issues: tuple[IssueInfo, ...]) -> Response:
    info = ServiceErrorInfo(
        code="spec_validation",
        message=message[:2000],
        error_type="SpecValidationError",
        issues=issues[:100],
    )
    return error_response(422, info)


@router.get("/projects", operation_id="listProjects")
def list_projects(context: ContextDep, limit: int = 50, cursor: str | None = None) -> ProjectList:
    return context.workspace.list(limit=limit, cursor=cursor)


@router.post("/projects", operation_id="createProject", status_code=201)
def create_project(body: ProjectCreate, context: ContextDep) -> ProjectSummary:
    created = context.workspace.create(
        body.slug, body.name, body.description, distinct=body.distinct_name
    )
    return created.model_copy(update={"slug": body.slug, "root": ""})


@router.get("/example-projects", operation_id="listExampleProjects")
def list_example_projects() -> ExampleProjects:
    return ExampleProjects(examples=example_projects())


@router.get("/unused-example", operation_id="findUnusedExample")
def find_unused_example(which: ExampleName, context: ContextDep) -> UnusedExample:
    return UnusedExample(slug=unused_example(context.workspace, context.runner, which))


@router.post(
    "/projects/{slug}/examples/car-park",
    operation_id="createCarParkExample",
    status_code=201,
    response_model_exclude_none=True,
)
def create_car_park_example(
    slug: str, context: ContextDep, scene_only: bool = False
) -> CarParkExample:
    # Imported here: recipes need numpy, which opening the server does not.
    from orss.services.car_park_example import save_car_park_example
    from orss.services.model_jobs import running_model_fetch
    from orss.services.models import missing_in_scene

    root = context.project(slug)
    written = save_car_park_example(root, author="studio", scene_only=scene_only)
    found = missing_in_scene(root, written.run)
    missing = None
    if found.models:
        missing = ModelsNeeded(
            models=tuple(ModelNeeded.model_validate(m, from_attributes=True) for m in found.models),
            total_bytes=found.total_bytes,
            job=running_model_fetch(context.runner),
            simple_shapes=True,
        )
    return CarParkExample(
        run=written.run, vehicle_models=written.vehicle_models, missing_models=missing
    )


@router.get("/projects/{slug}", operation_id="getProject")
def get_project(slug: str, context: ContextDep) -> ProjectDescription:
    return context.workspace.describe(slug)


@router.patch("/projects/{slug}", operation_id="renameProject")
def rename_project(slug: str, body: ProjectRename, context: ContextDep) -> ProjectSummary:
    return context.workspace.rename(slug, body.name)


@router.get("/projects/{slug}/footprint", operation_id="getProjectFootprint")
def project_footprint(slug: str, context: ContextDep) -> ProjectFootprint:
    return context.workspace.footprint(slug)


@router.delete("/projects/{slug}", operation_id="deleteProject")
def remove_project(
    slug: str, context: ContextDep, force: bool = False, stop_jobs: bool = False
) -> DeleteResult:
    return delete_project(context.workspace, context.runner, slug, force=force, stop_jobs=stop_jobs)


@router.post("/projects/{slug}/terrain", operation_id="importTerrain")
async def import_terrain(
    slug: str, body: ProjectTerrainRequest, request: Request, context: ContextDep
) -> ProjectTerrain:
    """A scene on real terrain, from an elevation file in the project's folder."""
    return await context.heavy.run(
        request, lambda: import_project_terrain(context.project(slug), body, author="api")
    )


@router.get("/projects/{slug}/documents", operation_id="listDocuments")
def documents(
    slug: str,
    context: ContextDep,
    kind: Kind | None = None,
    limit: int = 50,
    cursor: str | None = None,
) -> DocumentList:
    return list_documents(context.project(slug), kind, limit=limit, cursor=cursor)


@router.get(_DOCUMENT, operation_id="getDocument")
def read_document(
    slug: str, kind: Kind, name: str, context: ContextDep, revision: str | None = None
) -> DocumentContent:
    return get_document(context.project(slug), kind, name, revision=revision)


@router.put(
    _DOCUMENT,
    operation_id="saveDocument",
    response_model=SaveResult,
    responses={201: {"model": SaveResult, "description": "The document was created."}},
)
def write_document(
    slug: str, kind: Kind, name: str, body: DocumentWrite, context: ContextDep, response: Response
) -> SaveResult | Response:
    result = save_document(
        context.project(slug),
        kind,
        name,
        body.content,
        base_revision=body.base_revision,
        author=body.author,
        message=body.message,
        text_format=body.text_format,
        dry_run=body.dry_run,
    )
    if not result.valid and not body.dry_run:
        return _invalid(result.message, result.issues)
    if result.created and result.revision is not None and result.revision.number == 1:
        response.status_code = 201
    return result


@router.patch(_DOCUMENT, operation_id="patchDocument", response_model=PatchResult)
def patch(
    slug: str, kind: Kind, name: str, body: DocumentPatch, context: ContextDep
) -> PatchResult | Response:
    result = patch_document(
        context.project(slug),
        kind,
        name,
        body.patch,
        patch_format=body.patch_format,
        base_revision=body.base_revision,
        dry_run=body.dry_run,
        author=body.author,
        message=body.message,
    )
    if not result.valid and not body.dry_run:
        return _invalid("The patched document is invalid; nothing was saved.", result.issues)
    return result


@router.get(f"{_DOCUMENT}/history", operation_id="getDocumentHistory")
def history(
    slug: str,
    kind: Kind,
    name: str,
    context: ContextDep,
    limit: int = 50,
    cursor: str | None = None,
) -> HistoryResult:
    return document_history(context.project(slug), kind, name, limit=limit, cursor=cursor)


@router.get(f"{_DOCUMENT}/diff", operation_id="diffDocument")
def diff(
    slug: str,
    kind: Kind,
    name: str,
    context: ContextDep,
    from_revision: Annotated[str, Query(alias="from")],
    to_revision: Annotated[str | None, Query(alias="to")] = None,
    filled: bool = False,
) -> DiffResult:
    return diff_documents(
        context.project(slug), kind, name, from_revision, to_revision, filled=filled
    )


@router.post(f"{_DOCUMENT}/restore", operation_id="restoreRevision", response_model=SaveResult)
def restore(
    slug: str, kind: Kind, name: str, body: DocumentRestore, context: ContextDep
) -> SaveResult | Response:
    result = restore_revision(
        context.project(slug),
        kind,
        name,
        body.revision,
        base_revision=body.base_revision,
        author=body.author,
        message=body.message,
    )
    if not result.valid:
        return _invalid(result.message, result.issues)
    return result
