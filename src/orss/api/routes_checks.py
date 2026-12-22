"""Checks of a run before rendering, and files changed by hand."""

from fastapi import APIRouter, Request, Response
from starlette.concurrency import run_in_threadpool

from orss.api.context import ContextDep
from orss.api.errors import error_response
from orss.api.models import HandEditDiscard, HandEditTakeIn
from orss.api.routes_documents import Kind
from orss.services.errors_info import ServiceErrorInfo
from orss.services.geometry import RunCheck, RunReport, report_run
from orss.services.hand_edits import HandEdit, SetAside, describe_hand_edit, set_aside_hand_edit
from orss.services.projects import FileEdit, SaveResult, file_edits, take_in_edits

__all__ = ["router"]

router = APIRouter()

_FILE = "/projects/{slug}/documents/{kind}/{name}/file"


@router.get("/projects/{slug}/runs/{name}/check", operation_id="getRunCheck")
async def check(slug: str, name: str, request: Request, context: ContextDep) -> RunReport:
    """Summary and geometry checks of a saved run, at its current revisions."""

    def work() -> RunReport:
        return report_run(context.project(slug), name)[0]

    return await context.heavy.run(request, work)


@router.get(
    "/projects/{slug}/runs/{name}/plan.png",
    operation_id="getRunPlan",
    response_class=Response,
    responses={
        200: {"content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}},
        304: {"description": "The client's copy (If-None-Match) is current."},
    },
)
async def plan(slug: str, name: str, request: Request, context: ContextDep) -> Response:
    """The top-down plan of a saved run."""

    def checked() -> tuple[RunReport, RunCheck]:
        return report_run(context.project(slug), name)

    report, run = await context.heavy.run(request, checked)
    headers = {"ETag": f'"{report.key}"', "Cache-Control": "private, no-cache"}
    wanted = request.headers.get("if-none-match", "")
    if headers["ETag"] in (tag.strip().removeprefix("W/") for tag in wanted.split(",")):
        return Response(status_code=304, headers=headers)
    png = await run_in_threadpool(run.plan_png)
    return Response(png, media_type="image/png", headers=headers)


@router.get("/projects/{slug}/file-edits", operation_id="listFileEdits")
def edits(slug: str, context: ContextDep) -> list[FileEdit]:
    """Files under ``documents/`` that do not hold their document's current revision."""
    return list(file_edits(context.project(slug)))


@router.get(_FILE, operation_id="getFileEdit")
def edit(slug: str, kind: Kind, name: str, context: ContextDep) -> HandEdit:
    return describe_hand_edit(context.project(slug), kind, name)


@router.post(f"{_FILE}/take-in", operation_id="takeInFileEdit", response_model=SaveResult)
def take_in(
    slug: str, kind: Kind, name: str, body: HandEditTakeIn, context: ContextDep
) -> SaveResult | Response:
    result = take_in_edits(
        context.project(slug), kind, name, author=body.author, message=body.message
    )
    if not result.valid:
        info = ServiceErrorInfo(
            code="spec_validation",
            message=result.message[:2000],
            error_type="SpecValidationError",
            issues=result.issues[:100],
        )
        return error_response(422, info)
    return result


@router.post(f"{_FILE}/discard", operation_id="discardFileEdit")
def discard(
    slug: str, kind: Kind, name: str, body: HandEditDiscard, context: ContextDep
) -> SetAside:
    return set_aside_hand_edit(
        context.project(slug), kind, name, digest=body.digest, author=body.author
    )
