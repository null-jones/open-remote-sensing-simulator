"""Datasets: the plan of a dataset document, and what a ``dataset.build`` job made.

A build is submitted, watched and cancelled with the job routes.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from orss.api.conditional import unchanged
from orss.api.context import ContextDep
from orss.services.dataset_data import fetch_dataset_data
from orss.services.dataset_forecast import kind_needs
from orss.services.dataset_jobs import (
    DatasetCheck,
    DatasetObjects,
    DatasetReport,
    ProjectDatasetPlan,
    check_job_dataset,
    chip_picture_png,
    contact_sheet_png,
    count_dataset_objects,
    dataset_report,
    plan_project_dataset,
    resume_dataset,
)
from orss.services.dataset_kinds import DatasetKind, Need, Quality, dataset_kinds
from orss.services.dataset_sets import (
    DatasetList,
    DatasetSummary,
    DeletedDataset,
    create_dataset,
    delete_dataset,
    list_datasets,
)
from orss.services.dataset_view import (
    ChipDetail,
    ChipPage,
    chip_detail,
    chip_etag,
    chip_page,
    chip_picture,
    open_view,
)
from orss.services.jobs import JobStatus

__all__ = ["router"]

router = APIRouter()

_PNG: dict[int | str, dict[str, Any]] = {
    200: {"content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}}
}


class ResumeDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    made_only: StrictBool = False


class NewDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str | None = Field(default=None, max_length=64, description="Start from this kind.")
    copy_of: str | None = Field(default=None, max_length=64, description="Or copy this set.")
    name: str | None = Field(default=None, max_length=64, description="Else a free one.")
    quality: Quality | None = Field(
        default=None,
        description="Samples of a set of this kind; without it, a document's default.",
    )


def _png(data: bytes) -> Response:
    return Response(data, media_type="image/png", headers={"Cache-Control": "private, no-cache"})


@router.get("/dataset-kinds", operation_id="listDatasetKinds")
def kinds() -> tuple[DatasetKind, ...]:
    """The scenes a set can be made of, and what can be chosen for each."""
    return dataset_kinds()


@router.get("/dataset-kinds/{kind}/needs", operation_id="listDatasetKindNeeds")
def needs(kind: str) -> tuple[Need, ...]:
    """What a new set of this kind lacks: what getting its data would download."""
    return kind_needs(kind)


@router.get("/projects/{slug}/datasets", operation_id="listDatasets")
def datasets(slug: str, context: ContextDep) -> DatasetList:
    return list_datasets(context.runner, str(context.project(slug)), slug)


@router.post("/projects/{slug}/datasets", operation_id="createDataset", status_code=201)
def create(slug: str, body: NewDataset, context: ContextDep) -> DatasetSummary:
    """A new set from a kind, or a copy of one; the service picks a free name and seed."""
    return create_dataset(
        context.runner,
        str(context.project(slug)),
        slug,
        kind=body.kind,
        copy_of=body.copy_of,
        name=body.name,
        quality=body.quality,
    )


@router.delete("/projects/{slug}/datasets/{name}", operation_id="deleteDataset")
def delete(slug: str, name: str, context: ContextDep) -> DeletedDataset:
    return delete_dataset(context.runner, str(context.project(slug)), slug, name)


@router.get("/projects/{slug}/datasets/{name}/plan", operation_id="planDataset")
def plan(slug: str, name: str, context: ContextDep) -> ProjectDatasetPlan:
    """What a build of the dataset would make, its time, its disk and what it lacks; nothing is
    rendered."""
    root = str(context.project(slug))
    return plan_project_dataset(root, name, context.runner, slug)


@router.get("/projects/{slug}/datasets/{name}/objects", operation_id="countDatasetObjects")
def objects(slug: str, name: str, context: ContextDep) -> DatasetObjects:
    """The objects and images per class the set is expected to have; takes some seconds."""
    return count_dataset_objects(str(context.project(slug)), name)


@router.post(
    "/projects/{slug}/datasets/{name}/get-data",
    operation_id="fetchDatasetData",
    status_code=202,
)
def get_data(slug: str, name: str, context: ContextDep) -> JobStatus:
    """Get all the plan says is missing, as one job."""
    return fetch_dataset_data(context.runner, str(context.project(slug)), name)


@router.get("/jobs/{job_id}/dataset", operation_id="getDatasetReport")
def report(job_id: str, context: ContextDep, cursor: str | None = None) -> DatasetReport:
    """Complete or not, for release or not and why, the next step, then the numbers."""
    return dataset_report(context.runner, job_id, cursor)


@router.get("/jobs/{job_id}/dataset/check", operation_id="checkDataset")
async def check(job_id: str, request: Request, context: ContextDep) -> DatasetCheck:
    """Read every file of a finished set again and say whether it is complete and fit to
    release."""

    def work() -> DatasetCheck:
        return check_job_dataset(context.runner, job_id)

    return await context.heavy.run(request, work)


@router.get("/jobs/{job_id}/dataset/chips", operation_id="listDatasetChips")
def chips(
    job_id: str,
    context: ContextDep,
    cursor: str | None = None,
    split: str | None = None,
    class_id: Annotated[str | None, Query(alias="class")] = None,
    state: str | None = None,
    after: str | None = None,
    limit: int = 50,
) -> ChipPage:
    """The images made so far (and those that failed), in every state of the build. ``after``
    gives those of higher numbers, which is what is new."""
    return chip_page(
        open_view(context.runner, job_id),
        cursor=cursor,
        split=split,
        class_id=class_id,
        state=state,
        after=after,
        limit=limit,
    )


@router.get("/jobs/{job_id}/dataset/chips/{chip}", operation_id="getDatasetChip")
def chip(job_id: str, chip: str, context: ContextDep) -> ChipDetail:
    """One image: what was drawn for it, its objects, noise and files."""
    return chip_detail(open_view(context.runner, job_id), job_id, chip)


@router.get(
    "/jobs/{job_id}/dataset/chips/{chip}/picture.png",
    operation_id="getDatasetChipPicture",
    response_class=Response,
    responses={**_PNG, 304: {"description": "The client's copy (If-None-Match) is current."}},
)
def picture(
    job_id: str,
    chip: str,
    request: Request,
    context: ContextDep,
    layer: str = "none",
    size: int = 128,
) -> Response:
    """One image as a PNG of ``size`` pixels, showing ``layer`` (none, objects, classes,
    materials or shadow)."""
    view = open_view(context.runner, job_id)
    etag = chip_etag(view, job_id, chip, layer, size)
    headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
    if unchanged(request, etag):
        return Response(status_code=304, headers=headers)
    png = chip_picture(view, job_id, chip, layer, size)
    return Response(png, media_type="image/png", headers=headers)


@router.post("/jobs/{job_id}/dataset/resume", operation_id="resumeDataset", status_code=202)
def resume(job_id: str, context: ContextDep, body: ResumeDataset | None = None) -> JobStatus:
    """A new job that renders only what the build has not made, on the document revision it
    was given; with ``made_only``, none: the set of the images made so far."""
    return resume_dataset(context.runner, job_id, made_only=bool(body and body.made_only))


@router.get(
    "/jobs/{job_id}/dataset/contact-sheet.png",
    operation_id="getDatasetContactSheet",
    response_class=Response,
    responses=_PNG,
)
def contact_sheet(job_id: str, context: ContextDep) -> Response:
    return _png(contact_sheet_png(context.runner, job_id))


@router.get(
    "/jobs/{job_id}/dataset/chips/{chip}/overlay.png",
    operation_id="getDatasetChipImage",
    response_class=Response,
    responses=_PNG,
)
def chip_image(job_id: str, chip: str, context: ContextDep) -> Response:
    return _png(chip_picture_png(context.runner, job_id, chip))
