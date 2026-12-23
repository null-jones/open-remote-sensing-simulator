"""Datasets: the plan of a dataset document, and what a ``dataset.build`` job made.

A build is submitted, watched and cancelled with the job routes.
"""

from typing import Any

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict, Field

from orss.api.context import ContextDep
from orss.services.dataset_kinds import DatasetKind, dataset_kinds
from orss.services.dataset_sets import (
    DatasetList,
    DatasetSummary,
    DeletedDataset,
    create_dataset,
    delete_dataset,
    list_datasets,
)
from orss.services.dataset_jobs import (
    DatasetReport,
    ProjectDatasetPlan,
    chip_picture_png,
    contact_sheet_png,
    dataset_report,
    plan_project_dataset,
)

__all__ = ["router"]

router = APIRouter()

_PNG: dict[int | str, dict[str, Any]] = {
    200: {"content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}}
}


class ChipPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    chip_ids: tuple[str, ...]
    next_cursor: str | None


class NewDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str | None = Field(default=None, max_length=64, description="Start from this kind.")
    copy_of: str | None = Field(default=None, max_length=64, description="Or copy this set.")
    name: str | None = Field(default=None, max_length=64, description="Else a free one.")


def _png(data: bytes) -> Response:
    return Response(data, media_type="image/png", headers={"Cache-Control": "private, no-cache"})


@router.get("/dataset-kinds", operation_id="listDatasetKinds")
def kinds() -> tuple[DatasetKind, ...]:
    """The scenes a set can be made of, and what can be chosen for each."""
    return dataset_kinds()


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
    )


@router.delete("/projects/{slug}/datasets/{name}", operation_id="deleteDataset")
def delete(slug: str, name: str, context: ContextDep) -> DeletedDataset:
    return delete_dataset(context.runner, str(context.project(slug)), slug, name)


@router.get("/projects/{slug}/datasets/{name}/plan", operation_id="planDataset")
def plan(slug: str, name: str, context: ContextDep) -> ProjectDatasetPlan:
    """What a build of the dataset would make, its time and its disk; nothing is rendered."""
    return plan_project_dataset(str(context.project(slug)), name)


@router.get("/jobs/{job_id}/dataset", operation_id="getDatasetReport")
def report(job_id: str, context: ContextDep, cursor: str | None = None) -> DatasetReport:
    """Complete or not, for release or not and why, the next step, then the numbers."""
    return dataset_report(context.runner, job_id, cursor)


@router.get("/jobs/{job_id}/dataset/chips", operation_id="listDatasetChips")
def chips(job_id: str, context: ContextDep, cursor: str | None = None) -> ChipPage:
    found = dataset_report(context.runner, job_id, cursor)
    return ChipPage(chip_ids=found.chip_ids, next_cursor=found.next_cursor)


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
