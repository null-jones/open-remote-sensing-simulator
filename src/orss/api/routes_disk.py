"""What the workspace takes on disk, and removing one of the things listed."""

from typing import Literal

from fastapi import APIRouter

from orss.api.context import ContextDep
from orss.services.disk_use import DiskUse, FreedDisk, delete_disk_item, disk_use

__all__ = ["router"]

router = APIRouter()


@router.get("/disk-use", operation_id="getDiskUse")
def listed(context: ContextDep) -> DiskUse:
    """The runs, exports and data sets of the workspace with their sizes, largest first."""
    return disk_use(context.workspace, context.runner)


@router.delete("/projects/{slug}/disk-use/{kind}/{name}", operation_id="deleteDiskItem")
def delete(
    slug: str, kind: Literal["run", "export", "dataset", "cache"], name: str, context: ContextDep
) -> FreedDisk:
    return delete_disk_item(context.workspace, context.runner, slug, kind, name)
