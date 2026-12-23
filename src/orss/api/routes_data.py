"""The data ORSS uses: what is there and fetching it.

Progress and cancelling are those of any job (``/jobs/{job_id}``, ``/events``, ``/cancel``).
Requests name data sets of the catalogue only; nothing is built here.
"""

from dataclasses import asdict

from fastapi import APIRouter

from orss.api.context import ContextDep
from orss.api.models import DataItem, DataListing, FetchData
from orss.services.data_jobs import running_fetch, start_fetch
from orss.services.data_setup import data_overview
from orss.services.jobs import JobStatus

__all__ = ["router"]

router = APIRouter()


@router.get("/data", operation_id="listData")
def listing(context: ContextDep) -> DataListing:
    found = data_overview()
    items = tuple(
        DataItem.model_validate(
            {k: v for k, v in asdict(s).items() if k not in ("path", "in_use", "files")}
            | {"files": s.files}
        )
        for s in found.items
    )
    return DataListing(
        items=items,
        total_bytes=found.total_bytes,
        job=running_fetch(context.runner),
    )


@router.post("/data/fetch", operation_id="fetchData", status_code=202)
def fetch(body: FetchData, context: ContextDep) -> JobStatus:
    return start_fetch(context.runner, body.names)
