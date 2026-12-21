"""Jobs, and the server-sent events that report their progress."""

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Header, Query, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from orss.api.context import Context, ContextDep
from orss.api.errors import ApiError
from orss.api.models import EstimateRequest, JobSubmit
from orss.errors import OrssError
from orss.services.errors_info import error_info
from orss.services.jobs import (
    CostEstimate,
    JobListing,
    JobLog,
    JobOutcome,
    JobStatus,
    OperationInfo,
)

__all__ = ["MAX_EVENT_STREAMS", "router"]

router = APIRouter()

MAX_EVENT_STREAMS = 64
_POLL_S = 0.25
_KEEPALIVE_S = 15.0


@router.get("/operations", operation_id="listOperations")
def operations(context: ContextDep) -> tuple[OperationInfo, ...]:
    return context.runner.operations()


@router.post("/jobs/estimate", operation_id="estimateJob")
def estimate(body: EstimateRequest, context: ContextDep) -> CostEstimate | None:
    return context.runner.estimate(body.operation, body.parameters)


@router.post("/projects/{slug}/jobs", operation_id="submitJob", status_code=202)
def submit(slug: str, body: JobSubmit, context: ContextDep) -> JobStatus:
    return context.runner.submit(
        body.operation,
        body.parameters,
        project=slug,
        area=body.area,
        inputs=[i.model_dump() for i in body.inputs],
        run_name=body.run_name,
        idempotency_key=body.idempotency_key,
        label=body.label,
        cancel_grace_s=body.cancel_grace_s,
    )


States = Annotated[list[str] | None, Query(alias="state")]


@router.get("/jobs", operation_id="listJobs")
def jobs(
    context: ContextDep, states: States = None, limit: int = 50, cursor: str | None = None
) -> JobListing:
    return context.runner.list_jobs(states=states, limit=limit, cursor=cursor)


@router.get("/projects/{slug}/jobs", operation_id="listProjectJobs")
def project_jobs(
    slug: str,
    context: ContextDep,
    states: States = None,
    limit: int = 50,
    cursor: str | None = None,
) -> JobListing:
    return context.runner.list_jobs(project=slug, states=states, limit=limit, cursor=cursor)


@router.get("/jobs/{job_id}", operation_id="getJob")
def job(job_id: str, context: ContextDep, log_lines: int = 20) -> JobStatus:
    return context.runner.status(job_id, log_lines=log_lines)


@router.get("/jobs/{job_id}/log", operation_id="getJobLog")
def log(job_id: str, context: ContextDep, offset: int = 0) -> JobLog:
    """The whole log in pieces: pass ``next_offset`` back until ``complete``."""
    return context.runner.read_log(job_id, offset)


@router.get("/jobs/{job_id}/result", operation_id="getJobResult")
def result(job_id: str, context: ContextDep) -> JobOutcome:
    return context.runner.result(job_id)


@router.post("/jobs/{job_id}/cancel", operation_id="cancelJob")
def cancel(job_id: str, context: ContextDep) -> JobStatus:
    return context.runner.cancel(job_id)


@router.delete("/jobs/{job_id}", operation_id="deleteJob", status_code=204)
def delete(job_id: str, context: ContextDep) -> Response:
    context.runner.delete(job_id)
    return Response(status_code=204)


def _event(name: str, data: str, event_id: int | None = None) -> str:
    head = "" if event_id is None else f"id: {event_id}\n"
    return f"{head}event: {name}\ndata: {data}\n\n"


async def _events(
    context: Context, job_id: str, first: JobStatus, last_id: str | None
) -> AsyncIterator[str]:
    context.event_streams += 1
    try:
        yield "retry: 1000\n\n"
        status = first
        sent = last_id
        quiet_since = time.monotonic()
        while True:
            if str(status.change_counter) != sent:
                sent = str(status.change_counter)
                quiet_since = time.monotonic()
                yield _event("status", status.model_dump_json(), status.change_counter)
            elif time.monotonic() - quiet_since >= _KEEPALIVE_S:
                quiet_since = time.monotonic()
                yield ": keep-alive\n\n"
            if status.is_terminal or context.closing:
                return  # EventSource reconnects if the job has not ended
            await asyncio.sleep(_POLL_S)
            try:
                status = await run_in_threadpool(context.runner.status, job_id)
            except OrssError as exc:  # deleted or damaged while streaming
                yield _event("problem", error_info(exc).model_dump_json())
                return
    finally:
        context.event_streams -= 1


_EVENT_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "`status` events whose data is a JobStatus and whose id is its "
        "change_counter; a `problem` event (ServiceErrorInfo) ends the stream.",
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    },
    204: {"description": "The job has ended and the client has its last status: stop."},
}


@router.get(
    "/jobs/{job_id}/events",
    operation_id="streamJobEvents",
    response_class=StreamingResponse,
    responses=_EVENT_RESPONSES,
)
async def events(
    job_id: str,
    context: ContextDep,
    last_event_id: Annotated[str | None, Header()] = None,
) -> Response:
    first = await run_in_threadpool(context.runner.status, job_id)
    if first.is_terminal and last_event_id == str(first.change_counter):
        return Response(status_code=204)  # tells EventSource not to reconnect
    if context.event_streams >= MAX_EVENT_STREAMS:
        raise ApiError(503, "too_many_streams", "Too many open event streams; close some.")
    return StreamingResponse(
        _events(context, job_id, first, last_event_id), media_type="text/event-stream"
    )
