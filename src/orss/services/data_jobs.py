"""``data.fetch``: getting data as a job, so that it has progress and can be cancelled.

The parameters are names of the catalogue only: no address and no path comes from a client, and
the HITRAN key is not a parameter (a job's parameters are stored).
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from orss.errors import (
    DataBusyError,
    DataCancelledError,
    DataError,
    DataFailReason,
    JobCancelledError,
)
from orss.services.data import data_root
from orss.services.data_setup import SetupProgress, fetch_data, plan_setup
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import JobStatus, OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.jobs.runner import JobRunner

__all__ = [
    "DATA_OPERATION",
    "FETCH_LOCK",
    "GET_DATA_OPERATION",
    "FetchParameters",
    "FetchResult",
    "FetchedItem",
    "fetch_job",
    "register_data_operation",
    "running_fetch",
    "start_fetch",
]

DATA_OPERATION = "data.fetch"
#: ``dataset.get_data`` fetches data and models, so it counts as both
GET_DATA_OPERATION = "dataset.get_data"
_REPORT_EVERY_S = 0.5

Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]{1,40}$")]


class FetchParameters(BaseModel):
    """Parameters of ``data.fetch``."""

    model_config = ConfigDict(extra="forbid")

    names: list[Name] = Field(
        default_factory=list,
        max_length=16,
        description="Data sets of the catalogue; empty: everything that is missing.",
    )


class FetchedItem(BaseModel):
    """What became of one data set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    title: str
    outcome: Literal["fetched", "present", "failed"]
    detail: str
    reason: DataFailReason | None = Field(
        description="Why it failed; null unless it did. A cancelled fetch has no items."
    )


class FetchResult(BaseModel):
    """``complete`` is false if something failed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    items: tuple[FetchedItem, ...]
    complete: bool


def _without_paths(text: str) -> str:
    """``text`` for a client, which is given no local path."""
    found: list[str] = []
    with contextlib.suppress(DataError):
        folder = data_root(None)
        found = [str(folder.resolve()), str(folder)]
    for path, name in (*((p, "<data folder>") for p in found), (str(Path.home()), "~")):
        text = text.replace(path, name)
    return text


def fetch_job(parameters: FetchParameters, context: JobContext) -> FetchResult:
    """Run :func:`~orss.services.data_setup.fetch_data` for the job."""
    last_at, last_name = 0.0, ""

    def report(progress: SetupProgress) -> None:
        nonlocal last_at, last_name
        now = time.monotonic()
        if progress.name == last_name and progress.fraction < 1 and now - last_at < _REPORT_EVERY_S:
            return
        last_at, last_name = now, progress.name
        context.progress.report(min(progress.fraction, 1.0), progress.text[:200])

    try:
        done = fetch_data(parameters.names, progress=report, cancelled=context.cancel.is_cancelled)
    except DataCancelledError:
        raise JobCancelledError("cancellation was requested for this job") from None
    items = tuple(
        FetchedItem(
            name=i.name,
            title=i.title,
            outcome=i.outcome,
            detail=_without_paths(i.detail)[:1000],
            reason=i.reason,
        )
        for i in done.items
    )
    return FetchResult(items=items, complete=done.ok)


_SPEC = OperationSpec(
    name=DATA_OPERATION,
    function="orss.services.data_jobs:fetch_job",
    parameters="orss.services.data_jobs:FetchParameters",
    result="orss.services.data_jobs:FetchResult",
    description="Fetch and build the data ORSS uses (spectra, measured sun, gas table).",
)


#: held from looking for a running fetch to submitting one, for every kind of fetch
FETCH_LOCK = threading.Lock()


def running_fetch(runner: JobRunner) -> JobStatus | None:
    """The fetch that is queued or running, if there is one."""
    return first_unfinished(runner, (DATA_OPERATION, GET_DATA_OPERATION))


def first_unfinished(runner: JobRunner, operations: Sequence[str]) -> JobStatus | None:
    """The newest queued or running job of one of ``operations``, looked for in every page."""
    cursor = None
    while True:
        page = runner.list_jobs(states=["queued", "starting", "running"], limit=1000, cursor=cursor)
        found = next((j for j in page.jobs if j.operation in operations), None)
        cursor = page.next_cursor
        if found is not None or cursor is None:
            return found


def start_fetch(runner: JobRunner, names: Sequence[str]) -> JobStatus:
    """Submit ``data.fetch``. One at a time.

    Raises:
        UnknownDataError: a name the catalogue does not have.
        DataBusyError: a fetch is queued or running already.
    """
    plan_setup(names)  # an unknown name is refused now, not by a job
    with FETCH_LOCK:
        if running_fetch(runner) is not None:
            raise DataBusyError("data is being fetched already; wait for it or cancel it")
        return runner.submit(DATA_OPERATION, {"names": list(names)}, label="Get data")


def register_data_operation(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer ``data.fetch`` in ``registry``; safe to call twice."""
    if DATA_OPERATION not in registry.names():
        registry.register(_SPEC)
