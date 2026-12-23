"""``dataset.get_data``: everything a set's plan says is missing, as one job: the data of the
catalogue and the published models its scenes name (WP-2.4g3). It runs on the services of
``data.fetch`` and ``models.fetch``, and takes names and ids only."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from orss.errors import DataBusyError, InvalidJobRequestError
from orss.services.data_jobs import (
    FetchedItem,
    FetchParameters,
    fetch_job,
    running_fetch,
)
from orss.services.dataset_forecast import data_needs
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import JobStatus, OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.jobs.runner import JobRunner
from orss.services.model_jobs import ModelFetchParameters, model_fetch_job, running_model_fetch
from orss.services.projects import get_document

__all__ = [
    "GET_DATA_OPERATION",
    "GetDataParameters",
    "GetDataResult",
    "fetch_dataset_data",
    "get_data_job",
    "register_get_data_operation",
]

GET_DATA_OPERATION = "dataset.get_data"

Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]{1,40}$")]
ModelId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]{1,64}$")]


class GetDataParameters(BaseModel):
    """Parameters of ``dataset.get_data``: names of the data catalogue and ids of models."""

    model_config = ConfigDict(extra="forbid")

    data: list[Name] = Field(default_factory=list, max_length=16)
    models: list[ModelId] = Field(default_factory=list, max_length=200)
    fine: list[ModelId] = Field(
        default_factory=list, max_length=200, description="Models whose finer level too."
    )


class GetDataResult(BaseModel):
    """``complete`` is false if something failed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    items: tuple[FetchedItem, ...]
    models: tuple[str, ...]
    complete: bool


def get_data_job(parameters: GetDataParameters, context: JobContext) -> GetDataResult:
    """Fetch the data, then the models."""
    items: tuple[FetchedItem, ...] = ()
    complete = True
    if parameters.data:
        done = fetch_job(FetchParameters(names=parameters.data), context)
        items, complete = done.items, done.complete
    fetched: tuple[str, ...] = ()
    for fine, ids in (
        (True, [i for i in parameters.models if i in parameters.fine]),
        (False, [i for i in parameters.models if i not in parameters.fine]),
    ):
        if ids:
            got = model_fetch_job(ModelFetchParameters(models=ids, fine=fine), context)
            fetched += got.fetched
    return GetDataResult(items=items, models=fetched, complete=complete)


_SPEC = OperationSpec(
    name=GET_DATA_OPERATION,
    function="orss.services.dataset_data:get_data_job",
    parameters="orss.services.dataset_data:GetDataParameters",
    result="orss.services.dataset_data:GetDataResult",
    description="Get the data and the published 3D models a dataset lacks.",
    one_at_a_time=True,
)


def register_get_data_operation(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer ``dataset.get_data`` in ``registry``; safe to call twice."""
    if GET_DATA_OPERATION not in registry.names():
        registry.register(_SPEC)


def fetch_dataset_data(runner: JobRunner, root: str, name: str) -> JobStatus:
    """Get what the current revision of dataset ``name`` lacks, as one job.

    Raises:
        InvalidJobRequestError: nothing is missing.
        DataBusyError: data or models are being fetched already.
    """
    from orss.services.datasets import load_dataset
    from orss.services.models import dataset_requests
    from orss.services.recipes import asset_library

    spec = load_dataset(get_document(root, "dataset", name).text)
    data = [catalogue_name for _, catalogue_name in data_needs()]
    requests = dataset_requests(spec, asset_library(None))
    if not data and not requests:
        raise InvalidJobRequestError("nothing is missing: the set can be built")
    listed = runner.list_jobs(states=["queued", "starting", "running"], limit=1000).jobs
    if (
        running_fetch(runner) is not None
        or running_model_fetch(runner) is not None
        or any(j.operation == GET_DATA_OPERATION for j in listed)
    ):
        raise DataBusyError("data is being fetched already; wait for it or cancel it")
    return runner.submit(
        GET_DATA_OPERATION,
        {
            "data": data,
            "models": sorted(requests),
            "fine": sorted(i for i, fine in requests.items() if fine),
        },
        label="Get data",
    )
