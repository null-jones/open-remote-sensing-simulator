"""``models.fetch``: getting published models as a job, so that it has progress and can be
cancelled.

A client names a project and one of its scenes, or model ids of the index: never an address or
a path. With a scene, the models it names and lacks are fetched and copied beside it.
"""

from __future__ import annotations

import contextlib
import errno
import os
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from orss._fsutil import try_lock
from orss.errors import (
    AssetLibraryError,
    DataBusyError,
    DataCancelledError,
    DataError,
    InvalidJobRequestError,
    JobCancelledError,
    UnknownModelError,
)
from orss.services.data import DataProgress
from orss.services.data_jobs import FETCH_LOCK, GET_DATA_OPERATION
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import CostEstimate, JobInput, JobStatus, OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.jobs.runner import JobRunner
from orss.services.projects import get_document

__all__ = [
    "MODELS_OPERATION",
    "ModelFetchParameters",
    "ModelFetchResult",
    "model_fetch_job",
    "register_models_operation",
    "running_model_fetch",
    "start_model_fetch",
]

MODELS_OPERATION = "models.fetch"
_REPORT_EVERY_S = 0.5

ModelId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]{1,64}$")]


class ModelFetchParameters(BaseModel):
    """Parameters of ``models.fetch``: either ``scene`` or ``models``."""

    model_config = ConfigDict(extra="forbid")

    scene: str | None = Field(
        default=None,
        max_length=64,
        description="A saved scene of the project: what it names and lacks is fetched.",
    )
    models: list[ModelId] = Field(
        default_factory=list, max_length=200, description="Or ids of published models."
    )
    fine: bool = Field(default=False, description="With ``models``: their finer level too.")

    @model_validator(mode="after")
    def _one(self) -> Self:
        if (self.scene is None) == (not self.models):
            raise ValueError("give either scene or models")
        return self


class ModelFetchResult(BaseModel):
    """The models downloaded, and how many files were put beside the scene."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fetched: tuple[str, ...]
    files_installed: int
    unknown_paths: tuple[str, ...] = ()
    """Mesh files of the scene that are not there and that no model ORSS knows has."""


@contextlib.contextmanager
def _only_job() -> Iterator[None]:
    """Be the only job that fetches models, also of those submitted as any other job."""
    from orss.services import models

    cache = models.models_cache()
    if cache is None:  # the fetch says so
        yield
        return
    cache.mkdir(parents=True, exist_ok=True)
    lock = try_lock(cache / ".job.lock")
    if lock is None:
        raise DataBusyError("models are being fetched already; wait for it or cancel it")
    try:
        yield
    finally:
        os.close(lock)


def admit_model_fetch(
    parameters: ModelFetchParameters, estimate: CostEstimate | None, root: str | None
) -> None:
    """Refuse at submit an id that the index does not have."""
    from orss.services import models

    index = models.shipped_index()
    for model_id in parameters.models:
        if index.get(model_id) is None:
            raise UnknownModelError(f"no published model {model_id!r}")


def model_fetch_job(parameters: ModelFetchParameters, context: JobContext) -> ModelFetchResult:
    """Fetch what the parameters name and, for a scene, copy it beside the scene."""
    from orss.services import models
    from orss.services.recipes import path_free

    last_at, last_name = 0.0, ""

    def report(progress: DataProgress) -> None:
        nonlocal last_at, last_name
        now = time.monotonic()
        done = progress.done_bytes / progress.total_bytes
        if progress.name == last_name and done < 1 and now - last_at < _REPORT_EVERY_S:
            return
        last_at, last_name = now, progress.name
        context.progress.report(
            min(done, 1.0),
            f"{progress.name}: {progress.done_bytes / 1e6:.1f} of "
            f"{progress.total_bytes / 1e6:.1f} MB",
        )

    installed: list[str] = []
    unknown: tuple[str, ...] = ()
    try:
        with _only_job():
            if parameters.scene is None:
                requests = dict.fromkeys(parameters.models, parameters.fine)
                fetched = models.fetch_models(
                    requests, progress=report, cancelled=context.cancel.is_cancelled
                )
            else:
                if context.output_dir is None:
                    raise InvalidJobRequestError("models.fetch of a scene needs a project")
                root = context.output_dir.parent.parent
                item = _pinned(context.inputs)
                library = models.library_with_published()
                requests = models.scene_requests(
                    root, item.name, library, revision=item.revision_id
                )
                fetched = models.fetch_models(
                    requests, progress=report, cancelled=context.cancel.is_cancelled
                )
                installed = models.install_into_scene(
                    root, item.name, library, revision=item.revision_id
                )
                unknown = models.scene_models(root, item.name, library).unknown_paths
    except DataCancelledError:
        raise JobCancelledError("cancellation was requested for this job") from None
    except (AssetLibraryError, DataError) as exc:  # the job's status is an answer to a client
        raise path_free(exc) from None
    except OSError as exc:  # beside the scene, where _write_failed did not see it
        full = exc.errno in (errno.ENOSPC, errno.EDQUOT)
        raise DataError(
            f"the models could not be written: {exc.strerror or type(exc).__name__}",
            reason="disk_full" if full else "other",
        ) from None
    return ModelFetchResult(fetched=fetched, files_installed=len(installed), unknown_paths=unknown)


def _pinned(inputs: Sequence[JobInput]) -> JobInput:
    for item in inputs:
        if item.kind == "scene":
            return item
    raise InvalidJobRequestError("submit with the scene pinned among the inputs")


_SPEC = OperationSpec(
    name=MODELS_OPERATION,
    function="orss.services.model_jobs:model_fetch_job",
    parameters="orss.services.model_jobs:ModelFetchParameters",
    result="orss.services.model_jobs:ModelFetchResult",
    description="Fetch published 3D models a scene needs.",
    admit="orss.services.model_jobs:admit_model_fetch",
)


def running_model_fetch(runner: JobRunner) -> JobStatus | None:
    """The fetch of models that is queued or running, if there is one."""
    listed = runner.list_jobs(states=["queued", "starting", "running"], limit=1000)
    return next(
        (j for j in listed.jobs if j.operation in (MODELS_OPERATION, GET_DATA_OPERATION)), None
    )


def start_model_fetch(
    runner: JobRunner,
    parameters: ModelFetchParameters,
    *,
    project: str | None = None,
    root: Path | None = None,
) -> JobStatus:
    """Submit ``models.fetch``, one at a time. A scene needs ``project`` (the slug) and its
    folder ``root``; its current revision is pinned.

    Raises:
        UnknownModelError: an id the index does not have.
        DataBusyError: a fetch of models is queued or running already.
        DocumentNotFoundError: and the other errors of the project store.
    """

    admit_model_fetch(parameters, None, None)
    inputs: list[JobInput] = []
    if parameters.scene is not None:
        if root is None or project is None:
            raise InvalidJobRequestError("a scene needs its project")
        head = get_document(root, "scene", parameters.scene).revision
        inputs = [JobInput(kind="scene", name=head.name, revision_id=head.revision_id)]
    with FETCH_LOCK:
        if running_model_fetch(runner) is not None:
            raise DataBusyError("models are being fetched already; wait for it or cancel it")
        return runner.submit(
            MODELS_OPERATION,
            parameters.model_dump(mode="json"),
            project=project if inputs else None,
            area="cache" if inputs else None,
            inputs=inputs,
            label="Get models",
        )


def register_models_operation(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer ``models.fetch`` in ``registry``; safe to call twice."""
    if MODELS_OPERATION not in registry.names():
        registry.register(_SPEC)
