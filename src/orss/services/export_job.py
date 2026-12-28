"""``product.export``: an export as a job, so that a large one has progress and can be stopped.

:func:`begin_export` is what the interfaces call: a small export is written at once, one that
may take more than a couple of seconds (:data:`~orss.services.export.JOB_BYTES`) as a job
whose result is the :class:`~orss.services.export.ExportResult`.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from orss.errors import InvalidJobRequestError
from orss.services import export
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.jobs.runner import JobRunner

__all__ = [
    "EXPORT_OPERATION",
    "ExportParameters",
    "ExportStarted",
    "begin_export",
    "export_job",
    "register_export_operation",
]

EXPORT_OPERATION = "product.export"


class ExportParameters(BaseModel):
    """Parameters of ``product.export``."""

    model_config = ConfigDict(extra="forbid")

    product_id: str
    request: export.ExportRequest


class ExportStarted(BaseModel):
    """The export that was written, or the job that is writing it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    result: export.ExportResult | None = None
    job_id: str | None = None


def export_job(parameters: ExportParameters, context: JobContext) -> export.ExportResult:
    """Run :func:`~orss.services.export.export_product` for the job."""
    output = context.output_dir
    if output is None:
        raise InvalidJobRequestError("product.export needs a project")
    last = -1

    def report(fraction: float) -> None:
        nonlocal last
        if (percent := int(fraction * 100)) > last:
            last = percent
            context.progress.report(fraction, "writing")

    return export.export_product(
        output.parent.parent,  # <project>/outputs/<job>
        parameters.product_id,
        parameters.request,
        progress=report,
        check=context.cancel.raise_if_cancelled,
    )


def begin_export(
    runner: JobRunner,
    project: str,
    root: Path,
    product_id: str,
    request: export.ExportRequest,
) -> ExportStarted:
    """Export a small product now; start a job for a larger one.

    Raises:
        As :func:`~orss.services.export.export_product`, and the job runner's errors.
    """
    size = export.export_size(export.export_options(root, product_id), request)
    if size <= export.JOB_BYTES:
        return ExportStarted(result=export.export_product(root, product_id, request))
    status = runner.submit(
        EXPORT_OPERATION,
        ExportParameters(product_id=product_id, request=request),
        project=project,
        label="Export",
    )
    return ExportStarted(job_id=status.job_id)


_SPEC = OperationSpec(
    name=EXPORT_OPERATION,
    function="orss.services.export_job:export_job",
    parameters="orss.services.export_job:ExportParameters",
    result="orss.services.export:ExportResult",
    description="Write a run's product as GeoTIFF or ENVI files.",
)


def register_export_operation(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer ``product.export`` in ``registry``; safe to call twice."""
    if EXPORT_OPERATION not in registry.names():
        registry.register(_SPEC)
