"""The operation process: runs one job's function and records how it ended.

``python -P -m orss.services.jobs._child <jobs_dir> <job_id>``

Started by the supervisor. It imports the operation from the import paths stored in
``job.json``, validates the parameters again, runs the function, validates the result and
writes ``outcome.json``. A process that dies before writing it (killed, ``os._exit``) leaves no
outcome, and the supervisor records the crash from its exit status.
"""

import time
import traceback
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, ValidationError

from orss.errors import JobCancelledError, JobError, OrssError
from orss.services.jobs._files import write_atomic
from orss.services.jobs._layout import OutcomeFile
from orss.services.jobs._store import JobStore
from orss.services.jobs.context import CancellationToken, JobContext, ProgressReporter
from orss.services.jobs.models import FieldIssue, JobErrorInfo, error_info
from orss.services.jobs.registry import resolve_spec

__all__ = ["run_job"]

_TRACEBACK_CHARS = 4000


def _failure(exc: BaseException) -> JobErrorInfo:
    if isinstance(exc, JobError):
        return error_info(exc)
    issues: tuple[FieldIssue, ...] = ()
    if isinstance(exc, ValidationError):
        issues = tuple(
            FieldIssue(path=".".join(str(p) for p in e["loc"]) or "(result)", message=e["msg"])
            for e in exc.errors()
        )
    return JobErrorInfo(
        code="operation_failed",
        message=f"{type(exc).__name__}: {exc}",
        field_errors=issues,
        exception_type=type(exc).__name__,
        detail="".join(traceback.format_exception(exc))[-_TRACEBACK_CHARS:],
    )


def _prepare_output_dir(output_dir: str | None, project_root: str | None) -> Path | None:
    """Create the output directory; with a project root, refuse one that resolves outside it."""
    if output_dir is None:
        return None
    path = Path(output_dir)
    if project_root is not None:
        root = Path(project_root).resolve()
        if not path.resolve().is_relative_to(root):
            raise OrssError(
                f"output directory {output_dir!r} resolves outside the project {str(root)!r} "
                "(a symlink?); outputs must stay inside the project"
            )
    path.mkdir(parents=True, exist_ok=True)
    if project_root is not None and not path.resolve().is_relative_to(Path(project_root).resolve()):
        raise OrssError(f"output directory {output_dir!r} resolves outside the project")
    return path


def run_job(jobs_dir: str, job_id: str) -> int:
    """Run job ``job_id`` and write its ``outcome.json``; returns the process exit status
    (0 whenever an outcome was written, including a failed or cancelled one)."""
    store = JobStore(jobs_dir)
    paths = store.paths(job_id)
    record = store.read_record(job_id)
    reporter = ProgressReporter(paths.progress, paths.log)
    kind: Literal["succeeded", "failed", "cancelled"]
    result: dict[str, JsonValue] | None = None
    error: JobErrorInfo | None = None
    try:
        operation = resolve_spec(record.operation)
        parameters = operation.parameters_model.model_validate(record.parameters)
        output_dir = _prepare_output_dir(record.output_dir, record.project_root)
        context = JobContext(
            job_id=job_id,
            output_dir=output_dir,
            progress=reporter,
            cancel=CancellationToken(paths.cancel_marker),
        )
        returned = operation.function(parameters, context)
        validated = operation.result_model.model_validate(returned)
        result = validated.model_dump(mode="json")
        kind = "succeeded"
    except JobCancelledError:
        kind = "cancelled"
    except Exception as exc:
        kind = "failed"
        error = _failure(exc)
    outcome = OutcomeFile(kind=kind, result=result, error=error, finished_at=time.time())
    write_atomic(paths.outcome, outcome.model_dump_json())
    return 0


def main(argv: list[str]) -> int:
    """Entry point: ``<jobs_dir> <job_id>``."""
    jobs_dir, job_id = argv
    return run_job(jobs_dir, job_id)


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
