"""The operation process: runs one job's function and records how it ended.

``python -P -m orss.services.jobs._child <jobs_dir> <job_id>``

Started by the supervisor. It imports the operation from the import paths stored in
``job.json``, validates the parameters again, prepares the output directory, runs the function,
validates the result and writes ``outcome.json``. A process that dies before writing it (killed,
``os._exit``) leaves no outcome, and the supervisor records the crash from its exit status.
"""

import contextlib
import os
import traceback
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, ValidationError

from orss.errors import JobCancelledError, JobError, UnsafeJobOutputError
from orss.services.jobs._files import write_atomic
from orss.services.jobs._layout import MAX_OUTCOME_BYTES, JobRecord, OutcomeFile
from orss.services.jobs._safedir import check_free_output_dir, directory_is_empty, open_chain
from orss.services.jobs._store import JobStore
from orss.services.jobs._text import find_nonfinite
from orss.services.jobs.context import CancellationToken, JobContext, ProgressReporter
from orss.services.jobs.models import FieldIssue, JobErrorInfo, error_info, utc_now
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


def prepare_output_dir(record: JobRecord, jobs_root: Path) -> tuple[Path | None, int | None]:
    """Create the output directory and return it with an open descriptor.

    For a job in a project the location is computed again with ``resolve_in_project`` (so a
    symbolic link planted since submit is refused) and must equal the recorded one; the
    directories are then opened one component at a time with ``O_NOFOLLOW`` and the new
    directory must be empty. For a free ``output_dir`` the protected-path rules are applied
    again. Returns ``(None, None)`` for a job without output directory.

    Raises:
        UnsafeJobOutputError: the location is unsafe or the directory is not empty.
    """
    if record.output_dir is None:
        return None, None
    path = Path(record.output_dir)
    if record.project_root is not None and record.area is not None:
        from orss.services.projects import resolve_in_project

        expected = resolve_in_project(record.project_root, record.area, record.job_id)
        if str(expected) != record.output_dir:
            raise UnsafeJobOutputError(
                f"output directory {record.output_dir!r} does not match the project layout "
                f"{str(expected)!r}"
            )
    else:
        check_free_output_dir(path, jobs_root, check_empty=False)
    fd = open_chain(path, create=True)
    try:
        if not directory_is_empty(fd):
            raise UnsafeJobOutputError(
                f"output directory {record.output_dir!r} is not empty; a job needs a directory "
                "of its own"
            )
    except BaseException:
        os.close(fd)
        raise
    return path, fd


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
    fd: int | None = None
    try:
        operation = resolve_spec(record.operation)
        parameters = operation.parameters_model.model_validate(record.parameters)
        output_dir, fd = prepare_output_dir(record, store.root)
        context = JobContext(
            job_id=job_id,
            output_dir=output_dir,
            progress=reporter,
            cancel=CancellationToken(paths.cancel_marker),
            inputs=record.inputs,
            output_dir_fd=fd,
        )
        returned = operation.function(parameters, context)
        validated = operation.result_model.model_validate(returned)
        bad = find_nonfinite(validated.model_dump())
        if bad is not None:
            raise ValueError(
                f"the result contains a NaN or infinite number at {bad!r}; JSON cannot carry "
                "it. Return a finite number or null"
            )
        result = validated.model_dump(mode="json")
        kind = "succeeded"
    except JobCancelledError:
        kind = "cancelled"
    except Exception as exc:
        kind = "failed"
        error = _failure(exc)
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
    outcome = OutcomeFile(kind=kind, result=result, error=error, finished_utc=utc_now())
    text = outcome.model_dump_json()
    if len(text.encode("utf-8")) > MAX_OUTCOME_BYTES:
        outcome = OutcomeFile(
            kind="failed",
            finished_utc=utc_now(),
            error=JobErrorInfo(
                code="outcome_too_large",
                message=(
                    f"the operation's result is {len(text.encode('utf-8'))} bytes of JSON, over "
                    f"the limit of {MAX_OUTCOME_BYTES}; write large data to files in the output "
                    "directory and return their paths"
                ),
            ),
        )
        text = outcome.model_dump_json()
    write_atomic(paths.outcome, text)
    return 0


def main(argv: list[str]) -> int:
    """Entry point: ``<jobs_dir> <job_id>``."""
    jobs_dir, job_id = argv
    return run_job(jobs_dir, job_id)


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
