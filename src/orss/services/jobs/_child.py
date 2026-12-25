"""The operation process: runs one job's function and records how it ended.

``python -P -m orss.services.jobs._child <jobs_dir> <job_id>``

Started by the supervisor. It imports the operation from the import paths stored in
``job.json``, validates the parameters again, prepares the output directory, runs the function,
validates the result and writes ``outcome.json``. A process that dies before writing it (killed,
``os._exit``) leaves no outcome, and the supervisor records the crash from its exit status.
"""

import contextlib
import errno
import os
import sys
import traceback
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, ValidationError

from orss import _os
from orss.errors import (
    DataError,
    DiskSpaceError,
    JobCancelledError,
    JobError,
    SpecError,
    UnsafeJobOutputError,
)
from orss.services.jobs._files import write_text
from orss.services.jobs._layout import MAX_OUTCOME_BYTES, JobRecord, OutcomeFile
from orss.services.jobs._project import current_project_id
from orss.services.jobs._safedir import check_free_output_dir, directory_is_empty, open_chain
from orss.services.jobs._store import JobStore
from orss.services.jobs._text import find_nonfinite
from orss.services.jobs.context import CancellationToken, JobContext, ProgressReporter
from orss.services.jobs.models import FieldIssue, JobErrorInfo, _error_info, utc_now
from orss.services.jobs.registry import resolve_spec

__all__ = ["run_job"]

_TRACEBACK_CHARS = 4000
_MAX_ISSUES = 20


def _disk_full(exc: BaseException | None) -> bool:
    """Whether the failure, or what caused it, is a disk (or quota) with no room left."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def _failure(exc: BaseException) -> JobErrorInfo:
    if isinstance(exc, JobError):
        return _error_info(exc)
    issues: tuple[FieldIssue, ...] = ()
    if isinstance(exc, ValidationError):
        issues = tuple(
            FieldIssue(path=".".join(str(p) for p in e["loc"]) or "(result)", message=e["msg"])
            for e in exc.errors()
        )
    elif isinstance(exc, SpecError):
        issues = tuple(
            FieldIssue(path=f"{i.document}:{i.path or '/'}", message=i.message, code=str(i.code))
            for i in [i for i in exc.issues if i.is_error][:_MAX_ISSUES]
        )
    return JobErrorInfo(
        code="disk_full"
        if _disk_full(exc) or isinstance(exc, DiskSpaceError)
        else exc.code
        if isinstance(exc, DataError)
        else "operation_failed",
        message=f"{type(exc).__name__}: {exc}",
        field_errors=issues,
        # why a fetch failed, in the words of data.fetch
        details={"reason": exc.reason} if isinstance(exc, DataError) else {},
        exception_type=type(exc).__name__,
        detail="".join(traceback.format_exception(exc))[-_TRACEBACK_CHARS:],
    )


def prepare_output_dir(record: JobRecord, jobs_root: Path) -> tuple[Path | None, int | None]:
    """Create the output directory and return it with an open descriptor.

    For a job in a project the location is computed again with ``resolve_in_project`` (so a
    symbolic link planted since submit is refused) and must equal the recorded one, and the
    project must still be the one the job was submitted for (a project deleted and created again
    under the same slug has another ``project_id`` and is refused); the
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
                f"{_os.shown(expected)}"
            )
        if record.project_id is not None and current_project_id(record.project_root) != (
            record.project_id
        ):
            raise UnsafeJobOutputError(
                f"project {record.project or record.project_root!r} is not the project this "
                f"job was submitted for (its id is no longer {record.project_id!r}: it was "
                "deleted and created again); nothing was written",
                details={"project": record.project, "project_id": record.project_id},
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
        _os.close(fd)
        raise
    return path, fd


def run_job(jobs_dir: str, job_id: str, lock_fd: int | None = None) -> int:
    """Run job ``job_id`` and write its ``outcome.json``; returns the process exit status
    (0 whenever an outcome was written, including a failed or cancelled one).

    ``lock_fd`` is the inherited descriptor of ``worker.lock``: it is made close-on-exec so that
    no program the operation starts holds the job's lock after the operation has ended."""
    if lock_fd is not None:
        with contextlib.suppress(OSError):
            os.set_inheritable(lock_fd, False)
    store = JobStore(jobs_dir)
    if lock_fd is not None:
        # The supervisor records this pid too, but only after it started this process: if it dies
        # in between, a cancelled job could not be stopped. So the worker does it before any work.
        store.note_worker_pid(job_id, os.getpid())
    paths = store.paths(job_id)
    record = store.read_record(job_id)
    reporter = ProgressReporter(paths.progress, paths.log)
    kind: Literal["succeeded", "failed", "cancelled"]
    result: dict[str, JsonValue] | None = None
    error: JobErrorInfo | None = None
    fd: int | None = None
    try:
        if "ORSS_FOUND" in os.environ:  # data may have been fetched since the server started
            from orss.services.find_data import refresh_data

            refresh_data()
        operation = resolve_spec(record.operation)
        parameters = operation.parameters_model.model_validate(record.parameters)
        output_dir, fd = prepare_output_dir(record, store.root)
        if fd is not None:
            # From here on the directory is this job's: a failure may mark it as partial.
            write_text(paths.output_prepared, record.output_dir or "")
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
                _os.close(fd)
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
    write_text(paths.outcome, text)
    return 0


def _restart_for_memory(jobs_dir: str, job_id: str) -> None:
    """A run that only fits without kept blocks: this program again, before the job begins."""
    if not _os.can_be_thrifty():
        return
    with contextlib.suppress(Exception):  # the job itself reports what is wrong
        record = JobStore(jobs_dir).read_record(job_id)
        if record.operation.name == "render.run":
            from orss.services.run.job import needs_thrift

            if needs_thrift(record.parameters, record.output_dir, record.inputs):
                sys.stderr.write("orss: less memory, up to a third slower\n")
                _os.restart_thrifty()


def main(argv: list[str]) -> int:
    """Entry point: ``<jobs_dir> <job_id> [<lock_fd>]``."""
    jobs_dir, job_id = argv[0], argv[1]
    _os.allow_restart()
    _restart_for_memory(jobs_dir, job_id)  # before anything is taken or written
    return run_job(jobs_dir, job_id, int(argv[2]) if len(argv) > 2 else None)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
