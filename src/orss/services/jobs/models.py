"""Typed models of the job runner: everything that crosses an interface or is stored on disk.

Every model is a frozen pydantic v2 model with ``extra="forbid"`` and serialises to JSON, so
the HTTP API and the MCP server can return it unchanged. Models stored on disk carry a
``schema_version``. Times are ISO 8601 UTC strings in fields named ``*_utc`` (pydantic
``AwareDatetime``, always at offset +00:00), fractions are 0 to 1, sizes are bytes.
"""

import math
import re
from datetime import UTC, datetime
from typing import Annotated, Final, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from orss.errors import JobError
from orss.services._common import Problem
from orss.services.jobs._text import escape_text, json_details

__all__ = [
    "ACTIVE_STATES",
    "JOB_SCHEMA_VERSION",
    "MAX_ERROR_DETAIL_CHARS",
    "MAX_ERROR_MESSAGE_CHARS",
    "TERMINAL_STATES",
    "CostEstimate",
    "FieldIssue",
    "JobDetails",
    "JobErrorInfo",
    "JobInput",
    "JobListing",
    "JobLog",
    "JobOutcome",
    "JobProgress",
    "JobState",
    "JobStatus",
    "OperationInfo",
    "OperationSpec",
    "Problem",
    "PruneResult",
    "UtcTime",
    "WaitResult",
    "utc_now",
]

JOB_SCHEMA_VERSION: Final = 3
"""Schema version of every model written to the jobs directory. Version 2 replaced epoch-second
times by ``*_utc`` timestamps and added the ``starting`` state, projects, inputs and indexes;
version 3 added the project slug and ``project_id`` to the job record and ``details`` to a stored
error. Files of an older version are refused with a message saying so."""

type JobState = Literal["queued", "starting", "running", "succeeded", "failed", "cancelled"]

TERMINAL_STATES: Final[frozenset[str]] = frozenset({"succeeded", "failed", "cancelled"})
"""States a job never leaves."""
ACTIVE_STATES: Final[frozenset[str]] = frozenset({"queued", "starting", "running"})
"""States of a job that has not ended."""

MAX_ERROR_MESSAGE_CHARS: Final = 2000
MAX_ERROR_DETAIL_CHARS: Final = 4000


def _utc(value: datetime) -> datetime:
    if value.utcoffset() != UTC.utcoffset(None):
        raise ValueError("must be a UTC timestamp (offset +00:00 or 'Z')")
    return value


UtcTime = Annotated[AwareDatetime, AfterValidator(_utc)]
"""A timezone-aware UTC timestamp, written as ISO 8601 (``2026-05-01T12:00:00Z``)."""


def utc_now() -> datetime:
    """The current time as an aware UTC datetime (the runner's default clock)."""
    return datetime.now(UTC)


_OPERATION_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_IMPORT_PATH = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_.]*"
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FieldIssue(_Model):
    """One field at fault: ``path`` (for example ``parameters.steps``) and what is wrong.

    For a document that could not be used, ``path`` is ``<document>:<path in it>`` (for example
    ``scene:/materials/roof``) and ``code`` the issue code (for example ``unknown_reference``).
    """

    path: str
    message: str
    code: str | None = None

    @field_validator("path", "message")
    @classmethod
    def _bounded(cls, value: str) -> str:
        return escape_text(value, 500)


class JobInput(_Model):
    """A pinned input of a job: one revision of one project document.

    ``revision_id`` is the 64-hex-digit revision id of ``<kind>/<name>``; the runner checks
    that it exists when the job is submitted and records it, so the job states exactly which
    document versions it was run on whatever happens to the documents later.
    """

    kind: Literal["scene", "sensor", "atmosphere", "run", "dataset"]
    name: str
    revision_id: str = Field(pattern=r"[0-9a-f]{64}")


class JobErrorInfo(_Model):
    """A failure, in the form interfaces return.

    This is the form of an error *stored in a job* (``JobStatus.error``). An adapter turns an
    exception it catches into its response with ``orss.services.errors_info.error_info``, not
    with this model.

    ``code`` is stable (``unknown_operation``, ``invalid_parameters``, ``operation_failed``,
    ``worker_crashed``, ...). ``message`` says what was wrong and what would be valid;
    ``field_errors`` names the field paths; ``valid`` lists accepted names; ``details`` is the
    structured data of a :class:`~orss.errors.JobError` raised in the job (``path`` for
    ``unsafe_job_output``) and, for a failed fetch of data or models, ``reason``
    (:data:`~orss.errors.DataFailReason`), as bounded JSON. For a failed job, ``exception_type``
    and ``detail`` (a bounded traceback or the end of the worker's output) and, for a crashed
    worker, ``exit_code`` and ``signal`` say how it ended.
    """

    schema_version: int = JOB_SCHEMA_VERSION
    code: str
    message: str
    field_errors: tuple[FieldIssue, ...] = ()
    valid: tuple[str, ...] = ()
    details: dict[str, JsonValue] = {}
    exception_type: str | None = None
    detail: str | None = None
    exit_code: int | None = None
    signal: str | None = None

    @field_validator("message")
    @classmethod
    def _bounded_message(cls, value: str) -> str:
        return escape_text(value, MAX_ERROR_MESSAGE_CHARS)

    @field_validator("detail")
    @classmethod
    def _bounded_detail(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return escape_text(value, MAX_ERROR_DETAIL_CHARS, keep_newlines=True)

    @field_validator("exception_type", "signal")
    @classmethod
    def _bounded_name(cls, value: str | None) -> str | None:
        return None if value is None else escape_text(value, 200)


def _error_info(exc: JobError) -> JobErrorInfo:
    """Convert a runner exception into the form stored in a job (never raises). The message is
    truncated to :data:`MAX_ERROR_MESSAGE_CHARS`, control and bidirectional characters are
    escaped and ``details`` is bounded JSON. Private: adapters use
    ``orss.services.errors_info.error_info``."""
    return JobErrorInfo(
        code=exc.code,
        message=str(exc),
        field_errors=tuple(FieldIssue(path=p, message=m) for p, m in exc.field_errors),
        valid=exc.valid,
        details=json_details(exc.details),
        exception_type=type(exc).__name__,
    )


class CostEstimate(_Model):
    """Estimated cost of a job before it runs.

    ``time_s`` is wall-clock seconds, ``disk_bytes`` the output size; either may be ``None``
    when the operation cannot say. ``confidence`` is a stated grade: ``low`` (order of
    magnitude), ``medium`` (within a factor of about two), ``high`` (within about 20 %);
    ``basis`` (at most 2000 characters) says what the figure rests on.
    """

    time_s: float | None = Field(default=None, ge=0)
    time_max_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    """The upper end of the time, where the operation gives a range: ``time_s`` is the lower."""
    disk_bytes: int | None = Field(default=None, ge=0)
    confidence: Literal["low", "medium", "high"]
    basis: str = Field(max_length=2000)

    @field_validator("time_s")
    @classmethod
    def _finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("time_s must be finite")
        return value

    @model_validator(mode="after")
    def _something(self) -> Self:
        if self.time_s is None and self.disk_bytes is None:
            raise ValueError("give time_s, disk_bytes or both; an estimate of nothing is not one")
        return self


class OperationSpec(_Model):
    """A registered operation, described by import paths (``package.module:name``) so that a
    freshly spawned worker can find the code. ``estimator`` is optional."""

    name: str
    function: str
    parameters: str
    result: str
    estimator: str | None = None
    description: str = ""
    #: the job is about one run of a project: a submit without ``run_name`` (or a pinned run
    #: among ``inputs``) is refused at once
    needs_run: bool = False
    #: the job builds a dataset of a project, named by the parameter ``dataset``; the runner
    #: pins its current revision among the job's inputs
    needs_dataset: bool = False
    #: the estimator is also given the project's root, as ``needs_run`` gives it, to look at
    #: what the parameters name there
    estimate_reads_project: bool = False
    #: at most one job of this operation runs at once; others wait in the queue, and jobs of
    #: other operations go past them
    one_at_a_time: bool = False
    #: seconds between a cancel request and stopping the worker, for a submit that gives none
    cancel_grace_s: float | None = Field(default=None, gt=0, le=600)
    #: ``admit(parameters, estimate, project_root)``, called at submit: it raises to refuse a
    #: job (one that needs the user's confirmation, say)
    admit: str | None = None
    #: ``preflight(parameters, project_root, inputs)``, called at submit of a job on a project's
    #: documents: it raises to refuse one that could only fail once started
    preflight: str | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not _OPERATION_NAME.fullmatch(value):
            raise ValueError(
                f"operation name {value!r} is invalid: use 1-64 characters from a-z 0-9 . _ -, "
                "starting with a lower-case letter (for example 'render.scene')"
            )
        return value

    @field_validator("function", "parameters", "result", "estimator", "admit", "preflight")
    @classmethod
    def _path(cls, value: str | None) -> str | None:
        if value is not None and not _IMPORT_PATH.fullmatch(value):
            raise ValueError(
                f"import path {value!r} is invalid: write 'package.module:attribute', "
                "for example 'orss.services.jobs.builtin:sleep_count'"
            )
        return value


class OperationInfo(_Model):
    """What an interface shows about an operation: name, description, JSON Schema of its
    parameters, JSON Schema of its result, and whether a cost estimate is available."""

    name: str
    description: str
    parameters_schema: dict[str, JsonValue]
    result_schema: dict[str, JsonValue]
    has_cost_estimate: bool
    needs_run: bool = False
    """A job of it is submitted for one run of a project."""


class JobProgress(_Model):
    """Progress reported by the operation: ``fraction`` 0 to 1, a short ``stage`` text, and the
    time of the last report (``None`` if it never reported)."""

    fraction: float = Field(ge=0, le=1)
    stage: str
    updated_utc: UtcTime | None = None


class JobStatus(_Model):
    """Everything an interface may show about a job at one moment.

    ``state`` is one of queued, starting, running, succeeded, failed, cancelled; ``starting`` is
    the brief state while the worker is being launched (treat it like ``running``).
    ``cancel_requested`` is true from the moment a cancel is accepted for a running job until it
    ends. ``outputs_partial`` is true when the job ended without succeeding and its output
    directory holds whatever it wrote before (a marker file ``ORSS-JOB-PARTIAL.json`` is placed
    there, only in a directory the job itself prepared). ``queue_position`` is 1 for the next job
    to start, ``None`` unless queued. ``warnings`` lists unreadable advisory files (progress,
    log) instead of failing the call.

    A job in a project names it by ``project`` (the workspace slug, ``None`` when the job was
    given a project directory instead of a slug) and ``project_id`` (the manifest's id, which
    tells a project from a later one created under the same slug); ``area`` and ``output_path``
    (the output directory relative to the project, ``outputs/job-1a2b...``) say where its files
    are. **This view holds no absolute server path and no process id**: the paths named in error
    messages, warnings and log lines are shown as ``<project>``, ``<output>``, ``<jobs>`` and
    ``<workspace>``. :class:`JobDetails` (``JobRunner.inspect``) is the view for code that runs
    the server.

    ``inputs`` are the pinned document revisions. ``change_counter`` never decreases (bar the
    rare case in the runner documentation) and grows whenever the state, the progress, the log,
    the cancel request or the queue position changes: an interface streaming updates
    (server-sent events) sends a new event when it differs from the last one it sent. Only its
    order is meaningful, not its size.
    """

    schema_version: int = JOB_SCHEMA_VERSION
    job_id: str
    operation: str
    label: str | None = None
    state: JobState
    submitted_utc: UtcTime
    started_utc: UtcTime | None = None
    finished_utc: UtcTime | None = None
    project: str | None = None
    project_id: str | None = None
    area: Literal["outputs", "cache"] | None = None
    output_path: str | None = None
    inputs: tuple[JobInput, ...] = ()
    idempotency_key: str | None = None
    outputs_partial: bool = False
    change_counter: int = 0
    cancel_requested: bool = False
    cancel_mode: Literal["before_start", "cooperative", "hard_deadline"] | None = None
    progress: JobProgress
    log_tail: tuple[str, ...] = ()
    error: JobErrorInfo | None = None
    cost_estimate: CostEstimate | None = None
    queue_position: int | None = None
    exit_code: int | None = None
    warnings: tuple[str, ...] = ()

    @property
    def is_terminal(self) -> bool:
        """True when the job has reached a final state."""
        return self.state in TERMINAL_STATES


class JobDetails(JobStatus):
    """The internal view of a job: everything in :class:`JobStatus` plus the absolute
    ``project_root`` and ``output_dir``, the process ids ``supervisor_pid`` and ``worker_pid``,
    and error texts exactly as stored (no ``<project>`` placeholders).

    Returned by ``JobRunner.inspect``, for the runner's own code, tests and operators. An
    adapter must not return it to a client.
    """

    project_root: str | None = None
    output_dir: str | None = None
    supervisor_pid: int | None = None
    worker_pid: int | None = None


class JobOutcome(_Model):
    """The final result of a job: ``result`` (the operation's result model as JSON) when it
    succeeded, ``error`` when it failed, neither when it was cancelled.

    The job's project and output are named as in :class:`JobStatus` (slug, project id and a
    project-relative path; no absolute path).

    The result is JSON: integers beyond 2^53 survive exactly in Python but are rounded by
    JavaScript, so an operation returns such values (a 64-bit hash, a byte count past 9 PB) as
    strings.
    """

    schema_version: int = JOB_SCHEMA_VERSION
    job_id: str
    operation: str
    state: Literal["succeeded", "failed", "cancelled"]
    result: dict[str, JsonValue] | None = None
    error: JobErrorInfo | None = None
    project: str | None = None
    project_id: str | None = None
    area: Literal["outputs", "cache"] | None = None
    output_path: str | None = None
    outputs_partial: bool = False


class JobListing(_Model):
    """One page of jobs, most recent first, plus what could not be read.

    ``next_cursor`` is an opaque string, ``None`` on the last page; pass it as ``cursor`` for
    the next page. ``has_more`` is ``next_cursor is not None``. ``total`` is the number of jobs in
    the directory, given only for an unfiltered listing (it comes from file names, so it is
    cheap) and ``None`` otherwise. ``problems`` lists job directories and index entries that
    could not be used.
    """

    jobs: tuple[JobStatus, ...]
    problems: tuple[Problem, ...] = ()
    next_cursor: str | None = None
    has_more: bool = False
    total: int | None = None


class JobLog(_Model):
    """A piece of a job's log: whole lines from byte ``offset``; pass ``next_offset`` back for
    what follows. ``complete`` means the job has ended and nothing follows."""

    job_id: str
    offset: int
    next_offset: int
    lines: tuple[str, ...]
    complete: bool


class PruneResult(_Model):
    """Jobs removed by ``prune``: their ids, most recent first."""

    deleted: tuple[str, ...]


class WaitResult(_Model):
    """Outcome of waiting: the latest status, and whether the timeout ended the wait before
    the job finished."""

    timed_out: bool
    status: JobStatus
