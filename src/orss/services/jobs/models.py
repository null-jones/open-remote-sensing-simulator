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
from orss.services.jobs._text import escape_text

__all__ = [
    "ACTIVE_STATES",
    "JOB_SCHEMA_VERSION",
    "MAX_ERROR_DETAIL_CHARS",
    "MAX_ERROR_MESSAGE_CHARS",
    "TERMINAL_STATES",
    "CostEstimate",
    "FieldIssue",
    "JobErrorInfo",
    "JobInput",
    "JobListing",
    "JobOutcome",
    "JobProblem",
    "JobProgress",
    "JobState",
    "JobStatus",
    "OperationInfo",
    "OperationSpec",
    "PruneResult",
    "UtcTime",
    "WaitResult",
    "error_info",
    "utc_now",
]

JOB_SCHEMA_VERSION: Final = 2
"""Schema version of every model written to the jobs directory. Version 2 replaced epoch-second
times by ``*_utc`` timestamps and added the ``starting`` state, projects, inputs and indexes;
files of version 1 are refused with a message saying so."""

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
    """One field at fault: ``path`` (for example ``parameters.steps``) and what is wrong."""

    path: str
    message: str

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

    kind: Literal["scene", "sensor", "atmosphere", "run"]
    name: str
    revision_id: str = Field(pattern=r"[0-9a-f]{64}")


class JobErrorInfo(_Model):
    """A failure, in the form interfaces return.

    ``code`` is stable (``unknown_operation``, ``invalid_parameters``, ``operation_failed``,
    ``worker_crashed``, ...). ``message`` says what was wrong and what would be valid;
    ``field_errors`` names the field paths; ``valid`` lists accepted names. For a failed job,
    ``exception_type`` and ``detail`` (a bounded traceback or the end of the worker's output)
    and, for a crashed worker, ``exit_code`` and ``signal`` say how it ended.
    """

    schema_version: int = JOB_SCHEMA_VERSION
    code: str
    message: str
    field_errors: tuple[FieldIssue, ...] = ()
    valid: tuple[str, ...] = ()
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


def error_info(exc: JobError) -> JobErrorInfo:
    """Convert a runner exception into its serialisable form (never raises). The message is
    truncated to :data:`MAX_ERROR_MESSAGE_CHARS` and control and bidirectional characters are
    escaped."""
    return JobErrorInfo(
        code=exc.code,
        message=str(exc),
        field_errors=tuple(FieldIssue(path=p, message=m) for p, m in exc.field_errors),
        valid=exc.valid,
        exception_type=type(exc).__name__,
    )


class CostEstimate(_Model):
    """Estimated cost of a job before it runs.

    ``time_s`` is wall-clock seconds, ``disk_bytes`` the output size; either may be ``None``
    when the operation cannot say. ``confidence`` is a stated grade: ``low`` (order of
    magnitude), ``medium`` (within a factor of about two), ``high`` (within about 20 %);
    ``basis`` says what the figure rests on.
    """

    time_s: float | None = Field(default=None, ge=0)
    disk_bytes: int | None = Field(default=None, ge=0)
    confidence: Literal["low", "medium", "high"]
    basis: str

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

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not _OPERATION_NAME.fullmatch(value):
            raise ValueError(
                f"operation name {value!r} is invalid: use 1-64 characters from a-z 0-9 . _ -, "
                "starting with a lower-case letter (for example 'render.scene')"
            )
        return value

    @field_validator("function", "parameters", "result", "estimator")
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


class JobProgress(_Model):
    """Progress reported by the operation: ``fraction`` 0 to 1, a short ``stage`` text, and the
    time of the last report (``None`` if it never reported)."""

    fraction: float = Field(ge=0, le=1)
    stage: str
    updated_utc: UtcTime | None = None


class JobStatus(_Model):
    """Everything known about a job at one moment.

    ``state`` is one of queued, starting, running, succeeded, failed, cancelled; ``starting`` is
    the brief state while the worker is being launched (treat it like ``running``).
    ``cancel_requested`` is true from the moment a cancel is accepted for a running job until it
    ends. ``outputs_partial`` is true when the job ended without succeeding and its output
    directory holds whatever it wrote before (a marker file ``ORSS-JOB-PARTIAL.json`` is placed
    there). ``queue_position`` is 1 for the next job to start, ``None`` unless queued.
    ``warnings`` lists unreadable advisory files (progress, log) instead of failing the call.

    ``project_root`` and ``area`` are set for a job in a project; ``output_path`` is the output
    directory relative to the project (``outputs/job-1a2b...``) and ``output_dir`` the absolute
    one. ``inputs`` are the pinned document revisions. ``change_counter`` never decreases and
    grows whenever the state, the progress or the log changes: an interface streaming updates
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
    project_root: str | None = None
    area: Literal["outputs", "cache"] | None = None
    output_dir: str | None = None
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
    supervisor_pid: int | None = None
    worker_pid: int | None = None
    exit_code: int | None = None
    warnings: tuple[str, ...] = ()

    @property
    def is_terminal(self) -> bool:
        """True when the job has reached a final state."""
        return self.state in TERMINAL_STATES


class JobOutcome(_Model):
    """The final result of a job: ``result`` (the operation's result model as JSON) when it
    succeeded, ``error`` when it failed, neither when it was cancelled.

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
    project_root: str | None = None
    output_dir: str | None = None
    output_path: str | None = None
    outputs_partial: bool = False


class JobProblem(_Model):
    """A job directory that could not be read, reported by listings instead of failing them."""

    job_id: str
    error: JobErrorInfo


class JobListing(_Model):
    """One page of jobs, most recent first, plus the directories that could not be read.

    ``next_cursor`` is ``None`` on the last page; pass it as ``before`` to get the next one.
    """

    jobs: tuple[JobStatus, ...]
    problems: tuple[JobProblem, ...] = ()
    next_cursor: str | None = None


class PruneResult(_Model):
    """Jobs removed by ``prune``: their ids, most recent first."""

    deleted: tuple[str, ...]


class WaitResult(_Model):
    """Outcome of waiting: the latest status, and whether the timeout ended the wait before
    the job finished."""

    timed_out: bool
    status: JobStatus
