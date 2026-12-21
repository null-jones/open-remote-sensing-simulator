"""Typed models of the job runner: everything that crosses an interface or is stored on disk.

Every model is a frozen pydantic v2 model with ``extra="forbid"`` and serialises to JSON, so
the HTTP API and the MCP server can return it unchanged. Models stored on disk carry a
``schema_version``. Times are seconds since the Unix epoch (from the runner's clock), fractions
are 0 to 1, sizes are bytes.
"""

import math
import re
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from orss.errors import JobError

__all__ = [
    "JOB_SCHEMA_VERSION",
    "TERMINAL_STATES",
    "CostEstimate",
    "FieldIssue",
    "JobErrorInfo",
    "JobListing",
    "JobOutcome",
    "JobProblem",
    "JobProgress",
    "JobState",
    "JobStatus",
    "OperationInfo",
    "OperationSpec",
    "WaitResult",
    "error_info",
]

JOB_SCHEMA_VERSION: Final = 1
"""Schema version of every model written to the jobs directory."""

type JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]

TERMINAL_STATES: Final[frozenset[str]] = frozenset({"succeeded", "failed", "cancelled"})
"""States a job never leaves."""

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


def error_info(exc: JobError) -> JobErrorInfo:
    """Convert a runner exception into its serialisable form (never raises)."""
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
    parameters, and whether a cost estimate is available."""

    name: str
    description: str
    parameters_schema: dict[str, JsonValue]
    has_cost_estimate: bool


class JobProgress(_Model):
    """Progress reported by the operation: ``fraction`` 0 to 1, a short ``stage`` text, and the
    time of the last report (``None`` if it never reported)."""

    fraction: float = Field(ge=0, le=1)
    stage: str
    updated_at: float | None = None


class JobStatus(_Model):
    """Everything known about a job at one moment.

    ``state`` is one of queued, running, succeeded, failed, cancelled. ``cancel_requested`` is
    true from the moment a cancel is accepted for a running job until it ends.
    ``outputs_partial`` is true when the job ended without succeeding and its output directory
    holds whatever it wrote before (a marker file ``ORSS-JOB-PARTIAL.json`` is placed there).
    ``queue_position`` is 1 for the next job to start, ``None`` unless queued.
    ``warnings`` lists unreadable advisory files (progress, log) instead of failing the call.
    """

    schema_version: int = JOB_SCHEMA_VERSION
    job_id: str
    operation: str
    label: str | None = None
    state: JobState
    submitted_at: float
    started_at: float | None = None
    finished_at: float | None = None
    output_dir: str | None = None
    outputs_partial: bool = False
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
    succeeded, ``error`` when it failed, neither when it was cancelled."""

    schema_version: int = JOB_SCHEMA_VERSION
    job_id: str
    operation: str
    state: Literal["succeeded", "failed", "cancelled"]
    result: dict[str, JsonValue] | None = None
    error: JobErrorInfo | None = None
    output_dir: str | None = None
    outputs_partial: bool = False


class JobProblem(_Model):
    """A job directory that could not be read, reported by listings instead of failing them."""

    job_id: str
    error: JobErrorInfo


class JobListing(_Model):
    """Jobs, most recent first, plus the directories that could not be read."""

    jobs: tuple[JobStatus, ...]
    problems: tuple[JobProblem, ...] = ()


class WaitResult(_Model):
    """Outcome of waiting: the latest status, and whether the timeout ended the wait before
    the job finished."""

    timed_out: bool
    status: JobStatus
