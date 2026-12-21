"""On-disk layout of the jobs directory and the persisted (internal) record models.

::

    <jobs_dir>/
      .lock                     global flock: every state transition happens under it
      .seq                      last queue sequence number
      <job_id>/
        job.json                submission record, written once (JobRecord)
        state.json              lifecycle state (StateFile), replaced atomically
        progress.json           latest progress report (ProgressFile), written by the operation
        log.txt                 log lines appended by the operation
        cancel_requested        marker: its existence is the cancellation request
        outcome.json            result or error written by the operation process (OutcomeFile)
        worker.lock             flock held by the supervisor and the operation process
        worker.log              their stdout and stderr
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from orss.services.jobs.models import (
    JOB_SCHEMA_VERSION,
    CostEstimate,
    JobErrorInfo,
    JobState,
    OperationSpec,
)

JOB_ID_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
PARTIAL_MARKER_NAME: Final = "ORSS-JOB-PARTIAL.json"
"""Written into the output directory of a job that ended without succeeding."""


@dataclass(frozen=True)
class JobPaths:
    """Paths of one job's files."""

    directory: Path

    @property
    def record(self) -> Path:
        return self.directory / "job.json"

    @property
    def state(self) -> Path:
        return self.directory / "state.json"

    @property
    def progress(self) -> Path:
        return self.directory / "progress.json"

    @property
    def log(self) -> Path:
        return self.directory / "log.txt"

    @property
    def cancel_marker(self) -> Path:
        return self.directory / "cancel_requested"

    @property
    def outcome(self) -> Path:
        return self.directory / "outcome.json"

    @property
    def worker_lock(self) -> Path:
        return self.directory / "worker.lock"

    @property
    def worker_log(self) -> Path:
        return self.directory / "worker.log"


class _Persisted(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class JobRecord(_Persisted):
    """``job.json``: what was submitted. Never changes."""

    schema_version: int = JOB_SCHEMA_VERSION
    job_id: str
    seq: int
    operation: OperationSpec
    parameters: dict[str, JsonValue]
    label: str | None = None
    output_dir: str | None = None
    project_root: str | None = None
    cancel_grace_s: float
    submitted_at: float
    cost_estimate: CostEstimate | None = None


class StateFile(_Persisted):
    """``state.json``: the lifecycle, replaced atomically on every transition."""

    schema_version: int = JOB_SCHEMA_VERSION
    state: JobState
    started_at: float | None = None
    finished_at: float | None = None
    supervisor_pid: int | None = None
    worker_pid: int | None = None
    exit_code: int | None = None
    error: JobErrorInfo | None = None
    cancel_mode: Literal["before_start", "cooperative", "hard_deadline"] | None = None
    outputs_partial: bool = False


class ProgressFile(_Persisted):
    """``progress.json``."""

    schema_version: int = JOB_SCHEMA_VERSION
    fraction: float = Field(ge=0, le=1)
    stage: str
    updated_at: float


class OutcomeFile(_Persisted):
    """``outcome.json``: how the operation process ended, written by that process itself."""

    schema_version: int = JOB_SCHEMA_VERSION
    kind: Literal["succeeded", "failed", "cancelled"]
    result: dict[str, JsonValue] | None = None
    error: JobErrorInfo | None = None
    finished_at: float
