"""On-disk layout of the jobs directory and the persisted (internal) record models.

::

    <jobs_dir>/
      .lock                     global flock: every state transition happens under it
      .seq                      last queue sequence number
      .config.json              schema_version and max_concurrent, shared by every process
      .staging/                 job directories under construction (stale ones are removed)
      queued/ running/ final/   index: one empty file per job (see below)
      idem/                     idempotency keys: <sha256 of project and key> -> job id
      <job_id>/
        job.json                submission record, written once (JobRecord)
        state.json              lifecycle state (StateFile), replaced atomically
        progress.json           latest progress report (ProgressFile), written by the operation
        log.txt                 log lines appended by the operation
        preview.asked           empty; its time of change is when the picture was last asked for
        preview.png, .json      live picture of a running job (operations that make one);
                                removed when the job reaches a final state
        cancel_requested        marker: its existence is the cancellation request
        output_prepared         marker: the worker created (or verified empty) the output directory
        outcome.json            result or error written by the operation process (OutcomeFile)
        worker.lock             flock held by the supervisor and the operation process
        supervisor.lock         flock held by the supervisor only
        worker.log              their stdout and stderr (bounded)

The index files are derived from ``state.json`` and can be rebuilt (``JobRunner.rebuild_index``).
They are named ``<seq:012d>~<job_id>~<project hash>`` in ``queued/`` and ``running/`` (``running/``
holds ``starting`` jobs too) and ``<seq>~<job_id>~<project hash>~<state>`` in ``final/``, so
that listings sort, filter by state and filter by project from file names alone.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from orss.services.jobs.models import (
    JOB_SCHEMA_VERSION,
    CostEstimate,
    JobErrorInfo,
    JobInput,
    JobState,
    OperationSpec,
    UtcTime,
)

JOB_ID_PATTERN: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
IDEMPOTENCY_KEY_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
PARTIAL_MARKER_NAME: Final = "ORSS-JOB-PARTIAL.json"
"""Written into the output directory of a job that ended without succeeding."""
MAX_RECORD_BYTES: Final = 512 * 1024
"""Largest ``job.json`` the runner writes (parameters included); reading allows twice this."""
MAX_STATE_FILE_BYTES: Final = 2 * MAX_RECORD_BYTES
MAX_OUTCOME_BYTES: Final = 4 << 20
"""Largest ``outcome.json`` the operation process writes; a bigger result fails the job."""
MAX_OUTCOME_READ_BYTES: Final = 2 * MAX_OUTCOME_BYTES
MAX_WORKER_LOG_BYTES: Final = 8 << 20
"""``worker.log`` is cleared by the supervisor when it passes this size."""

Area = Literal["outputs", "cache"]


def project_key(project_root: str | None) -> str:
    """Ten hex digits identifying a project root in index file names (``-`` for none)."""
    if project_root is None:
        return "-"
    return hashlib.sha256(project_root.encode("utf-8")).hexdigest()[:10]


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
    def preview_image(self) -> Path:
        return self.directory / "preview.png"

    @property
    def preview_state(self) -> Path:
        return self.directory / "preview.json"

    @property
    def preview_asked(self) -> Path:
        """Its time of last change is when the live picture was last asked for."""
        return self.directory / "preview.asked"

    @property
    def cancel_marker(self) -> Path:
        return self.directory / "cancel_requested"

    @property
    def output_prepared(self) -> Path:
        return self.directory / "output_prepared"

    @property
    def outcome(self) -> Path:
        return self.directory / "outcome.json"

    @property
    def worker_lock(self) -> Path:
        return self.directory / "worker.lock"

    @property
    def supervisor_lock(self) -> Path:
        return self.directory / "supervisor.lock"

    @property
    def worker_log(self) -> Path:
        return self.directory / "worker.log"


class _Persisted(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class JobRecord(_Persisted):
    """``job.json``: what was submitted. Never changes.

    ``project`` is the workspace slug (``None`` for a job given a project directory),
    ``project_id`` the manifest's id when the job was submitted; the worker refuses to write into
    a project whose id is another one (a project deleted and created again under the slug).
    """

    schema_version: Literal[3] = JOB_SCHEMA_VERSION
    job_id: str
    seq: int
    operation: OperationSpec
    parameters: dict[str, JsonValue]
    label: str | None = None
    project: str | None = None
    project_id: str | None = None
    project_root: str | None = None
    area: Area | None = None
    output_dir: str | None = None
    output_path: str | None = None
    inputs: tuple[JobInput, ...] = ()
    idempotency_key: str | None = None
    request_fingerprint: str | None = None
    cancel_grace_s: float
    submitted_utc: UtcTime
    cost_estimate: CostEstimate | None = None

    @field_validator("cancel_grace_s")
    @classmethod
    def _grace(cls, value: float) -> float:
        if not 0 < value < float("inf"):
            raise ValueError("cancel_grace_s must be positive and finite")
        return value


class StateFile(_Persisted):
    """``state.json``: the lifecycle, replaced atomically on every transition.

    ``revision`` counts the writes (the runner sets it); ``notes`` holds advisory messages
    about the end of the job (for example that the partial-output marker could not be written).
    """

    schema_version: Literal[3] = JOB_SCHEMA_VERSION
    state: JobState
    revision: int = 0
    start_attempts: int = 0
    started_utc: UtcTime | None = None
    finished_utc: UtcTime | None = None
    supervisor_pid: int | None = None
    worker_pid: int | None = None
    exit_code: int | None = None
    error: JobErrorInfo | None = None
    cancel_mode: Literal["before_start", "cooperative", "hard_deadline"] | None = None
    outputs_partial: bool = False
    notes: tuple[str, ...] = ()


class ProgressFile(_Persisted):
    """``progress.json``; ``sequence`` counts the reports."""

    schema_version: Literal[3] = JOB_SCHEMA_VERSION
    sequence: int = Field(default=0, ge=0)
    fraction: float = Field(ge=0, le=1)
    stage: str
    updated_utc: UtcTime


class OutcomeFile(_Persisted):
    """``outcome.json``: how the operation process ended, written by that process itself."""

    schema_version: Literal[3] = JOB_SCHEMA_VERSION
    kind: Literal["succeeded", "failed", "cancelled"]
    result: dict[str, JsonValue] | None = None
    error: JobErrorInfo | None = None
    finished_utc: UtcTime


class CancelFile(_Persisted):
    """``cancel_requested``: the request and when it was made."""

    schema_version: Literal[3] = JOB_SCHEMA_VERSION
    requested_utc: UtcTime


class ConfigFile(_Persisted):
    """``.config.json``: settings every runner and supervisor of the directory agrees on."""

    schema_version: Literal[3] = JOB_SCHEMA_VERSION
    max_concurrent: int = Field(ge=1)
