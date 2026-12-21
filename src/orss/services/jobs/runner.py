"""The job runner: submit, status, progress, cancel, result, list and wait.

State lives in a jobs directory (see :mod:`orss.services.jobs._layout`), not in the process, so
any process that opens the same directory sees and controls the same jobs. Workers are
detached interpreters started with ``python -m`` (the ``spawn`` model: nothing is inherited
from the submitting process), so a job survives the process that submitted it. See
``docs/jobs.md``.
"""

import os
import re
import secrets
import subprocess
import time
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

from pydantic import BaseModel, ValidationError

from orss.errors import (
    CorruptJobStateError,
    InvalidJobParametersError,
    InvalidJobRequestError,
    JobError,
    JobNotFinishedError,
)
from orss.services.jobs._files import tail_lines, write_atomic
from orss.services.jobs._layout import JobRecord, StateFile
from orss.services.jobs._store import JobStore
from orss.services.jobs.models import (
    JOB_SCHEMA_VERSION,
    TERMINAL_STATES,
    CostEstimate,
    JobListing,
    JobOutcome,
    JobProblem,
    JobProgress,
    JobStatus,
    OperationInfo,
    WaitResult,
    error_info,
)
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry, ResolvedOperation

__all__ = ["DEFAULT_LOG_LINES", "MAX_LABEL_CHARS", "JobRunner"]

DEFAULT_LOG_LINES = 20
"""Log lines returned by :meth:`JobRunner.status` unless asked otherwise."""
MAX_LABEL_CHARS = 200
_ALL_STATES: tuple[str, ...] = ("queued", "running", "succeeded", "failed", "cancelled")
_SUBDIR_PART = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"


def _new_job_id() -> str:
    return "job-" + secrets.token_hex(6)


class JobRunner:
    """Runs registered operations as jobs in worker processes.

    Args:
        jobs_dir: directory holding all job state (created if missing). Runners in different
            processes may share it.
        max_concurrent: jobs running at once; further jobs wait in the queue, oldest first.
            Applied by whichever process starts jobs, so give runners that share a directory
            the same value.
        registry: operations to offer; the default registry holds the built-in test operations.
        clock: seconds since the epoch, for submit, cancel and listing times. Workers use the
            system clock for the times they write.
        id_factory: returns a new job id (``job-`` and 12 hex digits by default); tests inject
            a deterministic one.
        sleep, monotonic: used by :meth:`wait`; injectable so tests need not really wait.
        default_cancel_grace_s: seconds a running job gets to stop cooperatively after a cancel
            before its worker is terminated.
    """

    def __init__(
        self,
        jobs_dir: str | os.PathLike[str],
        *,
        max_concurrent: int = 2,
        registry: OperationRegistry | None = None,
        clock: Callable[[], float] = time.time,
        id_factory: Callable[[], str] = _new_job_id,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        default_cancel_grace_s: float = 30.0,
    ) -> None:
        if (
            isinstance(max_concurrent, bool)
            or not isinstance(max_concurrent, int)
            or max_concurrent < 1
        ):
            raise InvalidJobRequestError(
                f"max_concurrent must be an integer of at least 1, got {max_concurrent!r}"
            )
        if not default_cancel_grace_s > 0:
            raise InvalidJobRequestError(
                f"default_cancel_grace_s must be a positive number of seconds, got "
                f"{default_cancel_grace_s!r}"
            )
        self._store = JobStore(jobs_dir)
        self._max_concurrent = max_concurrent
        self._registry = registry if registry is not None else DEFAULT_REGISTRY
        self._clock = clock
        self._id_factory = id_factory
        self._sleep = sleep
        self._monotonic = monotonic
        self._default_grace_s = float(default_cancel_grace_s)
        self._children: list[subprocess.Popen[bytes]] = []

    @property
    def jobs_dir(self) -> Path:
        """Absolute path of the jobs directory."""
        return self._store.root

    # ------------------------------------------------------------------ operations

    def operations(self) -> tuple[OperationInfo, ...]:
        """The registered operations with their parameter schemas."""
        return self._registry.infos()

    def estimate(
        self, operation: str, parameters: Mapping[str, object] | BaseModel | None = None
    ) -> CostEstimate | None:
        """Estimated time and disk of a job, or ``None`` if the operation has no estimator.

        Validates the parameters exactly as :meth:`submit` does.

        Raises:
            UnknownOperationError, InvalidJobParametersError: as for :meth:`submit`.
        """
        op = self._registry.get(operation)
        instance, _ = self._validate_parameters(op, parameters)
        return self._estimate(op, instance)

    @staticmethod
    def _estimate(op: ResolvedOperation, instance: BaseModel) -> CostEstimate | None:
        if op.estimator is None:
            return None
        try:
            return op.estimator(instance)
        except JobError:
            raise
        except Exception as exc:
            raise InvalidJobRequestError(
                f"the cost estimator of {op.spec.name!r} failed: {type(exc).__name__}: {exc}"
            ) from exc

    @staticmethod
    def _validate_parameters(
        op: ResolvedOperation, parameters: Mapping[str, object] | BaseModel | None
    ) -> tuple[BaseModel, dict[str, object]]:
        model = op.parameters_model
        name = op.spec.name
        fields = tuple(model.model_fields)
        if parameters is None:
            data: Mapping[str, object] = {}
        elif isinstance(parameters, BaseModel):
            if not isinstance(parameters, model):
                raise InvalidJobParametersError(
                    f"parameters for operation {name!r} must be a {model.__name__}, got a "
                    f"{type(parameters).__name__}",
                    field_errors=[("parameters", f"expected {model.__name__}")],
                    valid=fields,
                )
            data = parameters.model_dump()
        elif isinstance(parameters, Mapping):
            data = parameters
        else:
            raise InvalidJobParametersError(
                f"parameters for operation {name!r} must be a mapping of field names to values "
                f"or a {model.__name__}, got {type(parameters).__name__}",
                field_errors=[("parameters", "expected a mapping")],
                valid=fields,
            )
        try:
            instance = model.model_validate(data)
        except ValidationError as exc:
            problems = [
                (".".join(["parameters", *(str(p) for p in e["loc"])]), e["msg"])
                for e in exc.errors()
            ]
            listing = "; ".join(f"{path}: {msg}" for path, msg in problems[:10])
            raise InvalidJobParametersError(
                f"invalid parameters for operation {name!r}: {listing}. "
                f"Valid fields: {', '.join(fields) if fields else '(none)'}",
                field_errors=problems,
                valid=fields,
            ) from exc
        return instance, instance.model_dump(mode="json")

    # ------------------------------------------------------------------ submit

    def submit(
        self,
        operation: str,
        parameters: Mapping[str, object] | BaseModel | None = None,
        *,
        output_dir: str | os.PathLike[str] | None = None,
        project_root: str | os.PathLike[str] | None = None,
        outputs_subdir: str = "outputs",
        label: str | None = None,
        cancel_grace_s: float | None = None,
    ) -> JobStatus:
        """Queue a job; it starts at once if fewer than ``max_concurrent`` are running.

        Args:
            operation: a registered operation name.
            parameters: mapping or the operation's parameter model; validated before anything
                is written.
            output_dir: directory the operation writes into (created when the job starts).
            project_root: alternative to ``output_dir``: the outputs go to
                ``<project_root>/<outputs_subdir>/<job_id>`` and the worker refuses to write
                outside the project (for example through a symlink).
            outputs_subdir: relative path inside the project, plain names only.
            label: free text (up to 200 characters) to recognise the job in listings.
            cancel_grace_s: seconds between a cancel request and terminating the worker;
                the runner's default when omitted.

        Returns:
            The job's status (``queued`` or ``running``).

        Raises:
            UnknownOperationError: no such operation (lists the registered ones).
            InvalidJobParametersError: the parameters are invalid (names each field path).
            InvalidJobRequestError: another argument is invalid.
        """
        op = self._registry.get(operation)
        instance, data = self._validate_parameters(op, parameters)
        if label is not None and (not isinstance(label, str) or len(label) > MAX_LABEL_CHARS):
            raise InvalidJobRequestError(
                f"label must be text of at most {MAX_LABEL_CHARS} characters"
            )
        grace = self._default_grace_s if cancel_grace_s is None else cancel_grace_s
        if isinstance(grace, bool) or not isinstance(grace, int | float) or not grace > 0:
            raise InvalidJobRequestError(
                f"cancel_grace_s must be a positive number of seconds, got {cancel_grace_s!r}"
            )
        if output_dir is not None and project_root is not None:
            raise InvalidJobRequestError(
                "give output_dir or project_root (with outputs_subdir), not both"
            )
        root = self._check_project_root(project_root, outputs_subdir)
        estimate = self._estimate(op, instance)
        with self._store.lock():
            job_id = self._id_factory()
            paths = self._store.paths(job_id)
            if paths.directory.exists():
                raise InvalidJobRequestError(
                    f"a job with id {job_id!r} already exists; ids must be unique"
                )
            if root is not None:
                out = str(root / outputs_subdir / job_id)
            elif output_dir is not None:
                out = str(Path(os.fspath(output_dir)).absolute())
            else:
                out = None
            record = JobRecord(
                job_id=job_id,
                seq=self._store.next_seq(),
                operation=op.spec,
                parameters=data,  # type: ignore[arg-type]  # JSON-mode dump
                label=label,
                output_dir=out,
                project_root=str(root) if root is not None else None,
                cancel_grace_s=float(grace),
                submitted_at=self._clock(),
                cost_estimate=estimate,
            )
            staging = self._store.root / f".new-{secrets.token_hex(6)}"
            staging.mkdir()
            write_atomic(staging / "job.json", record.model_dump_json())
            write_atomic(staging / "state.json", StateFile(state="queued").model_dump_json())
            staging.rename(paths.directory)
            self._reap_children()
            self._store.start_queued_locked(
                max_concurrent=self._max_concurrent, now=self._clock, children=self._children
            )
        return self._status(job_id)

    @staticmethod
    def _check_project_root(
        project_root: str | os.PathLike[str] | None, subdir: str
    ) -> Path | None:
        if project_root is None:
            return None
        root = Path(os.fspath(project_root)).absolute()
        if not root.is_dir():
            raise InvalidJobRequestError(
                f"project_root {str(root)!r} is not an existing directory; give the project "
                "directory"
            )
        parts = subdir.split("/") if isinstance(subdir, str) else []
        if not parts or not all(re.fullmatch(_SUBDIR_PART, p) for p in parts):
            raise InvalidJobRequestError(
                f"outputs_subdir {subdir!r} is invalid: give a relative path of plain names "
                "(A-Z a-z 0-9 . _ -, starting with a letter or digit) separated by '/', "
                "for example 'outputs'"
            )
        if any(p in (".", "..") for p in parts):  # pragma: no cover - excluded by the pattern
            raise InvalidJobRequestError(f"outputs_subdir {subdir!r} must not contain '.' or '..'")
        return root.resolve()

    # ------------------------------------------------------------------ queries

    def _reap_children(self) -> None:
        self._children[:] = [c for c in self._children if c.poll() is None]

    def _maintain(self) -> None:
        """Finish jobs whose workers vanished and start queued jobs that can run."""
        self._reap_children()
        self._store.start_queued(
            max_concurrent=self._max_concurrent, now=self._clock, children=self._children
        )

    def _queue_position(self, job_id: str, seq: int) -> int:
        position = 1
        for other in self._store.job_ids():
            if other == job_id or other in self._store.final_ids:
                continue
            try:
                if (
                    self._store.read_state(other).state == "queued"
                    and self._store.read_record(other).seq < seq
                ):
                    position += 1
            except JobError:
                continue
        return position

    def _status(
        self,
        job_id: str,
        *,
        log_lines: int = DEFAULT_LOG_LINES,
        queue_position: int | None = None,
        state: StateFile | None = None,
    ) -> JobStatus:
        record = self._store.read_record(job_id)
        if state is None:
            state = self._store.read_state(job_id)
        paths = self._store.paths(job_id)
        warnings: list[str] = []
        progress_file, warning = self._store.read_progress(job_id)
        if warning:
            warnings.append(warning)
        progress = JobProgress(
            fraction=progress_file.fraction if progress_file else 0.0,
            stage=progress_file.stage if progress_file else "",
            updated_at=progress_file.updated_at if progress_file else None,
        )
        if state.state == "succeeded":
            progress = progress.model_copy(update={"fraction": 1.0})
        log_tail: tuple[str, ...] = ()
        if log_lines > 0 and paths.log.exists():
            try:
                log_tail = tuple(tail_lines(paths.log, log_lines))
            except OSError as exc:
                warnings.append(f"log file {str(paths.log)!r} cannot be read: {exc}")
        if state.state == "queued" and queue_position is None:
            queue_position = self._queue_position(job_id, record.seq)
        return JobStatus(
            job_id=job_id,
            operation=record.operation.name,
            label=record.label,
            state=state.state,
            submitted_at=record.submitted_at,
            started_at=state.started_at,
            finished_at=state.finished_at,
            output_dir=record.output_dir,
            outputs_partial=state.outputs_partial,
            cancel_requested=state.state == "running" and paths.cancel_marker.exists(),
            cancel_mode=state.cancel_mode,
            progress=progress,
            log_tail=log_tail,
            error=state.error,
            cost_estimate=record.cost_estimate,
            queue_position=queue_position if state.state == "queued" else None,
            supervisor_pid=state.supervisor_pid,
            worker_pid=state.worker_pid,
            exit_code=state.exit_code,
            warnings=tuple(warnings),
        )

    def status(self, job_id: str, *, log_lines: int = DEFAULT_LOG_LINES) -> JobStatus:
        """Current state, progress (fraction, stage text), a log tail of ``log_lines`` lines
        and, for a final job, its error. Also finishes jobs whose worker vanished and starts
        queued jobs that can run, so polling keeps the queue moving.

        Raises:
            UnknownJobError: no such job (lists recent ids).
            CorruptJobStateError: the job's state files are damaged (the message names the file).
        """
        self._maintain()
        return self._status(job_id, log_lines=log_lines)

    def list_jobs(
        self,
        *,
        states: Collection[str] | None = None,
        limit: int | None = None,
        log_lines: int = 0,
    ) -> JobListing:
        """Jobs, most recently submitted first, optionally only those in ``states``.

        A job directory that cannot be read is reported in ``problems`` instead of failing the
        listing.

        Raises:
            InvalidJobRequestError: an unknown state name (the message lists the valid ones) or
                a ``limit`` below 1.
        """
        wanted: frozenset[str] | None = None
        if states is not None:
            wanted = frozenset(states)
            bad = sorted(wanted - set(_ALL_STATES))
            if bad:
                raise InvalidJobRequestError(
                    f"unknown job state(s) {bad}; valid states: {', '.join(_ALL_STATES)}",
                    valid=_ALL_STATES,
                )
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            raise InvalidJobRequestError(f"limit must be an integer of at least 1, got {limit!r}")
        self._maintain()
        entries: list[tuple[int, str, StateFile]] = []
        problems: list[JobProblem] = []
        for job_id in self._store.job_ids():
            try:
                record = self._store.read_record(job_id)
                entries.append((record.seq, job_id, self._store.read_state(job_id)))
            except JobError as exc:
                problems.append(JobProblem(job_id=job_id, error=error_info(exc)))
        entries.sort(reverse=True)
        positions: dict[str, int] = {}
        for rank, (_, job_id, _st) in enumerate(
            sorted(e for e in entries if e[2].state == "queued"), start=1
        ):
            positions[job_id] = rank
        jobs: list[JobStatus] = []
        for _, job_id, st in entries:
            if wanted is not None and st.state not in wanted:
                continue
            try:
                jobs.append(
                    self._status(
                        job_id,
                        log_lines=log_lines,
                        queue_position=positions.get(job_id),
                        state=st,
                    )
                )
            except JobError as exc:
                problems.append(JobProblem(job_id=job_id, error=error_info(exc)))
                continue
            if limit is not None and len(jobs) >= limit:
                break
        return JobListing(jobs=tuple(jobs), problems=tuple(problems))

    # ------------------------------------------------------------------ control

    def cancel(self, job_id: str) -> JobStatus:
        """Request cancellation.

        A queued job becomes ``cancelled`` at once and never starts. A running job gets a
        cancel request: the operation sees it through its cancellation token and normally
        stops within a step; if it has not ended ``cancel_grace_s`` seconds after the worker
        noticed the request, the worker is terminated and the job ends ``cancelled`` with
        ``cancel_mode="hard_deadline"`` and its outputs marked partial. A final job is
        returned unchanged (cancelling twice is harmless).

        Raises:
            UnknownJobError: no such job.
        """
        with self._store.lock():
            self._store.read_record(job_id)
            state = self._store.read_state(job_id)
            paths = self._store.paths(job_id)
            if state.state == "queued":
                self._store.write_state(
                    job_id,
                    state.model_copy(
                        update={
                            "state": "cancelled",
                            "finished_at": self._clock(),
                            "cancel_mode": "before_start",
                        }
                    ),
                )
            elif state.state == "running":
                write_atomic(
                    paths.cancel_marker,
                    f'{{"schema_version": {JOB_SCHEMA_VERSION}, "requested_at": {self._clock()}}}',
                    durable=False,
                )
        return self.status(job_id)

    def result(self, job_id: str) -> JobOutcome:
        """The final outcome: the operation's result model as JSON for a succeeded job, the
        error for a failed one, neither for a cancelled one.

        Raises:
            JobNotFinishedError: the job is still queued or running; use :meth:`wait`.
            UnknownJobError: no such job.
            CorruptJobStateError: a succeeded job's result file is damaged.
        """
        status = self.status(job_id, log_lines=0)
        if status.state not in TERMINAL_STATES:
            raise JobNotFinishedError(
                f"job {job_id!r} is {status.state} (progress {status.progress.fraction:.0%}); "
                "poll status() or call wait() until its state is succeeded, failed or cancelled"
            )
        result = None
        if status.state == "succeeded":
            outcome = self._store.read_outcome(job_id)
            if outcome is None or outcome.result is None:
                raise CorruptJobStateError(
                    f"job {job_id!r} succeeded but its result file "
                    f"{str(self._store.paths(job_id).outcome)!r} is missing or unreadable"
                )
            result = outcome.result
        return JobOutcome(
            job_id=job_id,
            operation=status.operation,
            state="succeeded"
            if status.state == "succeeded"
            else ("failed" if status.state == "failed" else "cancelled"),
            result=result,
            error=status.error,
            output_dir=status.output_dir,
            outputs_partial=status.outputs_partial,
        )

    def wait(
        self, job_id: str, timeout_s: float = 30.0, *, poll_interval_s: float = 0.05
    ) -> WaitResult:
        """Wait until the job is final or ``timeout_s`` seconds have passed.

        A timeout is not an error: ``timed_out`` is true and ``status`` is the latest status.
        Interfaces should call this with a short timeout (seconds) and let the caller call
        again, never block for the length of a job.

        Raises:
            InvalidJobRequestError: a negative timeout or a non-positive poll interval.
            UnknownJobError: no such job.
        """
        if not timeout_s >= 0:
            raise InvalidJobRequestError(f"timeout_s must be 0 or more seconds, got {timeout_s!r}")
        if not poll_interval_s > 0:
            raise InvalidJobRequestError(
                f"poll_interval_s must be positive, got {poll_interval_s!r}"
            )
        deadline = self._monotonic() + timeout_s
        while True:
            status = self.status(job_id)
            if status.is_terminal:
                return WaitResult(timed_out=False, status=status)
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                return WaitResult(timed_out=True, status=status)
            self._sleep(min(poll_interval_s, remaining))
