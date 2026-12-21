"""The job runner: submit, status, progress, cancel, result, list, wait, delete and prune.

State lives in a jobs directory (see :mod:`orss.services.jobs._layout`), not in the process, so
any process that opens the same directory sees and controls the same jobs. Workers are
detached interpreters started with ``python -m`` (the ``spawn`` model: nothing is inherited
from the submitting process), so a job survives the process that submitted it. See
``docs/jobs.md``.

Thread safety: a :class:`JobRunner` may be shared by threads (an HTTP server's thread pool).
Every state change happens under the directory's ``flock``, taken on a descriptor of its own per
call, so threads exclude each other exactly as processes do; a ``threading`` lock additionally
serialises the runner's own critical sections.

Complexity (``n`` jobs in the directory, ``q`` queued, ``r`` running, ``k`` page size):
``submit`` O(r) file reads plus O(1) writes (no scan of the queue); ``status`` O(r) reads, plus
O(q) *file names* (not reads) for a queued job's position; ``list_jobs`` O(n) file names plus
O(k) reads; ``cancel`` O(r); ``delete`` O(1); ``prune`` O(final jobs) reads. See ``docs/jobs.md``
for measurements.
"""

import bisect
import contextlib
import functools
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from pydantic import BaseModel, ValidationError

from orss.errors import (
    CorruptJobStateError,
    IdempotencyConflictError,
    InvalidJobParametersError,
    InvalidJobRequestError,
    JobError,
    JobNotFinishedError,
    JobStorageError,
    OrssError,
    ProductError,
    UnknownJobError,
    UnsafeJobOutputError,
)
from orss.services.jobs._files import read_small_text, tail_lines, write_text
from orss.services.jobs._layout import (
    IDEMPOTENCY_KEY_PATTERN,
    MAX_RECORD_BYTES,
    Area,
    CancelFile,
    JobRecord,
    StateFile,
    project_key,
)
from orss.services.jobs._safedir import check_free_output_dir
from orss.services.jobs._store import JobStore, parse_entry
from orss.services.jobs._text import escape_text, find_nonfinite, has_control_characters
from orss.services.jobs.models import (
    TERMINAL_STATES,
    CostEstimate,
    JobInput,
    JobListing,
    JobOutcome,
    JobProblem,
    JobProgress,
    JobStatus,
    OperationInfo,
    PruneResult,
    WaitResult,
    error_info,
    utc_now,
)
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry, ResolvedOperation

if TYPE_CHECKING:
    from orss.services.projects import Workspace

__all__ = [
    "DEFAULT_LIST_LIMIT",
    "DEFAULT_LOG_LINES",
    "MAX_INPUTS",
    "MAX_LABEL_CHARS",
    "MAX_LIST_LIMIT",
    "WORKSPACE_JOBS_DIR",
    "JobRunner",
]

DEFAULT_LOG_LINES = 20
"""Log lines returned by :meth:`JobRunner.status` unless asked otherwise."""
DEFAULT_LIST_LIMIT = 100
MAX_LIST_LIMIT = 1000
MAX_LABEL_CHARS = 200
MAX_INPUTS = 100
WORKSPACE_JOBS_DIR = ".orss-jobs"
"""Name of the jobs directory :meth:`JobRunner.for_workspace` creates inside the workspace."""
_JOBS_DIR_NAME = re.compile(r"\.[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
MAX_GRACE_S = 7 * 24 * 3600.0
_ALL_STATES: tuple[str, ...] = (
    "queued",
    "starting",
    "running",
    "succeeded",
    "failed",
    "cancelled",
)
_FINAL_STATES: tuple[str, ...] = ("succeeded", "failed", "cancelled")

_F = TypeVar("_F", bound=Callable[..., Any])


def _new_job_id() -> str:
    return "job-" + secrets.token_hex(6)


def _guarded[F: Callable[..., Any]](method: F) -> F:
    """Make a public method raise only :class:`~orss.errors.JobError`: operating-system errors
    become ``JobStorageError`` and stray argument errors ``InvalidJobRequestError``."""

    @functools.wraps(method)
    def wrapper(self: "JobRunner", *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except JobError:
            raise
        except (OSError, ProductError) as exc:  # ProductError: a link or directory in the way
            raise JobStorageError(
                f"{method.__name__}() could not use the jobs directory "
                f"{str(self._store_root())!r}: {type(exc).__name__}: {exc}. Check that it "
                "exists, is writable and has free space",
                details={
                    "path": str(self._store_root()),
                    "os_error": f"{type(exc).__name__}: {exc}",
                },
            ) from exc
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidJobRequestError(
                f"invalid argument to {method.__name__}(): {type(exc).__name__}: {exc}"
            ) from exc

    return cast("F", wrapper)


def _check_text(value: object, name: str, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if not isinstance(value, str):
        raise InvalidJobRequestError(f"{name} must be text, got {type(value).__name__}")


def _check_number(
    value: object, name: str, *, minimum: float, exclusive: bool, maximum: float | None = None
) -> float:
    """``value`` as a finite float within bounds; refuses bool, text, NaN, infinities and
    integers too large for a float."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidJobRequestError(
            f"{name} must be a number of seconds, got {type(value).__name__} {value!r}"
        )
    try:
        number = float(value)
    except OverflowError:
        raise InvalidJobRequestError(f"{name} is too large to be a number of seconds") from None
    low_ok = number > minimum if exclusive else number >= minimum
    if not math.isfinite(number) or not low_ok or (maximum is not None and number > maximum):
        bound = f"above {minimum:g}" if exclusive else f"{minimum:g} or more"
        if maximum is not None:
            bound += f" and at most {maximum:g}"
        raise InvalidJobRequestError(f"{name} must be a finite number {bound}, got {value!r}")
    return number


def _check_int(value: object, name: str, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidJobRequestError(f"{name} must be an integer, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"at least {minimum}" + (f" and at most {maximum}" if maximum is not None else "")
        raise InvalidJobRequestError(f"{name} must be {bound}, got {value!r}")
    return value


def _check_states(states: object, allowed: Sequence[str]) -> frozenset[str] | None:
    if states is None:
        return None
    if isinstance(states, str) or not isinstance(states, Collection):
        raise InvalidJobRequestError(
            f"states must be a collection of state names such as ['queued', 'running'], "
            f"got {states!r}",
            valid=allowed,
        )
    for item in states:
        if not isinstance(item, str):
            raise InvalidJobRequestError(
                f"states must contain only text, got {item!r}", valid=allowed
            )
    wanted = frozenset(states)
    bad = sorted(wanted - set(allowed))
    if bad:
        raise InvalidJobRequestError(
            f"unknown job state(s) {bad}; valid states: {', '.join(allowed)}", valid=allowed
        )
    return wanted


class JobRunner:
    """Runs registered operations as jobs in worker processes.

    Args:
        jobs_dir: directory holding all job state (created if missing). Runners in different
            processes may share it. A directory written by an older version of ORSS is
            refused.
        max_concurrent: jobs running at once; further jobs wait in the queue, oldest first.
            Stored in the jobs directory so that every runner and supervisor agrees: giving a
            value changes the stored one, omitting it uses the stored one (2 for a new
            directory).
        registry: operations to offer; the default registry is empty (the test operations
            come from ``OperationRegistry.with_builtins()``).
        clock: current time as a timezone-aware datetime, for submit, cancel and listing
            times. Workers use the system clock for the times they write.
        id_factory: returns a new job id (``job-`` and 12 hex digits by default; lower case);
            tests inject a deterministic one.
        sleep, monotonic: used by :meth:`wait`; injectable so tests need not really wait.
        default_cancel_grace_s: seconds a running job gets to stop cooperatively after a cancel
            before its worker is terminated.
        workspace: the :class:`~orss.services.projects.Workspace` that ``submit(project=...)``
            resolves slugs in; set by :meth:`for_workspace`.
    """

    def __init__(
        self,
        jobs_dir: str | os.PathLike[str],
        *,
        max_concurrent: int | None = None,
        registry: OperationRegistry | None = None,
        clock: Callable[[], datetime] = utc_now,
        id_factory: Callable[[], str] = _new_job_id,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        default_cancel_grace_s: float = 30.0,
        workspace: "Workspace | None" = None,
    ) -> None:
        try:
            if max_concurrent is not None and (
                isinstance(max_concurrent, bool)
                or not isinstance(max_concurrent, int)
                or max_concurrent < 1
            ):
                raise InvalidJobRequestError(
                    f"max_concurrent must be an integer of at least 1, got {max_concurrent!r}"
                )
            self._default_grace_s = _check_number(
                default_cancel_grace_s,
                "default_cancel_grace_s",
                minimum=0,
                exclusive=True,
                maximum=MAX_GRACE_S,
            )
            if registry is not None and not isinstance(registry, OperationRegistry):
                raise InvalidJobRequestError(
                    f"registry must be an OperationRegistry, got {type(registry).__name__}"
                )
            for label, fn in (
                ("clock", clock),
                ("id_factory", id_factory),
                ("sleep", sleep),
                ("monotonic", monotonic),
            ):
                if not callable(fn):
                    raise InvalidJobRequestError(f"{label} must be callable, got {fn!r}")
            self._store = JobStore(jobs_dir)
            if max_concurrent is not None:
                self._store.set_max_concurrent(max_concurrent)
        except OSError as exc:
            raise JobStorageError(
                f"cannot use the jobs directory {jobs_dir!r}: {exc}",
                details={"path": str(jobs_dir), "os_error": f"{type(exc).__name__}: {exc}"},
            ) from exc
        self._workspace = workspace
        self._registry = registry if registry is not None else DEFAULT_REGISTRY
        self._clock = clock
        self._id_factory = id_factory
        self._sleep = sleep
        self._monotonic = monotonic

    _lock_guard = threading.RLock()
    """Serialises the runner's critical sections between threads (shared by all runners of the
    process, which is harmless: the sections are short)."""

    def _store_root(self) -> Path:
        store = getattr(self, "_store", None)
        return store.root if store is not None else Path("(not opened)")

    @classmethod
    def for_workspace(
        cls, workspace: "Workspace", *, jobs_dir_name: str = WORKSPACE_JOBS_DIR, **kwargs: Any
    ) -> "JobRunner":
        """A runner whose jobs directory is ``<workspace root>/.orss-jobs`` and that accepts
        ``submit(project=<slug>)``.

        This is the way an HTTP API or MCP server makes a runner: a client then names projects
        by slug only, and no client-supplied path reaches the file system (``project_root`` and
        ``output_dir`` stay for library use, where the caller is trusted). The jobs directory
        is not a project slug (it starts with a dot), so ``Workspace.list`` never shows it.

        Args:
            workspace: the configured workspace.
            jobs_dir_name: name of the jobs directory inside the workspace; it must start with
                a dot so that it cannot be mistaken for a project.
            **kwargs: any other :class:`JobRunner` argument (``max_concurrent``, ``registry``,
                ...), except ``jobs_dir`` and ``workspace``.

        Raises:
            InvalidJobRequestError: ``workspace`` is not a ``Workspace``, ``jobs_dir_name`` is
                not a dotted plain name, or ``jobs_dir`` / ``workspace`` was passed in kwargs.
            JobStorageError: the jobs directory cannot be used.
        """
        from orss.services.projects import Workspace

        if not isinstance(workspace, Workspace):
            raise InvalidJobRequestError(
                f"workspace must be an orss.services.projects.Workspace, got "
                f"{type(workspace).__name__}"
            )
        if not isinstance(jobs_dir_name, str) or not _JOBS_DIR_NAME.fullmatch(jobs_dir_name):
            raise InvalidJobRequestError(
                f"jobs_dir_name {jobs_dir_name!r} must be a dot and a plain name such as "
                f"{WORKSPACE_JOBS_DIR!r} (a name starting with a dot cannot be a project slug)"
            )
        if "jobs_dir" in kwargs or "workspace" in kwargs:
            raise InvalidJobRequestError(
                "for_workspace sets jobs_dir and workspace itself; do not pass them"
            )
        return cls(workspace.root / jobs_dir_name, workspace=workspace, **kwargs)

    @property
    def workspace(self) -> "Workspace | None":
        """The workspace this runner resolves project slugs in (``None`` if it has none)."""
        return self._workspace

    @property
    def jobs_dir(self) -> Path:
        """Absolute path of the jobs directory."""
        return self._store.root

    @property
    @_guarded
    def max_concurrent(self) -> int:
        """The concurrency limit stored in the jobs directory."""
        return self._store.max_concurrent()

    def _now(self) -> datetime:
        value = self._clock()
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise InvalidJobRequestError(
                f"the clock must return a timezone-aware datetime, got {value!r}"
            )
        return value.astimezone(UTC)

    # ------------------------------------------------------------------ operations

    @_guarded
    def operations(self) -> tuple[OperationInfo, ...]:
        """The registered operations with their parameter and result schemas."""
        return self._registry.infos()

    @_guarded
    def estimate(
        self, operation: str, parameters: Mapping[str, object] | BaseModel | None = None
    ) -> CostEstimate | None:
        """Estimated time and disk of a job, or ``None`` if the operation has no estimator.

        Validates the parameters exactly as :meth:`submit` does.

        Raises:
            UnknownOperationError, InvalidJobParametersError: as for :meth:`submit`.
            InvalidJobRequestError: ``operation`` is not text.
        """
        _check_text(operation, "operation")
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
                f"the cost estimator of {op.spec.name!r} failed: {type(exc).__name__}: "
                f"{escape_text(exc, 500)}"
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
        bad = find_nonfinite(instance.model_dump())
        if bad is not None:
            raise InvalidJobParametersError(
                f"parameters for operation {name!r} contain a NaN or infinite number at "
                f"'parameters.{bad}'; JSON cannot carry it, and it would reach the operation "
                "as None. Give a finite number or omit the field",
                field_errors=[(f"parameters.{bad}", "must be a finite number")],
                valid=fields,
            )
        return instance, instance.model_dump(mode="json")

    # ------------------------------------------------------------------ submit

    @_guarded
    def submit(
        self,
        operation: str,
        parameters: Mapping[str, object] | BaseModel | None = None,
        *,
        project: str | None = None,
        project_root: str | os.PathLike[str] | None = None,
        area: Literal["outputs", "cache"] | None = None,
        output_dir: str | os.PathLike[str] | None = None,
        inputs: Iterable[JobInput | Mapping[str, str]] = (),
        run_name: str | None = None,
        idempotency_key: str | None = None,
        label: str | None = None,
        cancel_grace_s: float | None = None,
    ) -> JobStatus:
        """Queue a job; it starts at once if fewer than ``max_concurrent`` are running.

        Args:
            operation: a registered operation name.
            parameters: mapping or the operation's parameter model; validated before anything
                is written. NaN and infinite numbers are refused; the serialised job record
                (parameters included) is limited to 512 KiB.
            project: the slug of the project the job belongs to, resolved with
                ``Workspace.path`` (needs a runner made by :meth:`for_workspace`). This is what
                an HTTP or MCP adapter passes. Exclusive with ``project_root``; the rest is as
                for ``project_root``.
            project_root: the project the job belongs to (validated as a project). The job's
                output directory is ``<project_root>/<area>/<job_id>``, computed with
                ``resolve_in_project`` at submit and again in the worker immediately before
                it creates the directory; a symbolic link anywhere on the way refuses the job.
            area: ``"outputs"`` (default) or ``"cache"``; needs ``project_root``.
            output_dir: only for a job without a project: the directory the operation writes
                into (created when the job starts). Refused: ``/``, the home directory and its
                parents, anything overlapping the jobs directory, an existing file, and an
                existing directory that is not empty (a job never writes into existing data).
            inputs: pinned document revisions (:class:`JobInput` or mappings with ``kind``,
                ``name``, ``revision_id``), checked to exist in the project; recorded in the
                job and shown in its status. Needs a project.
            run_name: the name of a run document of the project. The runner takes
                ``snapshot_run`` of it at submit and records the pinned run, scene, sensor and
                atmosphere revisions as the job's ``inputs`` (a reference to a preset is not a
                document and is not recorded: presets never change). Later edits of the
                documents do not change what the job was given. Explicit ``inputs`` are added
                to these (naming the same document twice is refused). Needs a project. The
                idempotency fingerprint includes the pinned revisions, so repeating a
                submit with the same key after one of the documents changed raises
                ``IdempotencyConflictError``; to repeat a request safely, pass the first
                status's ``inputs`` instead.
            idempotency_key: 1-128 characters from ``A-Z a-z 0-9 . _ : -``. A second submit with
                the same key (in the same project) and the same request returns the existing
                job; the same key with a different request raises ``IdempotencyConflictError``.
            label: free text (up to 200 characters, no control characters) to recognise the job.
            cancel_grace_s: seconds between a cancel request and terminating the worker (above
                0, at most seven days); the runner's default when omitted.

        Returns:
            The job's status (``queued``, or ``starting``/``running`` if it started at once).

        Raises:
            UnknownOperationError: no such operation (lists the registered ones).
            InvalidJobParametersError: the parameters are invalid (names each field path).
            InvalidJobRequestError: another argument is invalid (wrong type, bad project,
                missing input revision, ...).
            UnsafeJobOutputError: the output location is refused.
            IdempotencyConflictError: see ``idempotency_key``.
            JobStorageError: the jobs directory cannot be used.
        """
        _check_text(operation, "operation")
        op = self._registry.get(operation)
        instance, data = self._validate_parameters(op, parameters)
        _check_text(label, "label", allow_none=True)
        if label is not None:
            if len(label) > MAX_LABEL_CHARS:
                raise InvalidJobRequestError(
                    f"label must be at most {MAX_LABEL_CHARS} characters, got {len(label)}"
                )
            if has_control_characters(label):
                raise InvalidJobRequestError(
                    "label must not contain control characters (line breaks, escapes, "
                    "bidirectional controls); use plain text"
                )
        grace = (
            self._default_grace_s
            if cancel_grace_s is None
            else _check_number(
                cancel_grace_s,
                "cancel_grace_s",
                minimum=0,
                exclusive=True,
                maximum=MAX_GRACE_S,
            )
        )
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str)
            or not IDEMPOTENCY_KEY_PATTERN.fullmatch(idempotency_key)
        ):
            raise InvalidJobRequestError(
                f"idempotency_key {idempotency_key!r} is invalid: use 1-128 characters from "
                "A-Z a-z 0-9 . _ : -, starting with a letter or digit"
            )
        if area is not None and area not in ("outputs", "cache"):
            raise InvalidJobRequestError(
                f"area must be 'outputs' or 'cache', got {area!r}", valid=("outputs", "cache")
            )
        if project is not None:
            if project_root is not None:
                raise InvalidJobRequestError(
                    "give project (a slug in the workspace) or project_root (a directory), not both"
                )
            project_root = self._project_path(project)
        if project_root is not None and output_dir is not None:
            raise InvalidJobRequestError(
                "give project or project_root (the output goes to <project>/<area>/<job_id>) or "
                "output_dir (a job without a project), not both"
            )
        if project_root is None and (area is not None or inputs or run_name is not None):
            raise InvalidJobRequestError("area, inputs and run_name need project or project_root")
        root, area_name, job_inputs = self._check_project(project_root, area, inputs, run_name)
        free_dir = self._check_free_dir(output_dir)
        estimate = self._estimate(op, instance)
        parameters_size = len(json.dumps(data, allow_nan=False).encode("utf-8"))
        if parameters_size > MAX_RECORD_BYTES // 2:
            raise InvalidJobParametersError(
                f"the parameters are {parameters_size} bytes as JSON; the limit is "
                f"{MAX_RECORD_BYTES // 2}. Keep large data in a project document or a file and "
                "pass its name",
                field_errors=[
                    ("parameters", f"{parameters_size} bytes, limit {MAX_RECORD_BYTES // 2}")
                ],
            )
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "operation": op.spec.model_dump(mode="json"),
                    "parameters": data,
                    "inputs": [i.model_dump() for i in job_inputs],
                    "project_root": root,
                    "area": area_name,
                    "output_dir": free_dir,
                },
                sort_keys=True,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        with self._lock_guard, self._store.lock():
            if idempotency_key is not None:
                existing = self._idempotent_job(root, idempotency_key, fingerprint)
                if existing is not None:
                    self._maintain_locked()
                    return self._status(existing)
            job_id = self._id_factory()
            paths = self._store.paths(job_id)
            if paths.directory.exists():
                raise InvalidJobRequestError(
                    f"a job with id {job_id!r} already exists; ids must be unique"
                )
            out: str | None = None
            out_rel: str | None = None
            if root is not None and area_name is not None:
                out = str(self._resolve_output(root, area_name, job_id))
                out_rel = f"{area_name}/{job_id}"
            elif free_dir is not None:
                out = free_dir
            record = JobRecord(
                job_id=job_id,
                seq=self._store.next_seq(),
                operation=op.spec,
                parameters=data,  # type: ignore[arg-type]  # JSON-mode dump
                label=label,
                project_root=root,
                area=area_name,
                output_dir=out,
                output_path=out_rel,
                inputs=job_inputs,
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                cancel_grace_s=grace,
                submitted_utc=self._now(),
                cost_estimate=estimate,
            )
            record_json = record.model_dump_json()
            if len(record_json.encode("utf-8")) > MAX_RECORD_BYTES:
                raise InvalidJobParametersError(
                    f"the job record is over the limit of {MAX_RECORD_BYTES} bytes; shorten "
                    "the parameters or label",
                    field_errors=[("parameters", f"job record over {MAX_RECORD_BYTES} bytes")],
                )
            staging = self._store.root / ".staging" / f"new-{secrets.token_hex(6)}"
            staging.mkdir()
            try:
                write_text(staging / "job.json", record_json)
                write_text(staging / "state.json", StateFile(state="queued").model_dump_json())
                # The index entry first: a crash then leaves an entry without a job (removed
                # when seen), never a job that no index knows.
                self._store.place_entry(record, "queued")
                staging.rename(paths.directory)
            except BaseException:
                import shutil

                shutil.rmtree(staging, ignore_errors=True)
                raise
            if idempotency_key is not None:
                with contextlib.suppress(OSError, ProductError):
                    write_text(self._store.idempotency_file(root, idempotency_key), job_id)
            with contextlib.suppress(OSError):
                # Starting is best effort here: the job exists and stays queued if it fails
                # (a full disk, say); any later status call tries again.
                self._maintain_locked()
        return self._status(job_id)

    def _idempotent_job(self, root: str | None, key: str, fingerprint: str) -> str | None:
        key_file = self._store.idempotency_file(root, key)
        try:
            existing = read_small_text(key_file, 128).strip()
            record = self._store.read_record(existing)
        except (
            OSError,
            ProductError,
            UnknownJobError,
            CorruptJobStateError,
            InvalidJobRequestError,
        ):
            return None
        if record.request_fingerprint != fingerprint:
            raise IdempotencyConflictError(
                f"idempotency key {key!r} was already used by job {existing!r} for a different "
                "request (operation, parameters, inputs or output location differ). Use a new "
                "key for a new request, or repeat the original request to get that job",
                details={"existing_job_id": existing, "idempotency_key": key},
            )
        return existing

    def _project_path(self, project: object) -> Path:
        """The directory of project ``project`` (a slug) in this runner's workspace."""
        if self._workspace is None:
            raise InvalidJobRequestError(
                "project (a slug) needs a runner made with JobRunner.for_workspace(workspace); "
                "this runner has no workspace. Use project_root with a directory instead"
            )
        try:
            return self._workspace.path(project)  # type: ignore[arg-type]
        except OrssError as exc:
            raise InvalidJobRequestError(
                f"project {escape_text(project, 100)!r} is not usable: {escape_text(exc, 500)}",
                field_errors=[("project", escape_text(exc, 300))],
            ) from exc

    @staticmethod
    def _run_inputs(root: str, run_name: object) -> list[JobInput]:
        """The pinned run, scene, sensor and atmosphere revisions of run ``run_name``."""
        from orss.services.projects import snapshot_run

        _check_text(run_name, "run_name")
        try:
            snapshot = snapshot_run(root, run_name)  # type: ignore[arg-type]
        except OrssError as exc:
            raise InvalidJobRequestError(
                f"cannot pin run {escape_text(run_name, 100)!r}: {escape_text(exc, 500)}",
                field_errors=[("run_name", escape_text(exc, 300))],
            ) from exc
        revisions = [snapshot.run]
        for reference in (snapshot.scene, snapshot.sensor, snapshot.atmosphere):
            if reference.revision is not None:  # a preset is not a document
                revisions.append(reference.revision)
        return [JobInput(kind=r.kind, name=r.name, revision_id=r.revision_id) for r in revisions]

    def _check_project(
        self,
        project_root: object,
        area: str | None,
        inputs: Iterable[JobInput | Mapping[str, str]],
        run_name: str | None = None,
    ) -> tuple[str | None, Area | None, tuple[JobInput, ...]]:
        if project_root is None:
            return None, None, ()
        if not isinstance(project_root, str | os.PathLike):
            raise InvalidJobRequestError(
                f"project_root must be a path, got {type(project_root).__name__}"
            )
        from orss.services.projects import get_document, open_project

        try:
            summary = open_project(os.fspath(project_root))
        except OrssError as exc:
            raise InvalidJobRequestError(
                f"project_root {str(project_root)!r} is not usable as a project: "
                f"{escape_text(exc, 500)}"
            ) from exc
        root = os.path.realpath(summary.root)
        area_name = cast("Area", area or "outputs")
        if isinstance(inputs, str | bytes | Mapping) or not isinstance(inputs, Iterable):
            raise InvalidJobRequestError("inputs must be a list of {kind, name, revision_id} items")
        pinned: list[JobInput] = [] if run_name is None else self._run_inputs(root, run_name)
        for index, item in enumerate(inputs):
            if len(pinned) >= MAX_INPUTS:
                raise InvalidJobRequestError(f"at most {MAX_INPUTS} inputs are allowed")
            try:
                parsed = item if isinstance(item, JobInput) else JobInput.model_validate(dict(item))
            except (ValidationError, TypeError, ValueError) as exc:
                detail = (
                    "; ".join(
                        f"inputs[{index}].{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                        for e in exc.errors()
                    )
                    if isinstance(exc, ValidationError)
                    else str(exc)
                )
                raise InvalidJobRequestError(
                    f"invalid input: {detail}. Give kind (scene, sensor, atmosphere or run), "
                    "name and the 64-hex-digit revision_id",
                    field_errors=[(f"inputs[{index}]", detail)],
                ) from exc
            try:
                found = get_document(root, parsed.kind, parsed.name, parsed.revision_id)
            except OrssError as exc:
                raise InvalidJobRequestError(
                    f"input {parsed.kind}/{parsed.name} revision {parsed.revision_id[:12]}... "
                    f"does not exist in the project: {escape_text(exc, 500)}",
                    field_errors=[(f"inputs[{index}]", "no such revision")],
                ) from exc
            if found.revision.revision_id != parsed.revision_id:
                raise InvalidJobRequestError(
                    f"inputs[{index}].revision_id must be the full revision id of "
                    f"{parsed.kind}/{parsed.name}",
                    field_errors=[(f"inputs[{index}].revision_id", "not a full revision id")],
                )
            if any(p.kind == parsed.kind and p.name == parsed.name for p in pinned):
                raise InvalidJobRequestError(
                    f"input {parsed.kind}/{parsed.name} is listed twice; pin one revision of it"
                )
            pinned.append(parsed)
        return root, area_name, tuple(pinned)

    def _check_free_dir(self, output_dir: object) -> str | None:
        if output_dir is None:
            return None
        if not isinstance(output_dir, str | os.PathLike):
            raise InvalidJobRequestError(
                f"output_dir must be a path, got {type(output_dir).__name__}"
            )
        raw = os.fspath(output_dir)
        if not isinstance(raw, str) or not raw or "\x00" in raw:
            raise InvalidJobRequestError(f"output_dir must be a non-empty path, got {raw!r}")
        return str(check_free_output_dir(Path(raw).absolute(), self._store.root, check_empty=True))

    @staticmethod
    def _resolve_output(root: str, area: str, job_id: str) -> Path:
        from orss.services.projects import resolve_in_project

        try:
            return resolve_in_project(root, area, job_id)
        except OrssError as exc:
            raise UnsafeJobOutputError(
                f"the output location for job {job_id!r} in project {root!r} is unsafe: "
                f"{escape_text(exc, 500)}",
                details={"path": f"{root}/{area}/{job_id}"},
            ) from exc

    # ------------------------------------------------------------------ queries

    def _maintain_locked(self) -> None:
        self._store.maintain_locked(now=self._now)

    def _maintain(self) -> None:
        """Finish jobs whose workers vanished and start queued jobs that can run."""
        with self._lock_guard, self._store.lock():
            self._maintain_locked()

    def _queue_position(self, record: JobRecord) -> int:
        prefix = f"{record.seq:012d}"
        return 1 + sum(1 for name in self._store.entry_names("queued") if name < prefix)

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
        warnings: list[str] = list(state.notes)
        progress_file, warning = self._store.read_progress(job_id)
        if warning:
            warnings.append(warning)
        progress = JobProgress(
            fraction=progress_file.fraction if progress_file else 0.0,
            stage=escape_text(progress_file.stage, 200) if progress_file else "",
            updated_utc=progress_file.updated_utc if progress_file else None,
        )
        if state.state == "succeeded":
            progress = progress.model_copy(update={"fraction": 1.0})
        log_tail: tuple[str, ...] = ()
        log_size = 0
        try:
            log_size = paths.log.stat().st_size
        except FileNotFoundError:
            pass
        except OSError as exc:
            warnings.append(f"log file {str(paths.log)!r} cannot be read: {exc}")
        if log_lines > 0 and log_size:
            try:
                log_tail = tuple(
                    escape_text(line, 500) for line in tail_lines(paths.log, log_lines)
                )
            except OSError as exc:
                warnings.append(f"log file {str(paths.log)!r} cannot be read: {exc}")
        if state.state == "queued" and queue_position is None:
            queue_position = self._queue_position(record)
        return JobStatus(
            job_id=job_id,
            operation=record.operation.name,
            label=record.label,
            state=state.state,
            submitted_utc=record.submitted_utc,
            started_utc=state.started_utc,
            finished_utc=state.finished_utc,
            project_root=record.project_root,
            area=record.area,
            output_dir=record.output_dir,
            output_path=record.output_path,
            inputs=record.inputs,
            idempotency_key=record.idempotency_key,
            outputs_partial=state.outputs_partial,
            change_counter=state.revision
            + (progress_file.sequence if progress_file else 0)
            + log_size,
            cancel_requested=state.state in ("starting", "running")
            and paths.cancel_marker.exists(),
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

    @_guarded
    def status(self, job_id: str, *, log_lines: int = DEFAULT_LOG_LINES) -> JobStatus:
        """Current state, progress (fraction, stage text), a log tail of ``log_lines`` lines
        and, for a final job, its error.

        **Side effects.** This is not a pure read: under the directory lock it first finishes
        jobs whose worker vanished (``failed`` with ``worker_crashed``, or the outcome the
        operation wrote), terminates the worker of a cancelled job whose supervisor is gone and
        whose grace period has passed (waiting up to a few seconds), and starts queued jobs that
        can run (spawning worker processes). An HTTP adapter may call it from a ``GET``
        handler: the effects are idempotent bookkeeping, and polling keeps the queue moving.
        ``list_jobs`` and ``wait`` do the same.

        Raises:
            UnknownJobError: no such job (lists recent ids).
            CorruptJobStateError: the job's state files are damaged (the message names the file).
        """
        _check_text(job_id, "job_id")
        _check_int(log_lines, "log_lines", minimum=0, maximum=1000)
        self._maintain()
        return self._status(job_id, log_lines=log_lines)

    @_guarded
    def list_jobs(
        self,
        *,
        project_root: str | os.PathLike[str] | None = None,
        states: Collection[str] | None = None,
        limit: int | None = None,
        before: str | None = None,
        log_lines: int = 0,
    ) -> JobListing:
        """One page of jobs, most recently submitted first.

        Args:
            project_root: only jobs of this project.
            states: only jobs in these states (``queued``, ``starting``, ``running``,
                ``succeeded``, ``failed``, ``cancelled``).
            limit: page size, 1 to 1000 (default 100).
            before: the ``next_cursor`` of the previous page.
            log_lines: log lines to include per job (default none).

        A job directory that cannot be read is reported in ``problems`` instead of failing the
        listing. ``next_cursor`` is ``None`` on the last page. Cost: O(number of jobs) file
        names and O(limit) file reads. Has the side effects of :meth:`status`.

        Raises:
            InvalidJobRequestError: an unknown state name (the message lists the valid ones), a
                ``limit`` outside 1 to 1000, a malformed ``before`` or ``project_root``.
        """
        wanted = _check_states(states, _ALL_STATES)
        page = DEFAULT_LIST_LIMIT if limit is None else limit
        _check_int(page, "limit", minimum=1, maximum=MAX_LIST_LIMIT)
        _check_int(log_lines, "log_lines", minimum=0, maximum=1000)
        cursor: int | None = None
        if before is not None:
            if not isinstance(before, str) or not before.isdigit() or len(before) > 15:
                raise InvalidJobRequestError(
                    f"before must be the next_cursor of a previous listing, got {before!r}"
                )
            cursor = int(before)
        wanted_project: str | None = None
        if project_root is not None:
            if not isinstance(project_root, str | os.PathLike):
                raise InvalidJobRequestError("project_root must be a path")
            wanted_project = os.path.realpath(os.fspath(project_root))
        project_hash = project_key(wanted_project) if wanted_project is not None else None
        self._maintain()
        candidates: dict[int, tuple[str, str, str]] = {}
        for kind in ("queued", "running", "final"):  # later kinds win a duplicate
            for name in self._store.entry_names(kind):
                entry = parse_entry(name)
                if entry is not None:
                    candidates[entry.seq] = (entry.job_id, entry.project, entry.state or kind)
        queued_seqs = sorted(seq for seq, (_, _, hint) in candidates.items() if hint == "queued")
        problems: list[JobProblem] = []
        jobs: list[JobStatus] = []
        next_cursor: str | None = None
        last_seq = 0
        for seq in sorted(candidates, reverse=True):
            if cursor is not None and seq >= cursor:
                continue
            job_id, project, hint = candidates[seq]
            if project_hash is not None and project != project_hash:
                continue
            if wanted is not None and not self._may_match(hint, wanted):
                continue
            if len(jobs) >= page:
                next_cursor = str(last_seq)  # another candidate follows this page
                break
            try:
                status = self._status(
                    job_id,
                    log_lines=log_lines,
                    queue_position=bisect.bisect_left(queued_seqs, seq) + 1,
                )
            except UnknownJobError:
                continue  # deleted while listing
            except JobError as exc:
                problems.append(JobProblem(job_id=job_id, error=error_info(exc)))
                continue
            if wanted is not None and status.state not in wanted:
                continue
            if wanted_project is not None and status.project_root != wanted_project:
                continue
            jobs.append(status)
            last_seq = seq
        return JobListing(jobs=tuple(jobs), problems=tuple(problems), next_cursor=next_cursor)

    @staticmethod
    def _may_match(hint: str, wanted: frozenset[str]) -> bool:
        if hint == "running":  # the running directory holds starting jobs too
            return bool(wanted & {"starting", "running"})
        return hint in wanted

    # ------------------------------------------------------------------ control

    @_guarded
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
        _check_text(job_id, "job_id")
        with self._lock_guard, self._store.lock():
            record = self._store.read_record(job_id)
            state = self._store.reconcile_locked(job_id, now=self._now)
            paths = self._store.paths(job_id)
            if state.state == "queued":
                self._store.write_state(
                    job_id,
                    state.model_copy(
                        update={
                            "state": "cancelled",
                            "finished_utc": self._now(),
                            "cancel_mode": "before_start",
                        }
                    ),
                    record,
                )
            elif state.state in ("starting", "running") and not paths.cancel_marker.exists():
                write_text(
                    paths.cancel_marker,
                    CancelFile(requested_utc=self._now()).model_dump_json(),
                    durable=False,
                )
        return self.status(job_id)

    @_guarded
    def result(self, job_id: str) -> JobOutcome:
        """The final outcome: the operation's result model as JSON for a succeeded job, the
        error for a failed one, neither for a cancelled one.

        Raises:
            JobNotFinishedError: the job is still queued or running; use :meth:`wait`.
            UnknownJobError: no such job.
            CorruptJobStateError: a succeeded job's result file is damaged.
        """
        _check_text(job_id, "job_id")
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
        final_state = cast("Literal['succeeded', 'failed', 'cancelled']", status.state)
        return JobOutcome(
            job_id=job_id,
            operation=status.operation,
            state=final_state,
            result=result,
            error=status.error,
            project_root=status.project_root,
            output_dir=status.output_dir,
            output_path=status.output_path,
            outputs_partial=status.outputs_partial,
        )

    @_guarded
    def wait(
        self, job_id: str, timeout_s: float = 30.0, *, poll_interval_s: float = 0.05
    ) -> WaitResult:
        """Wait until the job is final or ``timeout_s`` seconds have passed.

        A timeout is not an error: ``timed_out`` is true and ``status`` is the latest status.
        Interfaces should call this with a short timeout (seconds) and let the caller call
        again, never block for the length of a job. Has the side effects of :meth:`status`.

        Raises:
            InvalidJobRequestError: a negative or non-numeric timeout, or a non-positive poll
                interval.
            UnknownJobError: no such job.
        """
        _check_text(job_id, "job_id")
        timeout = _check_number(timeout_s, "timeout_s", minimum=0, exclusive=False)
        poll = _check_number(poll_interval_s, "poll_interval_s", minimum=0, exclusive=True)
        deadline = self._monotonic() + timeout
        while True:
            status = self.status(job_id)
            if status.is_terminal:
                return WaitResult(timed_out=False, status=status)
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                return WaitResult(timed_out=True, status=status)
            self._sleep(min(poll, remaining))

    # ------------------------------------------------------------------ cleanup

    @_guarded
    def delete(self, job_id: str) -> None:
        """Remove a job that has ended (its record, state, log and result). Files the job wrote
        into its output directory are never touched.

        Raises:
            JobNotFinishedError: the job is queued, starting or running (cancel it first).
            UnknownJobError: no such job.
        """
        _check_text(job_id, "job_id")
        with self._lock_guard, self._store.lock():
            self._store.delete_locked(job_id)

    @_guarded
    def prune(self, older_than_s: float, states: Collection[str] | None = None) -> PruneResult:
        """Delete jobs that ended at least ``older_than_s`` seconds ago, in ``states`` (default
        all final states). Output directories are never touched. Cost: one state read per
        final job in the chosen states.

        Raises:
            InvalidJobRequestError: a negative age, or a state that is not final.
        """
        age = _check_number(older_than_s, "older_than_s", minimum=0, exclusive=False)
        wanted = _check_states(states, _FINAL_STATES) or frozenset(_FINAL_STATES)
        cutoff = self._now() - timedelta(seconds=age)
        victims: list[tuple[int, str]] = []
        for name in self._store.entry_names("final"):
            entry = parse_entry(name)
            if entry is None or entry.state not in wanted:
                continue
            try:
                finished = self._store.read_state(entry.job_id).finished_utc
            except JobError:
                continue
            if finished is not None and finished <= cutoff:
                victims.append((entry.seq, entry.job_id))
        deleted: list[str] = []
        for _, job_id in sorted(victims, reverse=True):
            with self._lock_guard, self._store.lock(), contextlib.suppress(JobError):
                self._store.delete_locked(job_id)
                deleted.append(job_id)
        return PruneResult(deleted=tuple(deleted))

    @_guarded
    def rebuild_index(self) -> int:
        """Rebuild the queued/running/final indexes from the job directories (after a manual
        change to the directory); returns the number of jobs indexed. O(number of jobs)."""
        return self._store.rebuild_index()
