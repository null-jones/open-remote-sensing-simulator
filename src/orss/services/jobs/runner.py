"""The job runner: submit, status, progress, cancel, result, list, wait, delete and prune.

State lives in a jobs directory (see :mod:`orss.services.jobs._layout`), not in the process, so
any process that opens the same directory sees and controls the same jobs. Workers are
detached interpreters started with ``python -m`` (the ``spawn`` model: nothing is inherited
from the submitting process), so a job survives the process that submitted it. See
``docs/guides/jobs.md``.

Thread safety: a :class:`JobRunner` may be shared by threads (an HTTP server's thread pool).
Every state change happens under the directory's ``flock``, taken on a descriptor of its own per
call, so threads exclude each other exactly as processes do; a ``threading`` lock additionally
serialises the runner's own critical sections. Nothing sleeps while holding either lock.

Errors: a public method raises a :class:`~orss.errors.JobError` for a bad argument or a failed
operation of the runner, ``JobStorageError`` for an operating-system failure, and the project
store's own error (``ProjectNotFoundError``, ``InvalidProjectError``) for a project slug it
refuses. A programming error (``TypeError``, ``ValueError``, a pydantic ``ValidationError``, ...
raised by the runner's own code or by an operation's estimator) is **not** turned into a client
error: it propagates, and an adapter answers it with an internal error. Hostile input is refused
by explicit checks where it is parsed (see :func:`orss.services.jobs._text.json_shape_problem`).

Complexity (``n`` jobs in the directory, ``q`` queued, ``r`` running, ``k`` page size):
``submit`` O(r) file reads plus O(1) writes (no scan of the queue); ``status`` O(r) reads, plus
O(q) *file names* (not reads) for a queued job's position; ``list_jobs`` O(n) file names plus
O(k) reads; ``cancel`` O(r); ``delete`` O(1); ``prune`` O(final jobs) reads. See
``docs/development/jobs-internals.md``.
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
import shutil
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, cast

from pydantic import BaseModel, JsonValue, ValidationError

from orss import _os
from orss._fsutil import read_untrusted
from orss.errors import (
    CorruptJobStateError,
    IdempotencyConflictError,
    InvalidCursorError,
    InvalidJobParametersError,
    InvalidJobRequestError,
    InvalidProjectError,
    JobError,
    JobNotFinishedError,
    JobStorageError,
    OrssError,
    PreviewNotAvailableError,
    ProductError,
    ProjectBusyError,
    ProjectError,
    UnknownJobError,
    UnsafeJobOutputError,
)
from orss.services._common import check_flag, check_page_limit, decode_cursor, encode_cursor
from orss.services.jobs import _store as _store_module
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
from orss.services.jobs._store import MAX_PROBLEMS, JobStore, parse_entry
from orss.services.jobs._text import (
    escape_text,
    find_nonfinite,
    has_control_characters,
    json_shape_problem,
)
from orss.services.jobs.models import (
    TERMINAL_STATES,
    CostEstimate,
    FieldIssue,
    JobDetails,
    JobErrorInfo,
    JobInput,
    JobListing,
    JobLog,
    JobOutcome,
    JobProgress,
    JobStatus,
    OperationInfo,
    Problem,
    PruneResult,
    WaitResult,
    utc_now,
)
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry, ResolvedOperation
from orss.services.settling import wait_for_data

if TYPE_CHECKING:
    from orss.services.projects import DeleteResult, Workspace

__all__ = [
    "DEFAULT_LIST_LIMIT",
    "DEFAULT_LOG_LINES",
    "MAX_CONCURRENT_LIMIT",
    "MAX_INPUTS",
    "MAX_LABEL_CHARS",
    "MAX_LIST_LIMIT",
    "MAX_WAIT_S",
    "MIN_POLL_INTERVAL_S",
    "WORKSPACE_JOBS_DIR",
    "JobRunner",
    "delete_project",
]

DEFAULT_LOG_LINES = 20
"""Log lines returned by :meth:`JobRunner.status` unless asked otherwise."""
DEFAULT_LIST_LIMIT = 50
"""Page size of :meth:`JobRunner.list_jobs` unless asked otherwise."""
MAX_LIST_LIMIT = 1000
MAX_WAIT_S = 60.0
"""Longest ``wait(timeout_s)``: an adapter's request must not outlive its own timeout."""
MIN_POLL_INTERVAL_S = 0.05
"""Shortest ``wait`` poll interval: each poll takes the directory lock."""
MAX_CONCURRENT_LIMIT = 64
MAX_PRUNE_AGE_S = 1000 * 365.25 * 86400.0
_MAX_PATH_CHARS = 4096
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

_CURSOR_SCOPE: Final = "jobs"
_QUEUE_CAP = 2**40
"""A queued job's ``change_counter`` includes ``_QUEUE_CAP - queue_position`` (every other job
includes ``_QUEUE_CAP``), so a job moving up the queue, and then starting, only increases it."""


def _new_job_id() -> str:
    return "job-" + secrets.token_hex(6)


def _guarded[F: Callable[..., Any]](method: F) -> F:
    """Make a public method turn operating-system failures into ``JobStorageError``.

    Only ``OSError`` (and a link or directory in the way, ``ProductError``) is converted. A bad
    argument is refused by the method's own explicit checks with ``InvalidJobRequestError``; a
    ``TypeError``, ``ValueError`` or pydantic error that gets this far is a bug in the runner or
    in an operation's estimator and propagates, so that an adapter reports it as an internal
    error instead of blaming the client."""

    @functools.wraps(method)
    def wrapper(self: "JobRunner", *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except JobError:
            raise
        except (OSError, ProductError) as exc:  # ProductError: a link or directory in the way
            reason = f"{type(exc).__name__}: {self._scrub_for(None).text(escape_text(exc, 500))}"
            raise JobStorageError(
                f"{method.__name__}() could not use the jobs directory: {reason}. Check that it "
                "exists, is writable and has free space",
                details={"os_error": reason},
            ) from exc

    return cast("F", wrapper)


def _show(value: object) -> str:
    """``value`` as a short, escaped text for an error message."""
    return escape_text(repr(value), 80)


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
            f"{name} must be a number of seconds, got {type(value).__name__} {_show(value)}"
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
        raise InvalidJobRequestError(f"{name} must be a finite number {bound}, got {_show(value)}")
    return number


def _check_int(value: object, name: str, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidJobRequestError(f"{name} must be an integer, got {_show(value)}")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"at least {minimum}" + (f" and at most {maximum}" if maximum is not None else "")
        raise InvalidJobRequestError(f"{name} must be {bound}, got {_show(value)}")
    return value


def _check_states(states: object, allowed: Sequence[str]) -> frozenset[str] | None:
    if states is None:
        return None
    if isinstance(states, str) or not isinstance(states, Collection):
        raise InvalidJobRequestError(
            f"states must be a collection of state names such as ['queued', 'running'], "
            f"got {_show(states)}",
            valid=allowed,
        )
    for item in states:
        if not isinstance(item, str):
            raise InvalidJobRequestError(
                f"states must contain only text, got {_show(item)}", valid=allowed
            )
    wanted = frozenset(states)
    bad = sorted(wanted - set(allowed))
    if bad:
        raise InvalidJobRequestError(
            f"unknown job state(s) {bad}; valid states: {', '.join(allowed)}", valid=allowed
        )
    return wanted


def _document_kinds() -> str:
    """The kinds of project document, as a list in a sentence."""
    from orss.services.projects.models import KIND_DIRECTORIES

    *first, last = KIND_DIRECTORIES
    return f"{', '.join(first)} or {last}"


def _decode_cursor(cursor: object) -> int:
    """The sequence number inside an opaque ``cursor`` of :meth:`JobRunner.list_jobs`."""
    position = decode_cursor(cursor, _CURSOR_SCOPE)
    if not isinstance(position, int) or position < 0:
        raise InvalidCursorError("cursor must be the next_cursor of a previous listing")
    return position


class _Scrub:
    """Replaces the absolute paths a job knows by placeholders (``<output>``, ``<project>``,
    ``<jobs>``, ``<workspace>``), longest first, in the texts of a client-facing view."""

    def __init__(self, pairs: Iterable[tuple[str | None, str]]) -> None:
        unique = {needle: name for needle, name in pairs if needle and len(needle) > 1}
        self._pairs = sorted(unique.items(), key=lambda item: len(item[0]), reverse=True)

    def text(self, value: str) -> str:
        for needle, name in self._pairs:
            value = _os.replace_path(value, needle, name)
        return value

    def json(self, value: JsonValue) -> JsonValue:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.json(item) for item in value]
        if isinstance(value, dict):
            return {key: self.json(item) for key, item in value.items()}
        return value

    def error(self, info: JobErrorInfo | None) -> JobErrorInfo | None:
        if info is None:
            return None
        return info.model_copy(
            update={
                "message": self.text(info.message),
                "detail": None if info.detail is None else self.text(info.detail),
                "details": {key: self.json(item) for key, item in info.details.items()},
                "field_errors": tuple(
                    FieldIssue(path=f.path, message=self.text(f.message), code=f.code)
                    for f in info.field_errors
                ),
            }
        )


class _ProjectInfo(NamedTuple):
    root: str | None
    area: Area | None
    inputs: tuple[JobInput, ...]
    project_id: str | None


def _estimate_of(op: ResolvedOperation, instance: BaseModel, *run: object) -> CostEstimate | None:
    """The estimator's answer. An estimator is the operation author's code: whatever it raises
    (including a pydantic error for an invalid ``CostEstimate``) is the author's bug and
    propagates; a wrong return type is one too. The estimator of an operation that
    ``needs_run`` is also given the project's root and the pinned inputs at submit."""
    if op.estimator is None:
        return None
    estimate = op.estimator(instance, *run)
    if not isinstance(estimate, CostEstimate):
        raise TypeError(
            f"the cost estimator of {op.spec.name!r} must return a CostEstimate, got "
            f"{type(estimate).__name__}"
        )
    return estimate


def _touch(marker: Path) -> None:
    """Set ``marker``'s time of change to now, creating it; best effort, and never through a
    link."""
    with contextlib.suppress(OSError):
        _os.touch(marker)


def _admit(
    op: ResolvedOperation, instance: BaseModel, estimate: CostEstimate | None, root: str | None
) -> None:
    """The operation's own refusal of a job that is too costly to start unasked."""
    if op.admission is not None:
        op.admission(instance, estimate, root)


class JobRunner:
    """Runs registered operations as jobs in worker processes.

    Args:
        jobs_dir: directory holding all job state (created if missing). Runners in different
            processes may share it. A directory written by an older version of ORSS is
            refused.
        max_concurrent: jobs running at once (1 to 64); further jobs wait in the queue, oldest
            first. Stored in the jobs directory so that every runner and supervisor agrees:
            giving a value changes the stored one, omitting it uses the stored one (2 for a new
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
            if max_concurrent is not None:
                _check_int(
                    max_concurrent, "max_concurrent", minimum=1, maximum=MAX_CONCURRENT_LIMIT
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
                    raise InvalidJobRequestError(f"{label} must be callable, got {_show(fn)}")
            self._store = JobStore(jobs_dir)
            if max_concurrent is not None:
                self._store.set_max_concurrent(max_concurrent)
        except OSError as exc:
            raise JobStorageError(
                f"cannot use the jobs directory {_show(str(jobs_dir))}: {exc}",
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
        ``submit(project=<slug>)`` and ``list_jobs(project=<slug>)``.

        This is the way an HTTP API or MCP server makes a runner: a client then names projects
        by slug only, and no client-supplied path reaches the file system. Such a runner
        **refuses** ``project_root`` and ``output_dir`` (in ``submit``) and ``project_root`` (in
        ``list_jobs``) with ``InvalidJobRequestError``, so an adapter that forwards every
        argument it receives cannot be talked into a path. The jobs directory is not a project
        slug (it starts with a dot), so ``Workspace.list`` never shows it.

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
                f"jobs_dir_name {_show(jobs_dir_name)} must be a dot and a plain name such as "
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
        """Absolute path of the jobs directory (for the code that runs the server)."""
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
                f"the clock must return a timezone-aware datetime, got {_show(value)}"
            )
        return value.astimezone(UTC)

    # ------------------------------------------------------------------ operations

    @_guarded
    def operations(self) -> tuple[OperationInfo, ...]:
        """The registered operations with their parameter and result schemas."""
        return self._registry.infos()

    @_guarded
    def estimate(
        self,
        operation: str,
        parameters: Mapping[str, object] | BaseModel | None = None,
        *,
        project_root: str | os.PathLike[str] | None = None,
        run_name: str | None = None,
    ) -> CostEstimate | None:
        """Estimated time and disk of a job, or ``None`` if the operation has no estimator.

        Validates the parameters exactly as :meth:`submit` does. The estimator is the
        operation author's code: if it raises, that is a bug in the operation and the exception
        propagates (an adapter answers it as an internal error, never as a client error).

        With ``project_root`` and ``run_name``, an operation that simulates a run is told which
        one, as at submit; without them it can give only an order of magnitude.

        Raises:
            UnknownOperationError, InvalidJobParametersError: as for :meth:`submit`.
            InvalidJobRequestError: ``operation`` is not text, or the run cannot be pinned.
        """
        _check_text(operation, "operation")
        op = self._registry.get(operation)
        instance, _ = self._validate_parameters(op, parameters)
        if op.spec.estimate_reads_project and project_root is not None:
            found = self._check_project(project_root, None, (), None)
            return _estimate_of(op, instance, found.root, found.inputs)
        if project_root is None or run_name is None or not op.spec.needs_run:
            return _estimate_of(op, instance)
        found = self._check_project(project_root, None, (), run_name)
        return _estimate_of(op, instance, found.root, found.inputs)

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
        hostile = json_shape_problem(data)
        if hostile is not None:
            raise InvalidJobParametersError(
                f"parameters for operation {name!r} are refused: {hostile}. Give plain, "
                "shallow data",
                field_errors=[("parameters", hostile)],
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
                is written. NaN and infinite numbers are refused, as are nesting deeper than
                32 levels, more than 100,000 values and integers of more than 256 bits; the
                serialised job record (parameters included) is limited to 512 KiB.
            project: the slug of the project the job belongs to, resolved with
                ``Workspace.path`` (needs a runner made by :meth:`for_workspace`). This is what
                an HTTP or MCP adapter passes. Exclusive with ``project_root``; the rest is as
                for ``project_root``. An unknown slug raises the project store's own
                ``ProjectNotFoundError`` (code ``project_not_found``), an invalid one
                ``InvalidProjectError``.
            project_root: library use only (a runner made by :meth:`for_workspace` refuses
                it): the project the job belongs to (validated as a project). The job's
                output directory is ``<project_root>/<area>/<job_id>``, computed with
                ``resolve_in_project`` at submit and again in the worker immediately before
                it creates the directory; a symbolic link anywhere on the way refuses the job.
            area: ``"outputs"`` (default) or ``"cache"``; needs a project.
            output_dir: library use only (a runner made by :meth:`for_workspace` refuses it),
                and only for a job without a project: the directory the operation writes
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
                job, whatever has become of it, even a finished job that wrote into an
                ``output_dir`` which is no longer empty; the same key with a different request
                raises ``IdempotencyConflictError``. The request is the operation, parameters,
                inputs, project (and its id), area, output directory, ``label`` and
                ``cancel_grace_s``.
            label: free text (up to 200 characters, no control characters) to recognise the job.
            cancel_grace_s: seconds between a cancel request and terminating the worker (above
                0, at most seven days); the runner's default when omitted.

        Returns:
            The job's status (``queued``, or ``starting``/``running`` if it started at once).

        Raises:
            UnknownOperationError: no such operation (lists the registered ones).
            InvalidJobParametersError: the parameters are invalid (names each field path).
            InvalidJobRequestError: another argument is invalid (wrong type, bad project,
                missing input revision, a raw path given to a workspace runner, ...).
            orss.errors.ProjectError: ``project`` is not a valid slug or names no project.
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
            (op.spec.cancel_grace_s or self._default_grace_s)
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
                f"idempotency_key {_show(idempotency_key)} is invalid: use 1-128 characters "
                "from A-Z a-z 0-9 . _ : -, starting with a letter or digit"
            )
        if area is not None and area not in ("outputs", "cache"):
            raise InvalidJobRequestError(
                f"area must be 'outputs' or 'cache', got {_show(area)}",
                valid=("outputs", "cache"),
            )
        if self._workspace is not None and (project_root is not None or output_dir is not None):
            raise InvalidJobRequestError(
                "this runner belongs to a workspace and takes projects by slug only: pass "
                "project=<slug>, not project_root or output_dir (a path from a client is never "
                "used)",
                field_errors=[
                    ("project_root" if project_root is not None else "output_dir", "not accepted")
                ],
            )
        slug: str | None = None
        if project is not None:
            if project_root is not None:
                raise InvalidJobRequestError(
                    "give project (a slug in the workspace) or project_root (a directory), not both"
                )
            project_root = self._project_path(project)
            slug = project
        if project_root is not None and output_dir is not None:
            raise InvalidJobRequestError(
                "give project or project_root (the output goes to <project>/<area>/<job_id>) or "
                "output_dir (a job without a project), not both"
            )
        if project_root is None and (area is not None or inputs or run_name is not None):
            raise InvalidJobRequestError("area, inputs and run_name need project or project_root")
        found = self._check_project(project_root, area, inputs, run_name, slug=slug)
        if op.spec.needs_dataset:
            found = found._replace(inputs=self._dataset_input(found, data.get("dataset")))
        root, area_name, job_inputs = found.root, found.area, found.inputs
        if op.spec.needs_run and not any(i.kind == "run" for i in job_inputs):
            raise InvalidJobRequestError(
                f"operation {operation!r} simulates one run of a project: give project and "
                "run_name",
                field_errors=[("run_name", "required")],
            )
        free_dir = self._check_free_dir(output_dir, check_empty=False)
        # the estimate and the worker read the environment, which a starting server may still
        # be filling
        wait_for_data()
        reads_documents = (
            op.spec.needs_run or op.spec.needs_dataset or op.spec.estimate_reads_project
        )
        estimate = _estimate_of(op, instance, *((root, job_inputs) if reads_documents else ()))
        _admit(op, instance, estimate, root)
        if op.preflight is not None and root is not None and job_inputs:
            op.preflight(instance, root, job_inputs)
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
                    # left out when unset, so that requests made before it existed still match
                    "operation": op.spec.model_dump(
                        mode="json",
                        exclude={
                            name
                            for name in (
                                "one_at_a_time",
                                "estimate_reads_project",
                                "cancel_grace_s",
                                "preflight",
                            )
                            if not getattr(op.spec, name)
                        },
                    ),
                    "parameters": data,
                    "inputs": [i.model_dump() for i in job_inputs],
                    "project_root": root,
                    "project_id": found.project_id,
                    "area": area_name,
                    "output_dir": free_dir,
                    "label": label,
                    "cancel_grace_s": grace,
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
            if free_dir is not None:
                # After the key lookup: a finished job's directory is no longer empty, and
                # repeating its request must return the job, not complain.
                check_free_output_dir(Path(free_dir), self._store.root, check_empty=True)
            job_id = self._id_factory()
            paths = self._store.paths(job_id)
            if paths.directory.exists():
                raise InvalidJobRequestError(
                    f"a job with id {_show(job_id)} already exists; ids must be unique"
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
                project=slug,
                project_id=found.project_id,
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
                if idempotency_key is not None:
                    # The key first, while the job directory does not exist yet: a crash at any
                    # later step then leaves either no job (the key points at nothing, which a
                    # lookup treats as free) or a job that holds its key. Never a job without
                    # its key, which would let a retry create a second one.
                    write_text(self._store.idempotency_file(root, idempotency_key), job_id)
                # The index entry before the job: a crash then leaves an entry without a job
                # (removed when seen), never a job that no index knows.
                self._store.place_entry(record, "queued")
                _os.rename(staging, paths.directory)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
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
                f"idempotency key {_show(key)} was already used by job {existing!r} for a "
                "different request (operation, parameters, inputs, project, output location, "
                "label or cancel grace differ). Use a new key for a new request, or repeat the "
                "original request to get that job",
                details={"existing_job_id": existing, "idempotency_key": key},
            )
        return existing

    def _project_path(self, project: object) -> Path:
        """The directory of project ``project`` (a slug) in this runner's workspace.

        The project store's own errors for a slug it refuses propagate (``project_not_found``,
        ``invalid_project``): an adapter maps them like any other project call."""
        if self._workspace is None:
            raise InvalidJobRequestError(
                "project (a slug) needs a runner made with JobRunner.for_workspace(workspace); "
                "this runner has no workspace. Use project_root with a directory instead"
            )
        try:
            return self._workspace.path(project)  # type: ignore[arg-type]
        except ProductError as exc:  # a symbolic link where the project should be
            raise InvalidJobRequestError(
                f"project {escape_text(project, 100)!r} is not usable: {escape_text(exc, 300)}",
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
        *,
        slug: str | None = None,
    ) -> _ProjectInfo:
        if project_root is None:
            return _ProjectInfo(None, None, (), None)
        if not isinstance(project_root, str | os.PathLike):
            raise InvalidJobRequestError(
                f"project_root must be a path, got {type(project_root).__name__}"
            )
        from orss.services.projects import get_document, open_project

        shown = f"project {slug!r}" if slug is not None else f"project_root {_show(project_root)}"
        try:
            summary = open_project(os.fspath(project_root))
        except OrssError as exc:
            raise InvalidJobRequestError(
                f"{shown} is not usable as a project: {escape_text(exc, 500)}"
            ) from exc
        root = os.path.realpath(summary.root)
        area_name = cast("Area", area or "outputs")
        if isinstance(inputs, str | bytes | Mapping) or not isinstance(inputs, Iterable):
            raise InvalidJobRequestError("inputs must be a list of {kind, name, revision_id} items")
        pinned: list[JobInput] = [] if run_name is None else self._run_inputs(root, run_name)
        for index, item in enumerate(inputs):
            if len(pinned) >= MAX_INPUTS:
                raise InvalidJobRequestError(f"at most {MAX_INPUTS} inputs are allowed")
            if not isinstance(item, JobInput | Mapping):
                raise InvalidJobRequestError(
                    f"invalid input: inputs[{index}] must be a JobInput or a mapping with kind, "
                    f"name and revision_id, got {type(item).__name__}",
                    field_errors=[(f"inputs[{index}]", "expected a mapping")],
                )
            try:
                parsed = item if isinstance(item, JobInput) else JobInput.model_validate(dict(item))
            except ValidationError as exc:
                detail = "; ".join(
                    f"inputs[{index}].{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                    for e in exc.errors()
                )
                raise InvalidJobRequestError(
                    f"invalid input: {detail}. Give kind ({_document_kinds()}), "
                    "name and the 64-hex-digit revision_id",
                    field_errors=[(f"inputs[{index}]", detail)],
                ) from exc
            try:
                found = get_document(root, parsed.kind, parsed.name, parsed.revision_id)
            except OrssError as exc:
                raise InvalidJobRequestError(
                    f"input {parsed.kind}/{escape_text(parsed.name, 100)} revision "
                    f"{parsed.revision_id[:12]}... does not exist in the project: "
                    f"{escape_text(exc, 500)}",
                    field_errors=[(f"inputs[{index}]", "no such revision")],
                ) from exc
            if found.revision.revision_id != parsed.revision_id:
                raise InvalidJobRequestError(
                    f"inputs[{index}].revision_id must be the full revision id of "
                    f"{parsed.kind}/{escape_text(parsed.name, 100)}",
                    field_errors=[(f"inputs[{index}].revision_id", "not a full revision id")],
                )
            if any(p.kind == parsed.kind and p.name == parsed.name for p in pinned):
                raise InvalidJobRequestError(
                    f"input {parsed.kind}/{escape_text(parsed.name, 100)} is listed twice; pin "
                    "one revision of it"
                )
            pinned.append(parsed)
        return _ProjectInfo(root, area_name, tuple(pinned), summary.project_id)

    @staticmethod
    def _dataset_input(found: _ProjectInfo, name: object) -> tuple[JobInput, ...]:
        """``found``'s inputs with the current revision of the dataset document pinned."""
        from orss.services.projects import get_document

        if found.root is None or not isinstance(name, str):
            raise InvalidJobRequestError(
                "this operation builds a dataset of a project: give project and the "
                "parameter dataset, the name of a saved dataset document",
                field_errors=[("parameters.dataset", "required")],
            )
        pinned = [i.name for i in found.inputs if i.kind == "dataset"]
        if pinned:
            if any(other != name for other in pinned):
                raise InvalidJobRequestError(
                    "the parameter dataset and the pinned input name different documents",
                    field_errors=[("parameters.dataset", "not the pinned dataset")],
                )
            return found.inputs
        try:
            head = get_document(found.root, "dataset", name).revision
        except OrssError as exc:
            raise InvalidJobRequestError(
                escape_text(exc, 500), field_errors=[("parameters.dataset", "not found")]
            ) from exc
        inputs = (*found.inputs, JobInput(kind="dataset", name=name, revision_id=head.revision_id))
        if any(i.kind == "scene" for i in inputs):
            return inputs
        return (*inputs, *JobRunner._site_input(found.root, name))

    @staticmethod
    def _site_input(root: str, name: str) -> tuple[JobInput, ...]:
        """The saved scene of a site dataset at its current revision, so that the job builds
        that one; nothing for another dataset, or one the job will refuse."""
        from orss.services.dataset_jobs import site_scene_input

        return site_scene_input(root, name)

    def _check_free_dir(self, output_dir: object, *, check_empty: bool) -> str | None:
        if output_dir is None:
            return None
        if not isinstance(output_dir, str | os.PathLike):
            raise InvalidJobRequestError(
                f"output_dir must be a path, got {type(output_dir).__name__}"
            )
        raw = os.fspath(output_dir)
        if not isinstance(raw, str) or not raw or "\x00" in raw or len(raw) > _MAX_PATH_CHARS:
            raise InvalidJobRequestError(
                f"output_dir must be a non-empty path of at most {_MAX_PATH_CHARS} characters, "
                f"got {_show(raw)}"
            )
        return str(
            check_free_output_dir(Path(raw).absolute(), self._store.root, check_empty=check_empty)
        )

    @staticmethod
    def _resolve_output(root: str, area: str, job_id: str) -> Path:
        from orss.services.projects import resolve_in_project

        try:
            return resolve_in_project(root, area, job_id)
        except OrssError as exc:
            raise UnsafeJobOutputError(
                f"the output location for job {job_id!r} in the project is unsafe: "
                f"{escape_text(exc, 500)}",
                details={"path": f"{area}/{job_id}"},
            ) from exc

    # ------------------------------------------------------------------ queries

    def _maintain_locked(self) -> None:
        self._store.maintain_locked(now=self._now)

    def _maintain(self) -> None:
        """Finish jobs whose workers vanished, start queued jobs that can run, and enforce
        deadlines. Waiting for a signalled worker to exit happens here *between* two passes,
        with no lock held: one slow call never stalls the other threads."""
        for _ in range(3):
            with self._lock_guard, self._store.lock():
                self._maintain_locked()
            awaiting = self._store.take_awaiting()
            if not awaiting:
                return
            deadline = time.monotonic() + _store_module.TERM_WAIT_S
            while time.monotonic() < deadline and any(
                self._store.is_alive(job_id) for job_id in awaiting
            ):
                time.sleep(0.02)

    def _queue_position(self, record: JobRecord) -> int:
        prefix = f"{record.seq:012d}"
        return 1 + sum(1 for name in self._store.entry_names("queued") if name < prefix)

    def _scrub_for(self, record: JobRecord | None) -> _Scrub:
        pairs: list[tuple[str | None, str]] = []
        if record is not None:
            pairs += [(record.output_dir, "<output>"), (record.project_root, "<project>")]
        root = self._store.root
        pairs += [(str(root), "<jobs>"), (os.path.realpath(root), "<jobs>")]
        if self._workspace is not None:
            pairs.append((str(self._workspace.root), "<workspace>"))
        return _Scrub(pairs)

    def _view(
        self,
        job_id: str,
        *,
        log_lines: int = DEFAULT_LOG_LINES,
        queue_position: int | None = None,
        state: StateFile | None = None,
        internal: bool = False,
    ) -> JobStatus:
        record = self._store.read_record(job_id)
        if state is None:
            state = self._store.read_state(job_id)
        paths = self._store.paths(job_id)
        scrub = _Scrub(()) if internal else self._scrub_for(record)
        warnings: list[str] = [scrub.text(note) for note in state.notes]
        progress_file, warning = self._store.read_progress(job_id)
        if warning:
            warnings.append(scrub.text(warning))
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
            warnings.append(f"the log file cannot be read: {escape_text(exc.strerror or exc, 200)}")
        if log_lines > 0 and log_size:
            try:
                log_tail = tuple(
                    scrub.text(escape_text(line, 500)) for line in tail_lines(paths.log, log_lines)
                )
            except OSError as exc:
                warnings.append(
                    f"the log file cannot be read: {escape_text(exc.strerror or exc, 200)}"
                )
        if state.state == "queued" and queue_position is None:
            queue_position = self._queue_position(record)
        cancel_marker = paths.cancel_marker.exists()
        queue_part = (
            _QUEUE_CAP - queue_position
            if state.state == "queued" and queue_position is not None
            else _QUEUE_CAP
        )
        shared: dict[str, Any] = {
            "job_id": job_id,
            "operation": record.operation.name,
            "label": record.label,
            "state": state.state,
            "submitted_utc": record.submitted_utc,
            "started_utc": state.started_utc,
            "finished_utc": state.finished_utc,
            "project": record.project,
            "project_id": record.project_id,
            "area": record.area,
            "output_path": record.output_path,
            "inputs": record.inputs,
            "idempotency_key": record.idempotency_key,
            "outputs_partial": state.outputs_partial,
            "change_counter": state.revision
            + (progress_file.sequence if progress_file else 0)
            + log_size
            + (1 if cancel_marker else 0)
            + queue_part,
            "cancel_requested": state.state in ("starting", "running") and cancel_marker,
            "cancel_mode": state.cancel_mode,
            "progress": progress,
            "log_tail": log_tail,
            "error": scrub.error(state.error),
            "cost_estimate": record.cost_estimate,
            "queue_position": queue_position if state.state == "queued" else None,
            "exit_code": state.exit_code,
            "warnings": tuple(warnings),
        }
        if internal:
            return JobDetails(
                **shared,
                project_root=record.project_root,
                output_dir=record.output_dir,
                supervisor_pid=state.supervisor_pid,
                worker_pid=state.worker_pid,
            )
        return JobStatus(**shared)

    def _status(
        self,
        job_id: str,
        *,
        log_lines: int = DEFAULT_LOG_LINES,
        queue_position: int | None = None,
        state: StateFile | None = None,
    ) -> JobStatus:
        return self._view(job_id, log_lines=log_lines, queue_position=queue_position, state=state)

    @_guarded
    def status(self, job_id: str, *, log_lines: int = DEFAULT_LOG_LINES) -> JobStatus:
        """Current state, progress (fraction, stage text), a log tail of ``log_lines`` lines
        and, for a final job, its error.

        **Side effects.** This is not a pure read: under the directory lock it first finishes
        jobs whose worker vanished (``failed`` with ``worker_crashed``, or the outcome the
        operation wrote), signals the worker of a cancelled job whose supervisor is gone and
        whose grace period has passed (and, with no lock held, waits a few seconds for it to
        exit), and starts queued jobs that can run (spawning worker processes). An HTTP
        adapter may call it from a ``GET`` handler: the effects are idempotent bookkeeping,
        and polling keeps the queue moving. ``list_jobs`` and ``wait`` do the same.

        Raises:
            UnknownJobError: no such job (lists recent ids).
            CorruptJobStateError: the job's state files are damaged (the message names the file).
        """
        _check_text(job_id, "job_id")
        _check_int(log_lines, "log_lines", minimum=0, maximum=1000)
        self._maintain()
        return self._status(job_id, log_lines=log_lines)

    @_guarded
    def preview_files(self, job_id: str) -> tuple[str, bytes] | None:
        """The state (JSON) and picture (PNG) a running job last published with
        :meth:`~orss.services.jobs.context.ProgressReporter.publish_preview`; None if there is
        none (nothing published, or the job has ended).

        Raises:
            UnknownJobError: no such job.
            PreviewNotAvailableError: the state or the picture is too large to be read.
        """
        _check_text(job_id, "job_id")
        paths = self._store.require_job(job_id)
        # an ended job keeps no mark: its pictures are gone
        if self.status(job_id, log_lines=0).state in ("starting", "running"):
            _touch(paths.preview_asked)
        limits = (
            (paths.preview_state, "preview state", 4 << 20),
            (paths.preview_image, "preview picture", 32 << 20),
        )
        for path, what, limit in limits:
            with contextlib.suppress(OSError):
                if (size := path.lstat().st_size) > limit:
                    raise PreviewNotAvailableError(
                        f"the {what} of job {job_id!r} is {size} bytes, more than the "
                        f"{limit} that are served; the run is not affected"
                    )
        try:
            state, image = (read_untrusted(*item) for item in limits)
        except ProductError:  # missing, or not a file this could have written
            return None
        return state.decode("utf-8", errors="replace"), image

    @_guarded
    def parameters(self, job_id: str) -> Mapping[str, JsonValue]:
        """The parameters the job was submitted with, as validated.

        Raises:
            UnknownJobError: no such job.
        """
        _check_text(job_id, "job_id")
        return dict(self._store.read_record(job_id).parameters)

    @_guarded
    def read_log(self, job_id: str, offset: int = 0) -> JobLog:
        """The log lines of ``job_id`` from byte ``offset``, at most 64 KiB at a time.

        Only whole lines are returned while the job runs, so a line still being written comes
        complete on a later call. ``status().log_tail`` has the last lines only; this reads all.

        Raises:
            UnknownJobError: no such job.
            InvalidJobRequestError: a negative or non-integer offset.
        """
        _check_text(job_id, "job_id")
        _check_int(offset, "offset", minimum=0)
        status = self.status(job_id, log_lines=0)
        scrub = self._scrub_for(self._store.read_record(job_id))
        window = 1 << 16
        try:
            with self._store.paths(job_id).log.open("rb") as handle:
                size = handle.seek(0, os.SEEK_END)
                start = min(offset, size)
                handle.seek(start)
                data = handle.read(window)
        except FileNotFoundError:
            start, size, data = 0, 0, b""
        ended = status.state in TERMINAL_STATES and start + len(data) >= size
        end = data.rfind(b"\n") + 1
        if (end == 0 and (ended or len(data) == window)) or ended:  # an unfinished or enormous line
            end = len(data)
        pieces = data[:end].split(b"\n")
        if pieces and not pieces[-1]:
            pieces.pop()
        return JobLog(
            job_id=job_id,
            offset=start,
            next_offset=start + end,
            lines=tuple(
                scrub.text(escape_text(piece.rstrip(b"\r").decode("utf-8", "replace"), 500))
                for piece in pieces
            ),
            complete=status.state in TERMINAL_STATES and start + end >= size,
        )

    @_guarded
    def inspect(self, job_id: str, *, log_lines: int = DEFAULT_LOG_LINES) -> JobDetails:
        """The internal view of a job (:class:`JobDetails`): :meth:`status` plus the absolute
        ``project_root`` and ``output_dir``, the process ids and the error texts as stored.
        For the code that runs the server, tests and operators; **never return it to a
        client**."""
        _check_text(job_id, "job_id")
        _check_int(log_lines, "log_lines", minimum=0, maximum=1000)
        self._maintain()
        return cast("JobDetails", self._view(job_id, log_lines=log_lines, internal=True))

    @_guarded
    def list_jobs(
        self,
        *,
        project: str | None = None,
        project_root: str | os.PathLike[str] | None = None,
        states: Collection[str] | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
        log_lines: int = 0,
    ) -> JobListing:
        """One page of jobs, most recently submitted first.

        Args:
            project: only jobs of the project with this slug (needs a runner made by
                :meth:`for_workspace`). An unknown slug raises ``ProjectNotFoundError``
                (``project_not_found``): a project that was deleted has no listing by slug.
            project_root: library use only (a workspace runner refuses it): only jobs of this
                project directory.
            states: only jobs in these states (``queued``, ``starting``, ``running``,
                ``succeeded``, ``failed``, ``cancelled``).
            limit: page size, 1 to 1000 (default 50).
            cursor: the ``next_cursor`` of the previous page (opaque).
            log_lines: log lines to include per job (default none).

        A job directory or index entry that cannot be used is reported in ``problems`` instead
        of failing the listing. ``next_cursor`` is ``None`` and ``has_more`` false on the last
        page; ``total`` is given for an unfiltered listing. Cost: O(number of jobs) file names
        and O(limit) file reads. Has the side effects of :meth:`status`.

        Raises:
            InvalidJobRequestError: an unknown state name (the message lists the valid ones), a
                ``limit`` outside 1 to 1000, a malformed ``project_root``, or
                both ``project`` and ``project_root``.
            orss.errors.InvalidCursorError: ``cursor`` is not one this listing gave.
            orss.errors.ProjectError: ``project`` is not a valid slug or names no project.
        """
        wanted = _check_states(states, _ALL_STATES)
        try:
            check_page_limit(limit)
        except InvalidProjectError as exc:
            raise InvalidJobRequestError(str(exc)) from None
        _check_int(log_lines, "log_lines", minimum=0, maximum=1000)
        after_seq = _decode_cursor(cursor) if cursor is not None else None
        if project is not None and project_root is not None:
            raise InvalidJobRequestError("give project (a slug) or project_root, not both")
        if project_root is not None and self._workspace is not None:
            raise InvalidJobRequestError(
                "this runner belongs to a workspace and lists by project slug: pass "
                "project=<slug>, not project_root",
                field_errors=[("project_root", "not accepted")],
            )
        wanted_project: str | None = None
        if project is not None:
            wanted_project = os.path.realpath(self._project_path(project))
        elif project_root is not None:
            if not isinstance(project_root, str | os.PathLike):
                raise InvalidJobRequestError("project_root must be a path")
            wanted_project = os.path.realpath(os.fspath(project_root))
        project_hash = project_key(wanted_project) if wanted_project is not None else None
        self._maintain()
        problems: list[Problem] = self._store.take_problems()
        candidates: dict[int, tuple[str, str, str, str]] = {}
        for kind in ("queued", "running", "final"):  # later kinds win a duplicate
            for name in self._store.entry_names(kind):
                entry = parse_entry(name)
                if entry is None:
                    self._store.add_problem(
                        "index_entry_unusable",
                        f"{kind}/{escape_text(name, 80)} is not the name of a job index entry; "
                        "remove it by hand, or call rebuild_index()",
                        f"{kind}/{escape_text(name, 80)}",
                    )
                    continue
                candidates[entry.seq] = (entry.job_id, entry.project, entry.state or kind, name)
        problems += self._store.take_problems()
        queued_seqs = sorted(seq for seq, (_, _, hint, _) in candidates.items() if hint == "queued")
        jobs: list[JobStatus] = []
        next_cursor: str | None = None
        last_seq = 0
        for seq in sorted(candidates, reverse=True):
            if after_seq is not None and seq >= after_seq:
                continue
            job_id, entry_project, hint, entry_name = candidates[seq]
            if project_hash is not None and entry_project != project_hash:
                continue
            if wanted is not None and not self._may_match(hint, wanted):
                continue
            if len(jobs) >= limit:
                next_cursor = encode_cursor(
                    _CURSOR_SCOPE, last_seq
                )  # another candidate follows this page
                break
            try:
                if (
                    wanted_project is not None
                    and self._store.read_record(job_id).project_root != wanted_project
                ):
                    continue
                status = self._status(
                    job_id,
                    log_lines=log_lines,
                    queue_position=bisect.bisect_left(queued_seqs, seq) + 1,
                )
            except UnknownJobError:
                self._drop_stale_entry(hint, entry_name, job_id)  # deleted, or never existed
                continue
            except JobError as exc:
                problems.append(
                    Problem(
                        code=exc.code,
                        message=self._scrub_for(None).text(str(exc)),
                        path=job_id,
                    )
                )
                continue
            if wanted is not None and status.state not in wanted:
                continue
            jobs.append(status)
            last_seq = seq
        filtered = wanted is not None or wanted_project is not None
        return JobListing(
            jobs=tuple(jobs),
            problems=tuple(problems[:MAX_PROBLEMS]),
            next_cursor=next_cursor,
            has_more=next_cursor is not None,
            total=None if filtered else len(candidates),
        )

    def _drop_stale_entry(self, hint: str, name: str, job_id: str) -> None:
        """Remove an index entry whose job directory is gone (re-checked under the lock)."""
        kind = "final" if hint in _FINAL_STATES else hint
        if kind == "starting":
            kind = "running"
        with self._lock_guard, self._store.lock():
            if not self._store.paths(job_id).directory.exists():
                self._store.unlink_entry(kind, name)

    @staticmethod
    def _may_match(hint: str, wanted: frozenset[str]) -> bool:
        if hint == "running":  # the running directory holds starting jobs too
            return bool(wanted & {"starting", "running"})
        return hint in wanted

    @_guarded
    def project_is_busy(self, slug: str) -> bool:
        """True while a job of the project ``slug`` has not ended (queued, starting or running).

        ``Workspace.delete(slug, busy=runner.project_is_busy)`` uses it to refuse deleting a
        project whose job is about to write into it; see :func:`delete_project`. The answer
        is read after the side effects of :meth:`status`, so a job whose worker vanished
        counts as ended. A job submitted after this call returns is not seen: deleting a
        project is not safe against a submit that is racing it (the worker then refuses to
        write into the vanished or recreated project).

        Raises:
            InvalidJobRequestError: the runner has no workspace.
            orss.errors.ProjectError: ``slug`` is not a valid slug.
        """
        from orss.services.projects import check_slug

        if self._workspace is None:
            raise InvalidJobRequestError(
                "project_is_busy needs a runner made with JobRunner.for_workspace(workspace)"
            )
        check_slug(slug)
        root = os.path.realpath(self._workspace.root / slug)
        key = project_key(root)
        self._maintain()
        for kind in ("queued", "running"):
            for name in self._store.entry_names(kind):
                entry = parse_entry(name)
                if entry is None or entry.project != key:
                    continue
                try:
                    record = self._store.read_record(entry.job_id)
                    state = self._store.read_state(entry.job_id)
                except JobError:
                    continue
                if record.project_root == root and state.state not in TERMINAL_STATES:
                    return True
        return False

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
                    f"job {job_id!r} succeeded but its result file is missing or unreadable"
                )
            result = outcome.result
        final_state = cast("Literal['succeeded', 'failed', 'cancelled']", status.state)
        return JobOutcome(
            job_id=job_id,
            operation=status.operation,
            state=final_state,
            result=result,
            error=status.error,
            project=status.project,
            project_id=status.project_id,
            area=status.area,
            output_path=status.output_path,
            outputs_partial=status.outputs_partial,
        )

    @_guarded
    def wait(
        self,
        job_id: str,
        timeout_s: float = 30.0,
        *,
        poll_interval_s: float = MIN_POLL_INTERVAL_S,
    ) -> WaitResult:
        """Wait until the job is final or ``timeout_s`` seconds have passed.

        A timeout is not an error: ``timed_out`` is true and ``status`` is the latest status.
        Interfaces should call this with a short timeout (seconds) and let the caller call
        again, never block for the length of a job. ``timeout_s`` is at most
        :data:`MAX_WAIT_S` (60) and ``poll_interval_s`` at least :data:`MIN_POLL_INTERVAL_S`
        (0.05); a value outside that is refused, not clipped. Has the side effects of
        :meth:`status`.

        Raises:
            InvalidJobRequestError: a negative, infinite, too large or non-numeric timeout, or a
                poll interval that is too small, too large or not a number.
            UnknownJobError: no such job.
        """
        _check_text(job_id, "job_id")
        timeout = _check_number(
            timeout_s, "timeout_s", minimum=0, exclusive=False, maximum=MAX_WAIT_S
        )
        poll = _check_number(
            poll_interval_s,
            "poll_interval_s",
            minimum=MIN_POLL_INTERVAL_S,
            exclusive=False,
            maximum=MAX_WAIT_S,
        )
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
        into its output directory are never touched. The job directory is removed in one step
        before its index entries and idempotency key, so an interrupted delete leaves either
        the whole job (visible, key held) or none of it.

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
        all final states). Output directories are never touched. The index only picks the
        candidates: a job is deleted only if its ``state.json`` (read again under the lock)
        says it is final, in one of ``states`` and old enough. Cost: one state read per final
        job in the chosen states.

        Raises:
            InvalidJobRequestError: a negative or absurd age (over 1000 years), or a state that
                is not final.
        """
        age = _check_number(
            older_than_s, "older_than_s", minimum=0, exclusive=False, maximum=MAX_PRUNE_AGE_S
        )
        wanted = _check_states(states, _FINAL_STATES) or frozenset(_FINAL_STATES)
        cutoff = self._now() - timedelta(seconds=age)
        victims: list[tuple[int, str]] = []
        for name in self._store.entry_names("final"):
            entry = parse_entry(name)
            if entry is None or entry.state not in wanted:
                continue
            try:
                state = self._store.read_state(entry.job_id)
            except UnknownJobError:
                self._drop_stale_entry("final", name, entry.job_id)
                continue
            except JobError:
                continue
            if self._prunable(state, wanted, cutoff):
                victims.append((entry.seq, entry.job_id))
        deleted: list[str] = []
        for _, job_id in sorted(victims, reverse=True):
            with self._lock_guard, self._store.lock(), contextlib.suppress(JobError):
                if self._prunable(self._store.read_state(job_id), wanted, cutoff):
                    self._store.delete_locked(job_id)
                    deleted.append(job_id)
        return PruneResult(deleted=tuple(deleted))

    @staticmethod
    def _prunable(state: StateFile, wanted: frozenset[str], cutoff: datetime) -> bool:
        return (
            state.state in wanted
            and state.state in TERMINAL_STATES
            and state.finished_utc is not None
            and state.finished_utc <= cutoff
        )

    @_guarded
    def rebuild_index(self) -> int:
        """Rebuild the queued/running/final indexes from the job directories (after a manual
        change to the directory); returns the number of jobs indexed. Everything in the
        index directories, stray entries and directories included, is removed first.
        O(number of jobs)."""
        return self._store.rebuild_index()


#: Longest wait for the jobs of a project to stop before it is deleted, seconds.
_STOP_WAIT_S = 30.0


def _jobs_of(runner: JobRunner, slug: str, states: Collection[str] | None = None) -> list[str]:
    found: list[str] = []
    cursor: str | None = None
    while True:
        page = runner.list_jobs(project=slug, states=states, limit=200, cursor=cursor)
        found += [job.job_id for job in page.jobs]
        cursor = page.next_cursor
        if cursor is None:
            return found


def _stop_jobs(runner: JobRunner, slug: str) -> None:
    """Cancel every unfinished job of the project and wait for them to end."""
    ids = _jobs_of(runner, slug, states=("queued", "starting", "running"))
    for job_id in ids:
        with contextlib.suppress(JobError):
            runner.cancel(job_id)
    deadline = time.monotonic() + _STOP_WAIT_S
    for job_id in ids:
        with contextlib.suppress(JobError):
            runner.wait(job_id, max(0.0, deadline - time.monotonic()))


def delete_project(
    workspace: "Workspace",
    runner: JobRunner,
    slug: str,
    *,
    force: bool = False,
    stop_jobs: bool = False,
) -> "DeleteResult":
    """Delete the project ``slug`` of ``workspace``, refusing while a job of the project has not
    ended.

    A busy project is refused with :class:`~orss.errors.ProjectBusyError` before anything is
    touched; then ``workspace.delete(slug, force=force, busy=runner.project_is_busy)`` asks once
    more, for a job submitted in between. An adapter's delete endpoint calls this function, not
    ``Workspace.delete`` directly, so a running render cannot lose its project.

    The records of the project's ended jobs go with it, so that a project made later under the
    same name does not show them.

    Args:
        workspace: the workspace; must be the one ``runner`` was made for.
        runner: a runner made by :meth:`JobRunner.for_workspace` of ``workspace``.
        slug: the project's slug.
        force: delete a project that holds documents or outputs (a client sets it only after
            the user has agreed); exactly ``True`` or ``False``.
        stop_jobs: cancel the project's unfinished jobs first and wait for them to end, instead
            of refusing (again only after the user has agreed).

    Raises:
        InvalidJobRequestError: ``runner`` is not a runner or belongs to another workspace.
        orss.errors.ProjectError: busy, or as ``Workspace.delete`` (``force`` not a boolean,
            not found, not empty, ...).
    """
    if not isinstance(runner, JobRunner):
        raise InvalidJobRequestError(f"runner must be a JobRunner, got {type(runner).__name__}")
    check_flag(force, "force")
    check_flag(stop_jobs, "stop_jobs")
    if runner.workspace is None or runner.workspace.root != workspace.root:
        raise InvalidJobRequestError(
            "runner must be the JobRunner.for_workspace(...) runner of this workspace, so that "
            "it knows the jobs of the project"
        )
    # Refuse before the store renames the project out of sight to count it, so that a refused
    # delete never disturbs a running job; ``busy`` still covers a job submitted meanwhile.
    if stop_jobs:
        # Every refusal that can be known now comes before anything is stopped: an unknown
        # project, and one with content that was not to be deleted.
        if force:
            workspace.path(slug)
        else:
            workspace.check_empty(slug)
        _stop_jobs(runner, slug)
    if runner.project_is_busy(slug):
        raise ProjectBusyError(
            f"project {slug!r} is in use (a job of it is queued or running); nothing was "
            "deleted. Wait for the job to finish or cancel it, then delete again"
        )
    ended: list[str] = []
    with contextlib.suppress(ProjectError):  # a project that is not there has no jobs
        ended = _jobs_of(runner, slug)
    result = workspace.delete(slug, force=force, busy=runner.project_is_busy)
    for job_id in ended:
        with contextlib.suppress(JobError):
            runner.delete(job_id)
    return result
