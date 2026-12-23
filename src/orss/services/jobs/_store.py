"""Reading and writing the jobs directory, finishing jobs, and starting queued ones.

All state transitions happen under the directory's global lock (``<jobs_dir>/.lock``), which
the kernel releases if its holder dies. Readers take no lock: files are replaced atomically.

Liveness of a job's processes is the ``worker.lock`` file: the runner locks it with ``flock``
before spawning the supervisor and passes the descriptor on; the supervisor passes it to the
operation process. The kernel keeps the lock while any holder lives and drops it when the last
dies, however it dies, so "is this job still alive" never depends on process ids. The supervisor
also holds ``supervisor.lock`` (not passed on), which tells a dead supervisor from a live one.

State machine (every arrow is a ``state.json`` write under the global lock)::

    queued ──▶ starting ──▶ running ──▶ succeeded | failed | cancelled
      ▲  │         │
      └──┼─────────┘  starting without a live worker (the starter died): back to queued
         └──▶ cancelled (cancel before start)         (failed after 3 such attempts)

``starting`` is written before the supervisor is spawned. If the starter dies or the disk fills
before it writes ``running``, the supervisor (which holds the worker lock) writes it itself, and
until then a held worker lock on a ``queued`` or ``starting`` job means "running".

The index directories ``queued/``, ``running/`` and ``final/`` hold one empty file per job so that
the hot paths read only the jobs that matter (see :mod:`orss.services.jobs._layout`).
"""

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, TypeVar

from pydantic import BaseModel, ValidationError

from orss._fsutil import read_untrusted
from orss.errors import (
    CorruptJobStateError,
    InvalidJobRequestError,
    JobNotFinishedError,
    JobStorageError,
    LimitExceededError,
    ProductError,
    ProductNotFoundError,
    UnknownJobError,
)
from orss.services.jobs._files import (
    file_lock,
    lock_is_held,
    read_small_text,
    tail_lines,
    write_text,
)
from orss.services.jobs._layout import (
    JOB_ID_PATTERN,
    MAX_OUTCOME_READ_BYTES,
    MAX_STATE_FILE_BYTES,
    PARTIAL_MARKER_NAME,
    CancelFile,
    ConfigFile,
    JobPaths,
    JobRecord,
    OutcomeFile,
    ProgressFile,
    StateFile,
    project_key,
)
from orss.services.jobs._project import current_project_id
from orss.services.jobs._safedir import open_chain, write_file_atomic_in
from orss.services.jobs.models import (
    JOB_SCHEMA_VERSION,
    TERMINAL_STATES,
    JobErrorInfo,
    Problem,
    utc_now,
)
from orss.services.settling import settling

_M = TypeVar("_M", bound=BaseModel)

DEFAULT_MAX_CONCURRENT: Final = 2
TERM_WAIT_S: Final = 2.0
"""Seconds between SIGTERM and SIGKILL when a worker is terminated after its grace period."""
SUPERVISOR_MARGIN_S: Final = 5.0
"""Seconds past grace plus ``TERM_WAIT_S`` before a caller other than the supervisor terminates
the worker of a job whose supervisor is gone."""
SUPERVISOR_STUCK_S: Final = 60.0
"""Seconds past that deadline after which a supervisor that is still alive but has not ended the
job is treated as stuck (stopped with SIGSTOP, starved, deadlocked): a status call then kills it
and the worker's process group."""
MAX_PROBLEMS: Final = 100
STALE_STAGING_S: Final = 60.0
"""A ``.staging`` entry older than this is the leftover of a submit that died."""
MAX_START_ATTEMPTS: Final = 3
_CRASH_DETAIL_LINES: Final = 20
_CRASH_DETAIL_CHARS: Final = 2000
_INDEX_DIRS: Final = ("queued", "running", "final")


@dataclass(frozen=True)
class IndexEntry:
    """A parsed index file name."""

    seq: int
    job_id: str
    project: str
    state: str | None  # only final entries carry it


def parse_entry(name: str) -> IndexEntry | None:
    """Parse ``<seq>~<job_id>~<project>[~<state>]``; ``None`` for anything else."""
    parts = name.split("~")
    if len(parts) not in (3, 4) or not parts[0].isdigit() or not JOB_ID_PATTERN.fullmatch(parts[1]):
        return None
    return IndexEntry(int(parts[0]), parts[1], parts[2], parts[3] if len(parts) == 4 else None)


def crash_error(exit_code: int | None, detail: str | None) -> JobErrorInfo:
    """The error recorded for a worker that ended without reporting a result."""
    signal_name: str | None = None
    if exit_code is None:
        message = (
            "the worker process disappeared without reporting a result (it was killed or lost); "
            "its exit status is unknown"
        )
    elif exit_code < 0:
        try:
            signal_name = signal.Signals(-exit_code).name
        except ValueError:
            signal_name = f"signal {-exit_code}"
        message = (
            f"the worker process was killed by signal {-exit_code} ({signal_name}) before it "
            "reported a result"
        )
    else:
        message = f"the worker process exited with status {exit_code} before it reported a result"
    return JobErrorInfo(
        code="worker_crashed",
        message=message,
        detail=detail or None,
        exit_code=exit_code,
        signal=signal_name,
    )


def _reap(pid: int) -> None:
    """Wait for the child ``pid`` so that it does not stay a zombie (runs in a daemon thread)."""
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, 0)


def _is_group_leader(pid: int) -> bool:
    """True if ``pid`` is a live process that leads its own process group (the operation
    process and the supervisor are started as session leaders, so a recorded pid that is not
    one is a reused pid and is left alone)."""
    if pid <= 1:
        return False
    try:
        return os.getpgid(pid) == pid
    except (ProcessLookupError, PermissionError):
        return False


def _signal_leader(pid: int, sig: signal.Signals) -> bool:
    """Send ``sig`` to the process group led by ``pid``; False (and nothing sent) when ``pid`` is
    not a live group leader or is this process's own group."""
    if not _is_group_leader(pid) or pid == os.getpgrp():
        return False
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)
        return True
    return False


class JobStore:
    """The jobs directory: files of every job, the global lock, finishing and starting jobs."""

    def __init__(self, jobs_dir: str | os.PathLike[str]) -> None:
        try:
            path = Path(os.fspath(jobs_dir)).absolute()
        except (TypeError, ValueError) as exc:
            raise InvalidJobRequestError(
                f"jobs_dir must be a path, got {jobs_dir!r}: {exc}"
            ) from exc
        if not isinstance(path, Path) or "\x00" in str(path):
            raise InvalidJobRequestError(f"jobs_dir must be a path, got {jobs_dir!r}")
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise InvalidJobRequestError(
                f"cannot use {str(path)!r} as the jobs directory: {exc}. Give a writable "
                "directory (it is created if missing)"
            ) from exc
        self.root = path
        self._problems: list[Problem] = []
        self._problems_lock = threading.Lock()
        self._awaiting: set[str] = set()
        self._termed: dict[str, float] = {}
        self._ensure_layout()

    # ----------------------------------------------------------------- problems

    def add_problem(self, code: str, message: str, path: str) -> None:
        """Remember a problem found while working (a listing reports and clears them)."""
        with self._problems_lock:
            if len(self._problems) < MAX_PROBLEMS and not any(
                p.path == path and p.code == code for p in self._problems
            ):
                self._problems.append(Problem(code=code, message=message, path=path))

    def take_problems(self) -> list[Problem]:
        """The problems remembered since the last call (and forget them)."""
        with self._problems_lock:
            taken, self._problems = self._problems, []
        return taken

    def take_awaiting(self) -> set[str]:
        """Ids of jobs whose workers were signalled and should be given time to exit (the
        caller waits outside the lock, then calls ``maintain_locked`` again)."""
        with self._problems_lock:
            taken, self._awaiting = self._awaiting, set()
        return taken

    # ----------------------------------------------------------------- layout and config

    def _ensure_layout(self) -> None:
        try:
            config = self.root / ".config.json"
            if not config.exists():
                self._refuse_legacy()
                with self.lock():
                    if not config.exists():
                        self._write_config(DEFAULT_MAX_CONCURRENT)
            for name in (*_INDEX_DIRS, "idem", ".staging"):
                (self.root / name).mkdir(exist_ok=True)
        except OSError as exc:
            raise JobStorageError(
                f"cannot prepare the jobs directory {str(self.root)!r}: {exc}. It must be writable",
                details={"path": str(self.root), "os_error": f"{type(exc).__name__}: {exc}"},
            ) from exc

    def _refuse_legacy(self) -> None:
        with os.scandir(self.root) as entries:
            legacy = [
                e.name
                for e in entries
                if e.is_dir(follow_symlinks=False)
                and JOB_ID_PATTERN.fullmatch(e.name)
                and (Path(e.path) / "job.json").exists()
            ]
        if legacy:
            raise CorruptJobStateError(
                f"{str(self.root)!r} holds jobs written by an older version of ORSS (schema "
                f"version 1, no .config.json); this version reads schema version "
                f"{JOB_SCHEMA_VERSION} and cannot use them. Use a new jobs directory, or "
                "remove the old one if its jobs are not needed"
            )

    def _write_config(self, max_concurrent: int) -> None:
        write_text(
            self.root / ".config.json", ConfigFile(max_concurrent=max_concurrent).model_dump_json()
        )

    def max_concurrent(self) -> int:
        """The concurrency limit stored in the directory (shared by every runner)."""
        config = self._read_model(
            self.root / ".config.json", ConfigFile, "jobs directory configuration", 4096
        )
        return config.max_concurrent

    def set_max_concurrent(self, value: int) -> None:
        """Store the concurrency limit (every runner and supervisor reads it from here)."""
        with self.lock():
            try:
                current: int | None = self.max_concurrent()
            except CorruptJobStateError:
                current = None
            if current != value:
                self._write_config(value)

    # ----------------------------------------------------------------- paths and ids

    def paths(self, job_id: str) -> JobPaths:
        """Paths of ``job_id``'s files.

        Raises:
            InvalidJobRequestError: ``job_id`` is not a valid id (this also blocks path
                traversal: ids are 1-64 characters of a-z, 0-9, ``_`` and ``-``).
        """
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            raise InvalidJobRequestError(
                f"invalid job id {job_id!r}: use 1-64 lower-case characters from a-z 0-9 _ -, "
                "starting with a letter or digit"
            )
        return JobPaths(self.root / job_id)

    def lock(self) -> contextlib.AbstractContextManager[None]:
        """The global lock; do not nest."""
        return file_lock(self.root / ".lock")

    def next_seq(self) -> int:
        """Next queue sequence number (call under the lock)."""
        path = self.root / ".seq"
        try:
            last = int(read_small_text(path, 32).strip())
        except (OSError, ProductError, ValueError):
            last = self._highest_seq()
        write_text(path, str(last + 1))
        return last + 1

    def _highest_seq(self) -> int:
        highest = 0
        for kind in _INDEX_DIRS:
            for name in self.entry_names(kind):
                entry = parse_entry(name)
                if entry is not None:
                    highest = max(highest, entry.seq)
        return highest

    # ----------------------------------------------------------------- index

    def entry_names(self, kind: str) -> list[str]:
        """File names in index directory ``kind``, sorted (oldest job first)."""
        with os.scandir(self.root / kind) as entries:
            return sorted(e.name for e in entries)

    def recent_ids(self, count: int) -> list[str]:
        """Ids of the ``count`` most recently submitted jobs (for error messages)."""
        names: list[str] = []
        for kind in _INDEX_DIRS:
            with contextlib.suppress(OSError):
                names.extend(self.entry_names(kind))
        entries = [e for e in map(parse_entry, names) if e is not None]
        entries.sort(key=lambda e: e.seq)
        return [e.job_id for e in entries[-count:]]

    def unlink_entry(self, kind: str, name: str) -> None:
        """Remove index entry ``kind/name`` if it exists. An entry that cannot be removed (a
        directory or a protected file planted in the index) is remembered as a problem; it never
        raises, so one bad entry cannot stop every call."""
        target = self.root / kind / name
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            self.add_problem(
                "index_entry_unusable",
                f"the index entry {kind}/{name} cannot be removed ({exc.strerror or exc}); it "
                "is probably a directory or a file somebody else owns. Remove it by hand, or "
                "call rebuild_index()",
                f"{kind}/{name}",
            )

    def place_entry(self, record: JobRecord, state_name: str) -> None:
        """Make the index hold exactly one entry for the job, in the directory of ``state_name``
        (call under the lock). Idempotent; written before the others are removed, so a crash
        leaves a duplicate (listings take the final one) rather than a hole. An entry in
        ``final/`` that names another state is removed too, so the state in ``state.json``
        is the only truth."""
        base = f"{record.seq:012d}~{record.job_id}~{project_key(record.project_root)}"
        if state_name == "queued":
            kind, name = "queued", base
        elif state_name in ("starting", "running"):
            kind, name = "running", base
        else:
            kind, name = "final", f"{base}~{state_name}"
        target = self.root / kind / name
        if not target.exists():
            try:
                fd = os.open(target, os.O_WRONLY | os.O_CREAT, 0o644)
            except IsADirectoryError:
                fd = -1
            if fd >= 0:
                os.close(fd)
        for other in ("queued", "running"):
            if other != kind:
                self.unlink_entry(other, base)
        for state in TERMINAL_STATES:
            if kind != "final" or f"{base}~{state}" != name:
                self.unlink_entry("final", f"{base}~{state}")

    def drop_entries(self, record: JobRecord) -> None:
        """Remove every index entry of the job (call under the lock)."""
        base = f"{record.seq:012d}~{record.job_id}~{project_key(record.project_root)}"
        for kind in ("queued", "running"):
            self.unlink_entry(kind, base)
        for state in TERMINAL_STATES:
            self.unlink_entry("final", f"{base}~{state}")

    def rebuild_index(self) -> int:
        """Rebuild the index from the job directories (O(number of jobs)); returns how many jobs
        were indexed. Everything in the index directories is removed first (stray files, links
        and directories included); unreadable job directories are skipped."""
        count = 0
        with self.lock():
            for kind in _INDEX_DIRS:
                directory = self.root / kind
                for name in self.entry_names(kind):
                    entry = directory / name
                    try:
                        if entry.is_dir() and not entry.is_symlink():
                            shutil.rmtree(entry)
                        else:
                            entry.unlink()
                    except FileNotFoundError:
                        pass
            with os.scandir(self.root) as entries:
                ids = sorted(
                    e.name
                    for e in entries
                    if JOB_ID_PATTERN.fullmatch(e.name) and e.is_dir(follow_symlinks=False)
                )
            for job_id in ids:
                try:
                    record = self.read_record(job_id)
                    state = self.read_state(job_id)
                except (CorruptJobStateError, UnknownJobError):
                    continue
                self.place_entry(record, state.state)
                count += 1
        return count

    def clean_staging(self, *, max_age_s: float = STALE_STAGING_S) -> int:
        """Remove ``.staging`` entries older than ``max_age_s`` (leftovers of a submit or delete
        that died); returns how many. Call under the lock."""
        removed = 0
        cutoff = time.time() - max_age_s
        with os.scandir(self.root / ".staging") as entries:
            stale = [
                Path(e.path) for e in entries if e.stat(follow_symlinks=False).st_mtime < cutoff
            ]
        for path in stale:
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
        return removed

    # ----------------------------------------------------------------- reading

    def _read_model(self, path: Path, model: type[_M], what: str, limit: int) -> _M:
        try:
            raw = read_untrusted(path, what, limit)
        except ProductNotFoundError:
            raise CorruptJobStateError(
                f"{what} file {str(path)!r} is missing; the job directory is damaged. Remove "
                "the directory if the job is not needed"
            ) from None
        except LimitExceededError:
            raise CorruptJobStateError(
                f"{what} file {str(path)!r} is larger than the limit of {limit} bytes and is "
                "not read"
            ) from None
        except (OSError, ProductError) as exc:
            raise CorruptJobStateError(f"{what} file {str(path)!r} cannot be read: {exc}") from exc
        text = raw.decode("utf-8", errors="replace")
        try:
            document = json.loads(text)
        except ValueError:
            document = None
        if isinstance(document, dict):
            version = document.get("schema_version")
            if isinstance(version, int) and version != JOB_SCHEMA_VERSION:
                raise CorruptJobStateError(
                    f"{what} file {str(path)!r} has schema_version {version}; this version of "
                    f"ORSS reads schema_version {JOB_SCHEMA_VERSION}"
                    + (
                        " (written by an older version: those jobs cannot be read; use a new "
                        "jobs directory)"
                        if version < JOB_SCHEMA_VERSION
                        else " (written by a newer version: upgrade ORSS)"
                    )
                    + "; remove the job directory if the job is not needed"
                )
        try:
            return model.model_validate_json(text)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"]) or "(whole file)"
            raise CorruptJobStateError(
                f"{what} file {str(path)!r} is truncated or invalid at {where}: {first['msg']}. "
                "The file is left as it is; remove the job directory if the job is not needed"
            ) from exc

    def require_job(self, job_id: str) -> JobPaths:
        """Paths of an existing job.

        Raises:
            UnknownJobError: no such job; the message lists recent ids.
        """
        paths = self.paths(job_id)
        if not paths.directory.is_dir():
            known = self.recent_ids(5)
            raise UnknownJobError(
                f"no job {job_id!r}; "
                + (f"recent job ids include: {', '.join(known)}" if known else "there are no jobs"),
                valid=known,
            )
        return paths

    def read_record(self, job_id: str) -> JobRecord:
        """``job.json`` of ``job_id`` (UnknownJobError, CorruptJobStateError)."""
        paths = self.require_job(job_id)
        return self._read_model(paths.record, JobRecord, "job record", MAX_STATE_FILE_BYTES)

    def read_state(self, job_id: str) -> StateFile:
        """``state.json`` of ``job_id`` (UnknownJobError, CorruptJobStateError)."""
        paths = self.require_job(job_id)
        return self._read_model(paths.state, StateFile, "job state", MAX_STATE_FILE_BYTES)

    def read_progress(self, job_id: str) -> tuple[ProgressFile | None, str | None]:
        """The latest progress report and, if the file is unreadable, a warning text.

        Progress is advisory, so a missing file is ``(None, None)`` and a damaged one is
        ``(None, warning)``; neither raises.
        """
        path = self.paths(job_id).progress
        if not path.exists():
            return None, None
        try:
            return self._read_model(path, ProgressFile, "progress", MAX_STATE_FILE_BYTES), None
        except CorruptJobStateError as exc:
            return None, str(exc)

    def write_state(self, job_id: str, state: StateFile, record: JobRecord | None = None) -> None:
        """Replace ``state.json`` atomically and move the index entry (call under the lock).

        ``revision`` is set to one more than the file's current one. A job in a final state
        is never changed again: asking for it raises.

        Raises:
            CorruptJobStateError: the job is already final and ``state`` differs.
        """
        paths = self.paths(job_id)
        revision = 0
        try:
            current: StateFile | None = self.read_state(job_id)
        except (CorruptJobStateError, UnknownJobError):
            current = None
        if current is not None:
            revision = current.revision + 1
            if current.state in TERMINAL_STATES and state.state != current.state:
                raise CorruptJobStateError(
                    f"job {job_id!r} is already {current.state}; a final state is never changed "
                    f"(refused to write {state.state!r})"
                )
        write_text(paths.state, state.model_copy(update={"revision": revision}).model_dump_json())
        if state.state in TERMINAL_STATES:
            _remove_preview(paths)
        self.place_entry(record or self.read_record(job_id), state.state)

    def read_outcome(self, job_id: str) -> OutcomeFile | None:
        """``outcome.json``; ``None`` if the operation process never wrote one.

        A file that is over the size limit or does not parse is reported as a failed outcome
        with code ``outcome_too_large`` or ``outcome_unreadable``, not as a missing one.
        """
        path = self.paths(job_id).outcome
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return None
        except OSError:
            return None
        now = utc_now()
        if size > MAX_OUTCOME_READ_BYTES:
            return OutcomeFile(
                kind="failed",
                finished_utc=now,
                error=JobErrorInfo(
                    code="outcome_too_large",
                    message=(
                        f"the operation's result file is {size} bytes, over the limit of "
                        f"{MAX_OUTCOME_READ_BYTES}; write large data to files in the output "
                        "directory and return their paths"
                    ),
                ),
            )
        try:
            return self._read_model(path, OutcomeFile, "job outcome", MAX_OUTCOME_READ_BYTES)
        except CorruptJobStateError as exc:
            return OutcomeFile(
                kind="failed",
                finished_utc=now,
                error=JobErrorInfo(code="outcome_unreadable", message=str(exc)),
            )

    def read_cancel_request(self, job_id: str) -> datetime | None:
        """When cancellation was requested, or ``None`` if it was not."""
        path = self.paths(job_id).cancel_marker
        try:
            stamp = path.stat().st_mtime
        except OSError:
            return None
        try:
            return self._read_model(path, CancelFile, "cancel request", 4096).requested_utc
        except CorruptJobStateError:
            return datetime.fromtimestamp(stamp, UTC)

    def is_alive(self, job_id: str) -> bool:
        """True while the supervisor or the operation process of ``job_id`` holds the job's lock."""
        return lock_is_held(self.paths(job_id).worker_lock)

    def supervisor_alive(self, job_id: str) -> bool:
        """True while the supervisor of ``job_id`` holds ``supervisor.lock``."""
        return lock_is_held(self.paths(job_id).supervisor_lock)

    # ----------------------------------------------------------------- finishing

    def finalize(
        self,
        job_id: str,
        *,
        now: datetime,
        exit_code: int | None = None,
        hard_cancelled: bool = False,
    ) -> StateFile:
        """Move a started job to its final state; a job already final is returned unchanged.

        The operation process's ``outcome.json`` decides if there is one. Otherwise the job
        was cancelled by the hard deadline (``hard_cancelled``) or the worker crashed, and
        ``exit_code`` (negative: killed by that signal; ``None``: unknown) is recorded.
        """
        with self.lock():
            return self.finalize_locked(
                job_id, now=now, exit_code=exit_code, hard_cancelled=hard_cancelled
            )

    def finalize_locked(
        self, job_id: str, *, now: datetime, exit_code: int | None, hard_cancelled: bool
    ) -> StateFile:
        """:meth:`finalize` for a caller that already holds the lock."""
        paths = self.paths(job_id)
        record = self.read_record(job_id)
        try:
            state = self.read_state(job_id)
        except CorruptJobStateError:
            state = StateFile(state="running")  # rebuilt from what survives
        if state.state in TERMINAL_STATES:
            self.place_entry(record, state.state)
            return state
        outcome = self.read_outcome(job_id)
        update: dict[str, object] = {"finished_utc": now, "exit_code": exit_code}
        if outcome is not None:
            update["state"] = outcome.kind
            update["error"] = outcome.error
            if outcome.kind == "cancelled":
                update["cancel_mode"] = "cooperative"
        elif hard_cancelled:
            update["state"] = "cancelled"
            update["cancel_mode"] = "hard_deadline"
        else:
            detail = "\n".join(tail_lines(paths.worker_log, _CRASH_DETAIL_LINES))
            update["state"] = "failed"
            update["error"] = crash_error(exit_code, detail[-_CRASH_DETAIL_CHARS:])
        final = state.model_copy(update=update)
        if final.state != "succeeded" and record.output_dir is not None:
            partial, note = self._mark_partial(record, final)
            final = final.model_copy(
                update={"outputs_partial": partial, "notes": (*final.notes, *note)}
            )
        self.write_state(job_id, final, record)
        return self.read_state(job_id)

    def _mark_partial(self, record: JobRecord, state: StateFile) -> tuple[bool, tuple[str, ...]]:
        """Write ``ORSS-JOB-PARTIAL.json`` into the output directory, never through a link.

        Only a directory the job itself prepared gets one (the worker leaves ``output_prepared``
        after it created the directory or found it empty): a job that was refused, or never
        started, must not write into a directory it never owned. The path is re-checked
        (``resolve_in_project`` and the project's id for a job in a project: no symbolic link,
        portable names, the same project) and then opened one component at a time with
        ``O_NOFOLLOW``; the marker is written relative to that descriptor. Returns whether it was
        written and a note saying why not.
        """
        if not self.paths(record.job_id).output_prepared.exists():
            return False, ()
        directory = Path(record.output_dir or "")
        try:
            if record.project_root is not None and record.area is not None:
                from orss.services.projects import resolve_in_project

                expected = resolve_in_project(record.project_root, record.area, record.job_id)
                if str(expected) != record.output_dir:
                    return False, ("the output directory no longer matches the project layout",)
                if (
                    record.project_id is not None
                    and current_project_id(record.project_root) != record.project_id
                ):
                    return False, (
                        "the project was replaced by another one with the same name; the "
                        "partial-output marker was not written",
                    )
            fd = open_chain(directory)
        except FileNotFoundError:
            return False, ()
        except Exception as exc:  # unsafe or unusable path: do not write anything
            return False, (f"partial-output marker not written: {exc}",)
        marker = {
            "schema_version": JOB_SCHEMA_VERSION,
            "job_id": record.job_id,
            "operation": record.operation.name,
            "state": state.state,
            "message": (
                "this job did not finish; the files in this directory may be incomplete "
                "and should not be used as results"
            ),
        }
        try:
            write_file_atomic_in(fd, PARTIAL_MARKER_NAME, json.dumps(marker, indent=2))
        except OSError as exc:
            return False, (f"partial-output marker not written: {exc}",)
        finally:
            os.close(fd)
        return True, ()

    # ----------------------------------------------------------------- reconciling

    def reconcile_locked(self, job_id: str, *, now: Callable[[], datetime]) -> StateFile:
        """Bring one job's recorded state in line with its processes (call under the lock).

        * ``queued`` or ``starting`` with a held worker lock: the worker exists, so ``running``;
        * ``starting`` without one: the starter died first, so back to ``queued`` (``failed``
          after :data:`MAX_START_ATTEMPTS`);
        * ``running`` without a held lock: finished or died, so finalised;
        * ``running`` with a cancel past its grace period and no live supervisor: the worker is
          terminated here and the job finalised as cancelled.

        Returns the state after the changes. Final jobs only get their index entry repaired.
        """
        record = self.read_record(job_id)
        state = self.read_state(job_id)
        if state.state in TERMINAL_STATES:
            self.place_entry(record, state.state)
            return state
        alive = self.is_alive(job_id)
        if state.state in ("queued", "starting"):
            if alive:
                promoted = state.model_copy(
                    update={"state": "running", "started_utc": state.started_utc or now()}
                )
                self.write_state(job_id, promoted, record)
                return self.read_state(job_id)
            if state.state == "queued":
                self.place_entry(record, "queued")
                return state
            if state.start_attempts >= MAX_START_ATTEMPTS:
                return self._fail_start(
                    job_id,
                    record,
                    state,
                    now(),
                    f"the worker was started {state.start_attempts} times and ended each time "
                    "before it recorded anything",
                )
            self.write_state(
                job_id,
                state.model_copy(
                    update={"state": "queued", "started_utc": None, "supervisor_pid": None}
                ),
                record,
            )
            return self.read_state(job_id)
        # running
        current = now()
        if not alive:
            self._termed.pop(job_id, None)
            hard = self._past_grace(job_id, record, current, 0.0)
            return self.finalize_locked(job_id, now=current, exit_code=None, hard_cancelled=hard)
        if self._ended_but_lock_inherited(job_id, state):
            return self.finalize_locked(job_id, now=current, exit_code=None, hard_cancelled=False)
        return self._enforce_deadline(job_id, record, state, current)

    def _ended_but_lock_inherited(self, job_id: str, state: StateFile) -> bool:
        """True when the operation process has ended and written its outcome, its supervisor is
        gone, and only a stray descendant that inherited ``worker.lock`` keeps the lock held.

        The operation process closes the lock for every program it starts (close-on-exec), so
        this needs a process that forked without starting a program; the lock then says
        "running" although the job is over. The recorded worker pid decides: it must no longer
        be a live process group leader of its own."""
        if state.worker_pid is None or not self.paths(job_id).outcome.exists():
            return False
        if self.supervisor_alive(job_id):
            return False  # the supervisor finishes the job itself
        return not _is_group_leader(state.worker_pid)

    def _past_grace(self, job_id: str, record: JobRecord, now: datetime, extra_s: float) -> bool:
        requested = self.read_cancel_request(job_id)
        if requested is None:
            return False
        return (now - requested).total_seconds() >= record.cancel_grace_s + extra_s

    def _enforce_deadline(
        self, job_id: str, record: JobRecord, state: StateFile, now: datetime
    ) -> StateFile:
        """Signal the worker of a cancelled job whose supervisor is dead (the supervisor normally
        does this), without waiting: SIGTERM first, SIGKILL once ``TERM_WAIT_S`` have passed. The
        job is finalised by a later pass, when the lock is free; the signalled job is put in the
        awaiting set so that the caller can wait for it *outside* the directory lock.

        A supervisor that is alive but has done nothing for ``SUPERVISOR_STUCK_S`` past the
        deadline (stopped with SIGSTOP, starved, deadlocked) is killed too: it holds the worker
        lock, so the job could never end otherwise."""
        margin = TERM_WAIT_S + SUPERVISOR_MARGIN_S
        if not self._past_grace(job_id, record, now, margin):
            return state
        if self.supervisor_alive(job_id):
            if not self._past_grace(job_id, record, now, margin + SUPERVISOR_STUCK_S):
                return state
            if state.supervisor_pid is not None:
                _signal_leader(state.supervisor_pid, signal.SIGKILL)
            sig = signal.SIGKILL
        else:
            first = self._termed.setdefault(job_id, time.monotonic())
            sig = signal.SIGKILL if time.monotonic() - first >= TERM_WAIT_S else signal.SIGTERM
        if state.worker_pid is not None:
            _signal_leader(state.worker_pid, sig)
        with self._problems_lock:
            self._awaiting.add(job_id)
        return state

    # ----------------------------------------------------------------- starting

    def maintain_locked(self, *, now: Callable[[], datetime]) -> list[str]:
        """Finish jobs whose workers vanished, then start queued jobs while fewer than the
        stored ``max_concurrent`` run, oldest first; returns the ids started (call under the
        lock).

        Cost: one read of each running job plus, only if a slot is free, the first queued
        jobs; not the number of jobs in the directory.
        """
        self.clean_staging()
        limit = self.max_concurrent()
        running = 0
        for name in self.entry_names("running"):
            entry = parse_entry(name)
            if entry is None:
                continue
            state = self._reconcile_entry(entry, now)
            if state is not None and state.state in ("starting", "running"):
                running += 1
        started: list[str] = []
        # a job queued before this server started waits for its look at the data, and the
        # next call starts it
        if running >= limit or settling():
            return started
        for name in self.entry_names("queued"):
            entry = parse_entry(name)
            if entry is None:
                continue
            state = self._reconcile_entry(entry, now)
            if state is None:
                continue
            if state.state in ("starting", "running"):
                running += 1
            elif state.state == "queued" and running < limit and self._spawn(entry.job_id, now):
                started.append(entry.job_id)
                running += 1
            if running >= limit:
                break
        return started

    def _reconcile_entry(self, entry: IndexEntry, now: Callable[[], datetime]) -> StateFile | None:
        try:
            return self.reconcile_locked(entry.job_id, now=now)
        except UnknownJobError:  # the directory is gone: the entry is stale
            for kind in ("queued", "running"):
                self.unlink_entry(kind, f"{entry.seq:012d}~{entry.job_id}~{entry.project}")
            return None
        except CorruptJobStateError:
            return None  # reported by status and listings; it neither runs nor counts

    def _fail_start(
        self,
        job_id: str,
        record: JobRecord,
        state: StateFile,
        now: datetime,
        message: str,
        exc: BaseException | None = None,
    ) -> StateFile:
        error = JobErrorInfo(
            code="worker_start_failed",
            message=message,
            exception_type=type(exc).__name__ if exc is not None else None,
        )
        self.write_state(
            job_id,
            state.model_copy(
                update={
                    "state": "failed",
                    "started_utc": state.started_utc or now,
                    "finished_utc": now,
                    "error": error,
                }
            ),
            record,
        )
        return self.read_state(job_id)

    def _spawn(self, job_id: str, now: Callable[[], datetime]) -> bool:
        """Start the supervisor of a queued job (under the lock); True if it was started.

        Order: take the worker lock, write ``starting``, start the supervisor, write
        ``running``. Failing to write ``starting`` leaves the job queued (the next call retries);
        failing to start the process fails the job with ``worker_start_failed``; failing to
        write ``running`` is ignored, because the supervisor writes it itself.
        """
        paths = self.paths(job_id)
        record = self.read_record(job_id)
        state = self.read_state(job_id)
        fd = os.open(paths.worker_lock, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False  # a worker already holds it: reconcile promotes the job next time
            started = now()
            try:
                self.write_state(
                    job_id,
                    state.model_copy(
                        update={
                            "state": "starting",
                            "started_utc": started,
                            "start_attempts": state.start_attempts + 1,
                        }
                    ),
                    record,
                )
            except OSError:
                return False  # still queued; nothing was started
            starting = self.read_state(job_id)
            command = [
                sys.executable,
                "-P",
                "-m",
                "orss.services.jobs._worker",
                str(self.root),
                job_id,
                str(fd),
            ]
            try:
                with paths.worker_log.open("ab") as log:
                    process = subprocess.Popen(  # noqa: S603 - fixed command, validated id
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=paths.directory,
                        pass_fds=(fd,),
                        start_new_session=True,
                    )
            except OSError as exc:
                self._fail_start(
                    job_id,
                    record,
                    starting,
                    started,
                    f"the worker process could not be started: {exc}",
                    exc,
                )
                return False
        finally:
            os.close(fd)
        # The supervisor outlives this process, so Popen must not warn about a running child
        # when it is forgotten; a daemon thread reaps the pid so it never stays a zombie.
        process.returncode = 0
        threading.Thread(target=_reap, args=(process.pid,), daemon=True).start()
        # A failure here (disk full, ...) is harmless: the supervisor holds the worker lock and
        # writes "running" itself, and until then a held lock on a "starting" job means running.
        with contextlib.suppress(OSError):
            self.write_state(
                job_id,
                starting.model_copy(update={"state": "running", "supervisor_pid": process.pid}),
                record,
            )
        return True

    def note_worker_pid(self, job_id: str, pid: int, supervisor_pid: int | None = None) -> None:
        """Record that the operation process runs (supervisor, under the lock): the job becomes
        ``running`` if the submitter did not already write that."""
        with self.lock():
            state = self.read_state(job_id)
            if state.state in ("queued", "starting", "running"):
                update: dict[str, object] = {
                    "state": "running",
                    "worker_pid": pid,
                    "started_utc": state.started_utc or utc_now(),
                }
                if supervisor_pid is not None:
                    update["supervisor_pid"] = supervisor_pid
                self.write_state(job_id, state.model_copy(update=update))

    # ----------------------------------------------------------------- deleting

    def delete_locked(self, job_id: str) -> None:
        """Remove a final job: index entries, idempotency key, directory (under the lock).
        Output directories are never touched.

        Raises:
            JobNotFinishedError: the job has not ended.
        """
        record = self.read_record(job_id)
        try:
            state = self.read_state(job_id)
            if state.state not in TERMINAL_STATES:
                raise JobNotFinishedError(
                    f"job {job_id!r} is {state.state}; only a job that has ended "
                    "(succeeded, failed, cancelled) can be deleted. Cancel it first"
                )
        except CorruptJobStateError:
            pass  # a damaged job may be deleted: that is how it is cleaned up
        # The directory goes first, in one rename: from then on the job does not exist, and its
        # index entries and idempotency key point at nothing (a lookup treats that as "no job",
        # and the entries are removed when seen). A crash before the rename changes nothing; a
        # crash after it leaves a job that is gone entirely, never one that is hidden from
        # listings or whose key is released while it still exists.
        graveyard = self.root / ".staging" / f"del-{job_id}-{os.urandom(3).hex()}"
        self.paths(job_id).directory.rename(graveyard)
        with contextlib.suppress(OSError):
            self.drop_entries(record)
        if record.idempotency_key is not None:
            key_file = self.idempotency_file(record.project_root, record.idempotency_key)
            with contextlib.suppress(OSError, ProductError):
                if read_small_text(key_file, 128).strip() == job_id:
                    key_file.unlink()
        shutil.rmtree(graveyard, ignore_errors=True)

    def idempotency_file(self, project_root: str | None, key: str) -> Path:
        """The file recording which job an idempotency key maps to."""
        digest = hashlib.sha256(f"{project_root or ''}\x00{key}".encode()).hexdigest()
        return self.root / "idem" / digest


def _remove_preview(paths: JobPaths) -> None:
    """The live picture of an ended job, and what a writer killed half way left of it."""
    leftovers = paths.directory.glob(".preview.*.tmp")
    for path in (paths.preview_image, paths.preview_state, paths.preview_asked, *leftovers):
        with contextlib.suppress(OSError):
            path.unlink()


def format_internal_error(exc: BaseException) -> str:
    """A bounded traceback text for supervisor failures."""
    return "".join(traceback.format_exception(exc))[-2000:]


__all__ = [
    "DEFAULT_MAX_CONCURRENT",
    "MAX_START_ATTEMPTS",
    "SUPERVISOR_MARGIN_S",
    "SUPERVISOR_STUCK_S",
    "TERM_WAIT_S",
    "IndexEntry",
    "JobStore",
    "crash_error",
    "format_internal_error",
    "parse_entry",
]
