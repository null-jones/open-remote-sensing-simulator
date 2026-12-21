"""Reading and writing the jobs directory, finishing jobs, and starting queued ones.

All state transitions happen under the directory's global lock (``<jobs_dir>/.lock``), which
the kernel releases if its holder dies. Readers take no lock: files are replaced atomically.

Liveness of a job's processes is the ``worker.lock`` file: the runner locks it with ``flock``
before spawning the supervisor and passes the descriptor on; the supervisor passes it to the
operation process. The kernel keeps the lock while any holder lives and drops it when the last
dies, however it dies, so "is this job still alive" never depends on process ids.
"""

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from orss.errors import CorruptJobStateError, InvalidJobRequestError, UnknownJobError
from orss.services.jobs._files import (
    file_lock,
    lock_is_held,
    read_bounded,
    tail_lines,
    write_atomic,
)
from orss.services.jobs._layout import (
    JOB_ID_PATTERN,
    PARTIAL_MARKER_NAME,
    JobPaths,
    JobRecord,
    OutcomeFile,
    ProgressFile,
    StateFile,
)
from orss.services.jobs.models import JOB_SCHEMA_VERSION, TERMINAL_STATES, JobErrorInfo

_M = TypeVar("_M", bound=BaseModel)

MAX_STATE_FILE_BYTES = 1 << 20
MAX_OUTCOME_FILE_BYTES = 64 << 20
_CRASH_DETAIL_LINES = 20
_CRASH_DETAIL_CHARS = 2000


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


def reap_children(pids: list[int]) -> None:
    """Collect finished supervisors started by this process (so they do not stay zombies)
    and forget them; running ones stay in ``pids``."""
    alive = []
    for pid in pids:
        try:
            done, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            continue
        if done == 0:
            alive.append(pid)
    pids[:] = alive


class JobStore:
    """The jobs directory: files of every job, the global lock, finishing and starting jobs."""

    def __init__(self, jobs_dir: str | os.PathLike[str]) -> None:
        try:
            path = Path(os.fspath(jobs_dir)).absolute()
        except (TypeError, ValueError) as exc:
            raise InvalidJobRequestError(
                f"jobs_dir must be a path, got {jobs_dir!r}: {exc}"
            ) from exc
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise InvalidJobRequestError(
                f"cannot use {str(path)!r} as the jobs directory: {exc}. Give a writable "
                "directory (it is created if missing)"
            ) from exc
        self.root = path
        self.final_ids: set[str] = set()
        """Jobs seen in a final state (they never change again); scans skip them."""

    # ----------------------------------------------------------------- paths and ids

    def paths(self, job_id: str) -> JobPaths:
        """Paths of ``job_id``'s files.

        Raises:
            InvalidJobRequestError: ``job_id`` is not a valid id (this also blocks path
                traversal: ids are 1-64 characters of letters, digits, ``_`` and ``-``).
        """
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            raise InvalidJobRequestError(
                f"invalid job id {job_id!r}: use 1-64 characters from A-Z a-z 0-9 _ -, "
                "starting with a letter or digit"
            )
        return JobPaths(self.root / job_id)

    def job_ids(self) -> list[str]:
        """Ids of all job directories (hidden and unrelated entries are ignored)."""
        ids = []
        for entry in self.root.iterdir():
            if JOB_ID_PATTERN.fullmatch(entry.name) and entry.is_dir() and not entry.is_symlink():
                ids.append(entry.name)
        return sorted(ids)

    def lock(self) -> contextlib.AbstractContextManager[None]:
        """The global lock; do not nest."""
        return file_lock(self.root / ".lock")

    def next_seq(self) -> int:
        """Next queue sequence number (call under the lock)."""
        path = self.root / ".seq"
        try:
            last = int(read_bounded(path, 32).strip())
        except (OSError, ValueError):
            last = self._highest_seq()
        write_atomic(path, str(last + 1))
        return last + 1

    def _highest_seq(self) -> int:
        highest = 0
        for job_id in self.job_ids():
            with contextlib.suppress(CorruptJobStateError, UnknownJobError):
                highest = max(highest, self.read_record(job_id).seq)
        return highest

    # ----------------------------------------------------------------- reading

    def _read_model(self, path: Path, model: type[_M], what: str, limit: int) -> _M:
        try:
            text = read_bounded(path, limit)
        except FileNotFoundError:
            raise CorruptJobStateError(
                f"{what} file {str(path)!r} is missing; the job directory is damaged. Remove "
                "the directory if the job is not needed"
            ) from None
        except OSError as exc:
            raise CorruptJobStateError(f"{what} file {str(path)!r} cannot be read: {exc}") from exc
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
            known = self.job_ids()
            raise UnknownJobError(
                f"no job {job_id!r} in {str(self.root)!r}; "
                + (
                    f"known job ids include: {', '.join(known[-5:])}"
                    if known
                    else "there are no jobs"
                ),
                valid=known[-5:],
            )
        return paths

    def read_record(self, job_id: str) -> JobRecord:
        """``job.json`` of ``job_id`` (UnknownJobError, CorruptJobStateError)."""
        paths = self.require_job(job_id)
        return self._read_model(paths.record, JobRecord, "job record", MAX_STATE_FILE_BYTES)

    def read_state(self, job_id: str) -> StateFile:
        """``state.json`` of ``job_id`` (UnknownJobError, CorruptJobStateError)."""
        paths = self.require_job(job_id)
        state = self._read_model(paths.state, StateFile, "job state", MAX_STATE_FILE_BYTES)
        if state.state in TERMINAL_STATES:
            self.final_ids.add(job_id)
        return state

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

    def write_state(self, job_id: str, state: StateFile) -> None:
        """Replace ``state.json`` atomically (call under the lock)."""
        write_atomic(self.paths(job_id).state, state.model_dump_json())
        if state.state in TERMINAL_STATES:
            self.final_ids.add(job_id)

    def read_outcome(self, job_id: str) -> OutcomeFile | None:
        """``outcome.json``, or ``None`` if the operation process never wrote a valid one."""
        path = self.paths(job_id).outcome
        if not path.exists():
            return None
        try:
            return self._read_model(path, OutcomeFile, "job outcome", MAX_OUTCOME_FILE_BYTES)
        except CorruptJobStateError:
            return None

    def is_alive(self, job_id: str) -> bool:
        """True while the supervisor or the operation process of ``job_id`` holds the job's lock."""
        return lock_is_held(self.paths(job_id).worker_lock)

    # ----------------------------------------------------------------- finishing

    def finalize(
        self,
        job_id: str,
        *,
        now: float,
        exit_code: int | None = None,
        hard_cancelled: bool = False,
    ) -> StateFile:
        """Move a running job to its final state; a job already final is returned unchanged.

        The operation process's ``outcome.json`` decides if there is one. Otherwise the job
        was cancelled by the hard deadline (``hard_cancelled``) or the worker crashed, and
        ``exit_code`` (negative: killed by that signal; ``None``: unknown) is recorded.
        """
        with self.lock():
            return self.finalize_locked(
                job_id, now=now, exit_code=exit_code, hard_cancelled=hard_cancelled
            )

    def finalize_locked(
        self, job_id: str, *, now: float, exit_code: int | None, hard_cancelled: bool
    ) -> StateFile:
        """:meth:`finalize` for a caller that already holds the lock."""
        paths = self.paths(job_id)
        record = self.read_record(job_id)
        try:
            state = self.read_state(job_id)
        except CorruptJobStateError:
            state = StateFile(state="running")  # rebuilt from what survives
        if state.state in TERMINAL_STATES:
            return state
        outcome = self.read_outcome(job_id)
        update: dict[str, object] = {"finished_at": now, "exit_code": exit_code}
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
            final = final.model_copy(update={"outputs_partial": self._mark_partial(record, final)})
        self.write_state(job_id, final)
        return final

    @staticmethod
    def _mark_partial(record: JobRecord, state: StateFile) -> bool:
        directory = Path(record.output_dir or "")
        if not directory.is_dir():
            return False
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
            write_atomic(directory / PARTIAL_MARKER_NAME, json.dumps(marker, indent=2))
        except OSError:
            return False
        return True

    # ----------------------------------------------------------------- starting

    def start_queued(
        self,
        *,
        max_concurrent: int,
        now: Callable[[], float],
        children: list[int] | None = None,
    ) -> list[str]:
        """Finish jobs whose workers vanished, then start queued jobs while fewer than
        ``max_concurrent`` run, oldest first. Takes the global lock; returns the ids started.

        ``children`` collects the supervisors' process ids so the caller can reap them with
        :func:`reap_children`.
        """
        with self.lock():
            return self.start_queued_locked(
                max_concurrent=max_concurrent, now=now, children=children
            )

    def start_queued_locked(
        self,
        *,
        max_concurrent: int,
        now: Callable[[], float],
        children: list[int] | None = None,
    ) -> list[str]:
        """:meth:`start_queued` for a caller that already holds the lock."""
        running = 0
        queued: list[tuple[int, str]] = []
        for job_id in self.job_ids():
            if job_id in self.final_ids:
                continue
            try:
                state = self.read_state(job_id)
                if state.state == "running":
                    if self.is_alive(job_id):
                        running += 1
                    else:
                        self.finalize_locked(
                            job_id, now=now(), exit_code=None, hard_cancelled=False
                        )
                elif state.state == "queued":
                    queued.append((self.read_record(job_id).seq, job_id))
            except (CorruptJobStateError, UnknownJobError):
                continue  # reported by status and listings; it neither runs nor counts
        started = []
        for _, job_id in sorted(queued):
            if running >= max_concurrent:
                break
            self._spawn(job_id, now(), max_concurrent, children)
            started.append(job_id)
            running += 1
        return started

    def _spawn(
        self,
        job_id: str,
        now: float,
        max_concurrent: int,
        children: list[int] | None,
    ) -> None:
        paths = self.paths(job_id)
        fd = os.open(paths.worker_lock, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            command = [
                sys.executable,
                "-P",
                "-m",
                "orss.services.jobs._worker",
                str(self.root),
                job_id,
                str(fd),
                str(max_concurrent),
            ]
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
            error = JobErrorInfo(
                code="worker_start_failed",
                message=f"the worker process could not be started: {exc}",
                exception_type=type(exc).__name__,
            )
            self.write_state(
                job_id, StateFile(state="failed", started_at=now, finished_at=now, error=error)
            )
            return
        finally:
            os.close(fd)
        # The supervisor is meant to outlive this process, so Popen must not warn about a
        # running child when it is forgotten; this module reaps the pid itself (reap_children).
        process.returncode = 0
        if children is not None:
            children.append(process.pid)
        self.write_state(
            job_id, StateFile(state="running", started_at=now, supervisor_pid=process.pid)
        )

    def note_worker_pid(self, job_id: str, pid: int) -> None:
        """Record the operation process id in ``state.json`` (supervisor, under the lock)."""
        with self.lock():
            state = self.read_state(job_id)
            if state.state == "running":
                self.write_state(job_id, state.model_copy(update={"worker_pid": pid}))
