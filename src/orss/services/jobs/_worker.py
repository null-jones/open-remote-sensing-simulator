"""The supervisor: one per running job, started by the runner in a fresh interpreter.

``python -P -m orss.services.jobs._worker <jobs_dir> <job_id> <lock_fd>``

It starts the operation process (``_child``), watches it, enforces the hard deadline after a
cancel request, keeps ``worker.log`` bounded, records how the operation process ended (including
its exit status and the signal that killed it), and starts the next queued job. It runs detached
from whoever submitted the job (a session leader of its own), so the job outlives the submitting
process. It holds ``supervisor.lock`` for its whole life: a job whose worker lock is held but
whose supervisor lock is free has lost its supervisor, and any status call then enforces the
deadline itself (see ``JobStore.reconcile_locked``).
"""

import contextlib
import fcntl
import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from orss.services.jobs._layout import MAX_WORKER_LOG_BYTES
from orss.services.jobs._store import TERM_WAIT_S, JobStore, format_internal_error
from orss.services.jobs.models import JobErrorInfo, utc_now

__all__ = ["main", "supervise"]


def _signal_group(pid: int, sig: signal.Signals) -> None:
    """Signal the process group created for the operation process (``setsid`` made it a leader)."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


def _bound_log(path: os.PathLike[str] | str, limit: int) -> None:
    """Clear ``worker.log`` once it passes ``limit`` bytes. Both processes append (O_APPEND), so
    writing continues at the new end; the log then keeps the most recent output."""
    with contextlib.suppress(OSError):
        if Path(path).stat().st_size > limit:
            os.truncate(path, 0)


def supervise(
    jobs_dir: str,
    job_id: str,
    lock_fd: int,
    *,
    poll_interval_s: float = 0.05,
    clock: Callable[[], datetime] = utc_now,
) -> int:
    """Run job ``job_id`` to its final state; returns the supervisor's exit status.

    ``lock_fd`` is an open descriptor holding the job's ``worker.lock``; it is passed on to the
    operation process so the lock lasts as long as either lives. The concurrency limit used to
    start the next job is read from the jobs directory, not passed in.
    """
    store = JobStore(jobs_dir)
    paths = store.paths(job_id)
    own_lock = os.open(paths.supervisor_lock, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held until this process exits
    record = store.read_record(job_id)
    child: subprocess.Popen[bytes] | None = None
    try:
        with paths.worker_log.open("ab") as log:
            child = subprocess.Popen(  # noqa: S603 - fixed command, validated id
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "orss.services.jobs._child",
                    str(store.root),
                    job_id,
                    str(
                        lock_fd
                    ),  # the child makes it close-on-exec: programs it starts never hold it
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=paths.directory,
                pass_fds=(lock_fd,),
                start_new_session=True,
            )
        store.note_worker_pid(job_id, child.pid, os.getpid())
        cancel_seen: float | None = None
        hard_cancelled = False
        while child.poll() is None:
            _bound_log(paths.worker_log, MAX_WORKER_LOG_BYTES)
            if paths.cancel_marker.exists():
                now = time.monotonic()
                if cancel_seen is None:
                    cancel_seen = now
                elif now - cancel_seen >= record.cancel_grace_s:
                    hard_cancelled = True
                    _signal_group(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=TERM_WAIT_S)
                    except subprocess.TimeoutExpired:
                        _signal_group(child.pid, signal.SIGKILL)
                        child.wait()
                    break
            time.sleep(poll_interval_s)
        store.finalize(
            job_id, now=clock(), exit_code=child.returncode, hard_cancelled=hard_cancelled
        )
    except BaseException as exc:
        # Whatever went wrong, the job must not stay "running", nor keep a worker nobody watches.
        if child is not None and child.poll() is None:
            _signal_group(child.pid, signal.SIGKILL)
            child.wait()
        with contextlib.suppress(Exception):
            _record_internal_error(store, job_id, exc, clock())
        raise
    finally:
        with contextlib.suppress(Exception), store.lock():
            store.maintain_locked(now=clock)
    return 0


def _record_internal_error(store: JobStore, job_id: str, exc: BaseException, now: datetime) -> None:
    with store.lock():
        state = store.read_state(job_id)
        if state.state not in ("starting", "running"):
            return
        error = JobErrorInfo(
            code="worker_crashed",
            message=f"the job supervisor failed: {exc}",
            exception_type=type(exc).__name__,
            detail=format_internal_error(exc),
        )
        store.write_state(
            job_id,
            state.model_copy(update={"state": "failed", "finished_utc": now, "error": error}),
        )


def main(argv: list[str]) -> int:
    """Entry point: ``<jobs_dir> <job_id> <lock_fd>``."""
    jobs_dir, job_id, lock_fd = argv
    return supervise(jobs_dir, job_id, int(lock_fd))


if __name__ == "__main__":
    # A broken supervisor must not die silently; main() has recorded the failure already.
    try:
        code = main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        code = 1
    sys.exit(code)
