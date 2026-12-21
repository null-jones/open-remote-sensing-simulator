"""The supervisor: one per running job, started by the runner in a fresh interpreter.

``python -P -m orss.services.jobs._worker <jobs_dir> <job_id> <lock_fd> <max_concurrent>``

It starts the operation process (``_child``), watches it, enforces the hard deadline after a
cancel request, records how the operation process ended (including its exit status and the
signal that killed it), and starts the next queued job. It runs detached from whoever
submitted the job, so the job outlives the submitting process.
"""

import contextlib
import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable

from orss.services.jobs._store import JobStore
from orss.services.jobs.models import JobErrorInfo

__all__ = ["main", "supervise"]

_TERM_WAIT_S = 2.0


def _signal_group(pid: int, sig: signal.Signals) -> None:
    """Signal the process group created for the operation process (``setsid`` made it a leader)."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


def supervise(
    jobs_dir: str,
    job_id: str,
    lock_fd: int,
    max_concurrent: int,
    *,
    poll_interval_s: float = 0.05,
    clock: Callable[[], float] = time.time,
) -> int:
    """Run job ``job_id`` to its final state; returns the supervisor's exit status.

    ``lock_fd`` is an open descriptor holding the job's ``worker.lock``; it is passed on to the
    operation process so the lock lasts as long as either lives.
    """
    store = JobStore(jobs_dir)
    paths = store.paths(job_id)
    record = store.read_record(job_id)
    child: subprocess.Popen[bytes] | None = None
    try:
        with paths.worker_log.open("ab") as log:
            child = subprocess.Popen(  # noqa: S603 - fixed command, validated id
                [sys.executable, "-P", "-m", "orss.services.jobs._child", str(store.root), job_id],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=paths.directory,
                pass_fds=(lock_fd,),
                start_new_session=True,
            )
        store.note_worker_pid(job_id, child.pid)
        cancel_seen: float | None = None
        hard_cancelled = False
        while child.poll() is None:
            if paths.cancel_marker.exists():
                now = time.monotonic()
                if cancel_seen is None:
                    cancel_seen = now
                elif now - cancel_seen >= record.cancel_grace_s:
                    hard_cancelled = True
                    _signal_group(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=_TERM_WAIT_S)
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
        with contextlib.suppress(Exception):
            store.start_queued(max_concurrent=max_concurrent, now=clock)
    return 0


def _record_internal_error(store: JobStore, job_id: str, exc: BaseException, now: float) -> None:
    with store.lock():
        state = store.read_state(job_id)
        if state.state != "running":
            return
        error = JobErrorInfo(
            code="worker_crashed",
            message=f"the job supervisor failed: {exc}",
            exception_type=type(exc).__name__,
            detail="".join(traceback.format_exception(exc))[-2000:],
        )
        store.write_state(
            job_id, state.model_copy(update={"state": "failed", "finished_at": now, "error": error})
        )


def main(argv: list[str]) -> int:
    """Entry point: ``<jobs_dir> <job_id> <lock_fd> <max_concurrent>``."""
    jobs_dir, job_id, lock_fd, max_concurrent = argv
    return supervise(jobs_dir, job_id, int(lock_fd), int(max_concurrent))


if __name__ == "__main__":
    # A broken supervisor must not die silently; main() has recorded the failure already.
    try:
        code = main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        code = 1
    sys.exit(code)
