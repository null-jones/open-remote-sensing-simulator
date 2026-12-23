"""Starting without losing a job that ran (item 2) and the hard deadline without a supervisor
(item 4).

Processes: every process started here is a child of this test, tracked, and killed by pid in
the fixture's teardown; nothing is signalled by name.
"""

import contextlib
import errno
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from orss import _os
from orss.services.jobs import JobRunner, JobStatus
from orss.services.jobs import _store as store_module
from orss.services.jobs._layout import StateFile
from orss.services.jobs._store import JobStore

Prepare = Callable[..., Any]
_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows: any signal ends a process
QUICK = {"steps": 1, "step_interval_s": 0}
LONG = {"steps": 100_000, "step_interval_s": 0.05}


@pytest.fixture
def spawned() -> Iterator[list[subprocess.Popen[bytes]]]:
    procs: list[subprocess.Popen[bytes]] = []
    yield procs
    for proc in procs:
        _os.signal_group_leader(proc.pid, force=True)
        with contextlib.suppress(ProcessLookupError):
            proc.kill()  # these pids are processes this fixture started
        proc.wait(timeout=10)
        if proc.stdout is not None:
            proc.stdout.close()


_HOLD_ON_WINDOWS = """
import sys, time
from pathlib import Path
from orss import _os
_os.adopt_lock(int(sys.argv[2]), Path(sys.argv[1]))
time.sleep(600)
"""


def _hold_on_windows(path: Path, fd: int) -> "subprocess.Popen[bytes]":
    """Windows cannot pass the lock on: the sleeping process takes it itself."""
    with _os.open_append(path.parent / "holder.log") as log:
        command = [sys.executable, "-P", "-c", _HOLD_ON_WINDOWS, str(path)]
        return _os.spawn_with_lock(command, fd, path, log=log, cwd=path.parent)


def hold_lock(
    path: Path, procs: list[subprocess.Popen[bytes]], *, new_session: bool = True
) -> subprocess.Popen[bytes]:
    """Start a sleeping process that holds ``flock`` on ``path`` (as a job's worker does)."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    _os.lock(fd, blocking=True)
    if sys.platform == "win32":
        proc = _hold_on_windows(path, fd)
    else:
        proc = subprocess.Popen(
            [sys.executable, "-P", "-c", "import time; time.sleep(600)"],
            pass_fds=(fd,),
            start_new_session=new_session,
        )
    os.close(fd)
    procs.append(proc)
    return proc


def test_starting_is_written_before_the_supervisor_is_spawned(
    make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    real = subprocess.Popen

    def spying(*args: Any, **kwargs: Any) -> Any:
        job_id = args[0][5]
        seen.append(JobStore(kwargs["cwd"].parent).read_state(job_id).state)
        return real(*args, **kwargs)

    monkeypatch.setattr(_os.subprocess, "Popen", spying)
    runner = make_runner()
    job = runner.submit("test.sleep_count", QUICK)
    assert seen == ["starting"]
    assert runner.wait(job.job_id, 60).status.state == "succeeded"


def test_a_spawn_failure_ends_the_job_failed_and_never_leaves_it_starting(
    make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.EAGAIN, "cannot fork")

    monkeypatch.setattr(_os.subprocess, "Popen", refuse)
    runner = make_runner()
    job = runner.submit("test.sleep_count", QUICK)
    assert job.state == "failed"
    assert job.error is not None
    assert job.error.code == "worker_start_failed"
    assert "cannot fork" in job.error.message
    assert next(p.name for p in (runner.jobs_dir / "final").iterdir()).endswith("~failed")
    assert list((runner.jobs_dir / "running").iterdir()) == []
    assert not (
        runner.jobs_dir / job.job_id / "worker.lock"
    ).exists() or not runner._store.is_alive(job.job_id)


def test_the_submitter_dying_after_the_spawn_does_not_make_a_running_job_fail(
    make_runner: Callable[..., JobRunner],
    clean_subprocess_env: dict[str, str],
    poll: Callable[..., Any],
) -> None:
    """The review's finding: a submit killed between spawning and writing ``running`` left
    ``starting``; the next status call marked the job failed although it completed."""
    runner = make_runner()
    script = textwrap.dedent(
        """
        import os, sys
        from orss.services.jobs import JobRunner, OperationRegistry
        from orss.services.jobs._store import JobStore

        original = JobStore.write_state

        def dying(self, job_id, state, record=None):
            if state.state == "running":
                os._exit(0)  # the submitter dies right after the supervisor was spawned
            return original(self, job_id, state, record)

        JobStore.write_state = dying
        runner = JobRunner(sys.argv[1], registry=OperationRegistry.with_builtins())
        runner.submit("test.sleep_count", {"steps": 4, "step_interval_s": 0.1})
        """
    )
    done = subprocess.run(
        [sys.executable, "-P", "-c", script, str(runner.jobs_dir)],
        env=clean_subprocess_env,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    (job_id,) = (j.job_id for j in runner.list_jobs().jobs)
    seen: set[str] = set()

    def finished() -> JobStatus | None:
        status = runner.status(job_id)
        seen.add(status.state)
        return status if status.is_terminal else None

    final = poll(finished)
    assert final.state == "succeeded"
    assert final.error is None
    assert seen <= {"starting", "running", "succeeded"}  # never "failed" or "queued"


def test_a_full_disk_when_writing_running_does_not_fail_the_job(
    make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch, poll: Callable[..., Any]
) -> None:
    original = JobStore.write_state
    hits: list[str] = []

    def full(self: JobStore, job_id: str, state: StateFile, record: Any = None) -> None:
        if state.state == "running" and not hits and state.supervisor_pid is not None:
            hits.append(job_id)
            raise OSError(errno.ENOSPC, "No space left on device")
        original(self, job_id, state, record)

    monkeypatch.setattr(JobStore, "write_state", full)
    runner = make_runner()
    job = runner.submit("test.sleep_count", {"steps": 3, "step_interval_s": 0.05})
    assert hits == [job.job_id]  # the injection really happened at that write
    assert job.state == "starting"  # "running" was not recorded, yet the submit succeeded
    final = poll(lambda: (s := runner.status(job.job_id)).is_terminal and s)
    assert final.state == "succeeded"


def test_a_full_disk_when_writing_starting_leaves_the_job_queued_until_a_later_call(
    make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = JobStore.write_state
    failures = [1]

    def full(self: JobStore, job_id: str, state: StateFile, record: Any = None) -> None:
        if state.state == "starting" and failures[0]:
            failures[0] -= 1
            raise OSError(errno.ENOSPC, "No space left on device")
        original(self, job_id, state, record)

    monkeypatch.setattr(JobStore, "write_state", full)
    runner = make_runner()
    job = runner.submit("test.sleep_count", QUICK)  # does not raise
    assert job.state == "queued"
    assert runner.wait(job.job_id, 60).status.state == "succeeded"


def test_a_held_worker_lock_on_a_queued_or_starting_job_means_running(
    runner: JobRunner, prepare: Prepare, spawned: list[subprocess.Popen[bytes]]
) -> None:
    for job_id, state, seq in (("was-queued", "queued", 1), ("was-starting", "starting", 2)):
        paths = prepare(runner.jobs_dir, job_id, state=state, seq=seq)
        hold_lock(paths.worker_lock, spawned)
        status = runner.status(job_id)
        assert status.state == "running", job_id
        assert status.started_utc is not None
    assert {j.job_id for j in runner.list_jobs(states=["running"]).jobs} == {
        "was-queued",
        "was-starting",
    }


def test_reconcile_itself_promotes_a_starting_job_whose_lock_is_held(
    runner: JobRunner, prepare: Prepare, spawned: list[subprocess.Popen[bytes]]
) -> None:
    """One call, not a later one: ``reconcile_locked`` must not requeue a live ``starting`` job."""
    paths = prepare(runner.jobs_dir, "live", state="starting", seq=1)
    hold_lock(paths.worker_lock, spawned)
    assert reconcile(runner, "live").state == "running"
    assert reconcile(runner, "live").started_utc is not None
    dead = prepare(runner.jobs_dir, "dead", state="starting", seq=2)
    assert dead.directory.is_dir()
    assert reconcile(runner, "dead").state == "queued"  # nobody holds its lock


def test_a_full_disk_when_writing_running_during_a_later_call_does_not_raise(
    make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch, poll: Callable[..., Any]
) -> None:
    original = JobStore.write_state
    plan = {"starting": 1, "running": 1}

    def flaky(self: JobStore, job_id: str, state: StateFile, record: Any = None) -> None:
        if (
            state.state in plan
            and plan[state.state]
            and (state.state == "starting" or state.supervisor_pid is not None)
        ):
            plan[state.state] -= 1
            raise OSError(errno.ENOSPC, "No space left on device")
        original(self, job_id, state, record)

    monkeypatch.setattr(JobStore, "write_state", flaky)
    runner = make_runner()
    job = runner.submit("test.sleep_count", {"steps": 3, "step_interval_s": 0.05})
    assert job.state == "queued"  # the "starting" write failed once
    status = runner.status(job.job_id)  # this call starts it; the "running" write fails; no raise
    assert plan == {"starting": 0, "running": 0}
    assert status.state in ("starting", "running")
    assert poll(lambda: (s := runner.status(job.job_id)).is_terminal and s).state == "succeeded"


def test_a_held_lock_counts_toward_the_concurrency_limit(
    make_runner: Callable[..., JobRunner], prepare: Prepare, spawned: list[subprocess.Popen[bytes]]
) -> None:
    runner = make_runner(max_concurrent=1)
    paths = prepare(runner.jobs_dir, "ghost", state="starting", seq=1)
    hold_lock(paths.worker_lock, spawned)
    waiting = runner.submit("test.sleep_count", QUICK)
    assert waiting.state == "queued"  # the ghost holds the only slot
    assert runner.status("ghost").state == "running"


def test_starting_without_a_worker_goes_back_to_the_queue_and_runs(
    runner: JobRunner, prepare: Prepare
) -> None:
    """The starter died before it spawned anything: nothing ran, so the job is run now."""
    prepare(runner.jobs_dir, "orphan", state="starting", seq=1, parameters=QUICK)
    final = runner.wait("orphan", 60).status
    assert final.state == "succeeded"


def test_a_job_whose_workers_keep_vanishing_fails_after_three_attempts(
    runner: JobRunner, prepare: Prepare
) -> None:
    paths = prepare(runner.jobs_dir, "doomed", state="starting", seq=1, parameters=QUICK)
    paths.state.write_text(
        StateFile(
            state="starting", start_attempts=store_module.MAX_START_ATTEMPTS
        ).model_dump_json()
    )
    status = runner.status("doomed")
    assert status.state == "failed"
    assert status.error is not None
    assert status.error.code == "worker_start_failed"
    assert "3 times" in status.error.message


@pytest.fixture
def quick_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "SUPERVISOR_MARGIN_S", 0.2)
    monkeypatch.setattr(store_module, "TERM_WAIT_S", 0.5)


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        return _os.is_group_leader(pid)  # there it says whether the process runs
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="a job ends with its supervisor: no operation is left to enforce a deadline on",
)
@pytest.mark.parametrize("observer", ["status", "list_jobs", "wait"])
def test_any_observer_enforces_the_deadline_when_the_supervisor_is_dead(
    runner: JobRunner,
    wait_for_start: Callable[..., JobStatus],
    quick_deadline: None,
    poll: Callable[..., Any],
    observer: str,
) -> None:
    job = runner.submit(
        "test.sleep_count",
        {"steps": 1, "step_interval_s": 60, "cooperative": False},
        cancel_grace_s=0.3,
    )
    wait_for_start(runner, job.job_id)
    started = runner.inspect(job.job_id)
    assert started.supervisor_pid is not None
    assert started.worker_pid is not None
    os.kill(started.supervisor_pid, _KILL)  # a process this test started
    poll(lambda: not _supervisor_lock_held(runner, job.job_id))
    runner.cancel(job.job_id)

    def observe() -> JobStatus | None:
        if observer == "status":
            status = runner.status(job.job_id)
        elif observer == "list_jobs":
            (status,) = runner.list_jobs().jobs
        else:
            status = runner.wait(job.job_id, 0.1).status
        return status if status.is_terminal else None

    final = poll(observe)
    assert final.state == "cancelled"
    assert final.cancel_mode == "hard_deadline"
    poll(lambda: not alive(started.worker_pid or 0))  # the operation's process group is gone
    assert not final.cancel_requested


def _supervisor_lock_held(runner: JobRunner, job_id: str) -> bool:
    return bool(runner._store.supervisor_alive(job_id))


def reconcile(runner: JobRunner, job_id: str) -> StateFile:
    """One pass under the lock: signals at most, never waits (see ``settle`` for the end)."""
    store = runner._store
    with store.lock():
        return store.reconcile_locked(job_id, now=lambda: datetime.now(UTC))


def settle(runner: JobRunner, job_id: str) -> StateFile:
    """Call the public path until the job is final: it signals, waits with no lock held, and
    finalises."""
    deadline = time.monotonic() + 30
    while True:
        runner.status(job_id)
        state = runner._store.read_state(job_id)
        if state.state not in ("starting", "running") or time.monotonic() > deadline:
            return state
        time.sleep(0.05)


def old_cancel(paths: Any, seconds_ago: float) -> None:
    from orss.services.jobs._layout import CancelFile

    when = datetime.now(UTC) - timedelta(seconds=seconds_ago)
    paths.cancel_marker.write_text(CancelFile(requested_utc=when).model_dump_json())


def running_job_with_worker(
    runner: JobRunner,
    prepare: Prepare,
    spawned: list[subprocess.Popen[bytes]],
    *,
    new_session: bool = True,
) -> tuple[Any, subprocess.Popen[bytes]]:
    paths = prepare(runner.jobs_dir, "j1", state="running", grace_s=0.1)
    proc = hold_lock(paths.worker_lock, spawned, new_session=new_session)
    state = StateFile(state="running", worker_pid=proc.pid, supervisor_pid=1)
    paths.state.write_text(state.model_dump_json())
    return paths, proc


def test_a_live_supervisor_is_left_to_enforce_its_own_deadline(
    runner: JobRunner,
    prepare: Prepare,
    spawned: list[subprocess.Popen[bytes]],
    quick_deadline: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(store_module, "SUPERVISOR_STUCK_S", 1e9)  # this one is not stuck
    paths, proc = running_job_with_worker(runner, prepare, spawned)
    hold_lock(paths.supervisor_lock, spawned)  # a live supervisor
    old_cancel(paths, 3600)
    assert reconcile(runner, "j1").state == "running"
    assert proc.poll() is None  # nobody signalled the worker


def test_before_grace_plus_margin_nothing_is_terminated(
    runner: JobRunner, prepare: Prepare, spawned: list[subprocess.Popen[bytes]]
) -> None:
    paths, proc = running_job_with_worker(runner, prepare, spawned)
    old_cancel(paths, 1.0)  # past the 0.1 s grace, far inside grace + 2 s + 5 s
    assert reconcile(runner, "j1").state == "running"
    assert proc.poll() is None


def test_a_process_that_is_not_a_session_leader_is_never_signalled(
    runner: JobRunner,
    prepare: Prepare,
    spawned: list[subprocess.Popen[bytes]],
    quick_deadline: None,
) -> None:
    """A recorded pid that is not the group leader we started could be a reused pid."""
    paths, proc = running_job_with_worker(runner, prepare, spawned, new_session=False)
    old_cancel(paths, 3600)
    assert reconcile(runner, "j1").state == "running"
    assert proc.poll() is None


@pytest.mark.skipif(sys.platform == "win32", reason="there are no process groups")
def test_killpg_is_not_even_called_for_a_pid_that_is_not_a_group_leader(
    runner: JobRunner,
    prepare: Prepare,
    spawned: list[subprocess.Popen[bytes]],
    quick_deadline: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    def recording(pid: int, sig: int) -> None:
        calls.append((pid, sig))
        raise ProcessLookupError

    monkeypatch.setattr(store_module.os, "killpg", recording)
    paths, proc = running_job_with_worker(runner, prepare, spawned, new_session=False)
    old_cancel(paths, 3600)
    reconcile(runner, "j1")
    assert calls == []  # not signalled, not even attempted
    proc.kill()


def test_a_dead_supervisor_and_a_leader_pid_are_enough_to_terminate_and_finalise(
    runner: JobRunner,
    prepare: Prepare,
    spawned: list[subprocess.Popen[bytes]],
    quick_deadline: None,
) -> None:
    paths, proc = running_job_with_worker(runner, prepare, spawned)
    old_cancel(paths, 3600)
    first = reconcile(runner, "j1")  # a pass signals; it does not sleep holding the lock
    assert first.state == "running"
    state = settle(runner, "j1")
    assert (state.state, state.cancel_mode) == ("cancelled", "hard_deadline")
    assert proc.wait(timeout=10) == (1 if sys.platform == "win32" else -signal.SIGTERM)
    assert runner.status("j1").state == "cancelled"
    time.sleep(0)  # (no timing assertion: the process is already reaped by wait())


@pytest.mark.skipif(
    sys.platform == "win32", reason="SIGTERM cannot be ignored: ending a process is immediate"
)
def test_sigterm_ignored_escalates_to_sigkill(
    runner: JobRunner,
    prepare: Prepare,
    spawned: list[subprocess.Popen[bytes]],
    quick_deadline: None,
) -> None:
    paths = prepare(runner.jobs_dir, "j1", state="running", grace_s=0.1)
    fd = os.open(paths.worker_lock, os.O_RDWR | os.O_CREAT, 0o644)
    _os.lock(fd, blocking=True)
    stubborn = subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(600)",
        ],
        pass_fds=(fd,),
        start_new_session=True,
        stdout=subprocess.PIPE,
    )
    spawned.append(stubborn)
    os.close(fd)
    assert stubborn.stdout is not None
    assert stubborn.stdout.readline().strip() == b"ready"  # the handler is installed
    paths.state.write_text(StateFile(state="running", worker_pid=stubborn.pid).model_dump_json())
    old_cancel(paths, 3600)
    assert settle(runner, "j1").state == "cancelled"
    assert stubborn.wait(timeout=10) == -signal.SIGKILL


def test_a_dead_worker_past_its_deadline_is_cancelled_not_crashed(
    runner: JobRunner, prepare: Prepare
) -> None:
    paths = prepare(runner.jobs_dir, "j1", state="running", grace_s=0.1)
    old_cancel(paths, 3600)
    status = runner.status("j1")
    assert (status.state, status.cancel_mode) == ("cancelled", "hard_deadline")


def test_a_dead_worker_inside_its_grace_period_is_a_crash(
    runner: JobRunner, prepare: Prepare
) -> None:
    paths = prepare(runner.jobs_dir, "j1", state="running", grace_s=3600)
    old_cancel(paths, 1)
    status = runner.status("j1")
    assert status.state == "failed"
    assert status.error is not None
    assert status.error.code == "worker_crashed"
