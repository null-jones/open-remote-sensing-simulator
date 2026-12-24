"""Robustness found by the adversarial review: a damaged index, a stray process holding the
job's lock, deadlines enforced without holding the directory lock, a stopped supervisor,
markers only in directories a job prepared, directory products, and the bounds of ``wait``."""

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from orss import _os
from orss.errors import InvalidJobRequestError, UnsafeJobOutputError
from orss.services.jobs import JobRunner, OutputDirectory
from orss.services.jobs import _store as store_module
from orss.services.jobs._files import lock_is_held
from orss.services.jobs._layout import CancelFile, StateFile
from orss.services.jobs._safedir import open_chain
from orss.services.jobs.context import CancellationToken, JobContext, ProgressReporter
from orss.services.projects import create_project

_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows: any signal ends a process
QUICK = {"steps": 1, "step_interval_s": 0}
LONG = {"steps": 100_000, "step_interval_s": 0.05}


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        return _os.is_group_leader(pid)  # there it says whether the process runs
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def spawned() -> Iterator[list[subprocess.Popen[bytes]]]:
    procs: list[subprocess.Popen[bytes]] = []
    yield procs
    for proc in procs:  # processes this fixture started
        _os.signal_group_leader(proc.pid, force=True)
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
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


def hold(path: Path, procs: list[subprocess.Popen[bytes]]) -> subprocess.Popen[bytes]:
    """A sleeping session leader holding ``flock`` on ``path``, as a job's processes do."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    _os.lock(fd, blocking=True)
    if sys.platform == "win32":
        proc = _hold_on_windows(path, fd)
    else:
        proc = subprocess.Popen(
            [sys.executable, "-P", "-c", "import time; time.sleep(600)"],
            pass_fds=(fd,),
            start_new_session=True,
        )
    os.close(fd)
    procs.append(proc)
    return proc


def old_cancel(paths: Any, seconds_ago: float) -> None:
    when = datetime.now(UTC) - timedelta(seconds=seconds_ago)
    paths.cancel_marker.write_text(CancelFile(requested_utc=when).model_dump_json())


@pytest.fixture
def quick_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "SUPERVISOR_MARGIN_S", 0.2)
    monkeypatch.setattr(store_module, "TERM_WAIT_S", 0.5)
    monkeypatch.setattr(store_module, "SUPERVISOR_STUCK_S", 0.5)


# ----------------------------------------------------------------- the index


def test_a_directory_planted_in_the_index_is_a_problem_not_an_exception(
    runner: JobRunner, prepare: Any
) -> None:
    done = runner.submit("test.sleep_count", QUICK)
    runner.wait(done.job_id, 60)
    for kind in ("queued", "running"):
        (runner.jobs_dir / kind / f"{900:012d}~job-eeeeeeeeeeee~-").mkdir()
    (runner.jobs_dir / "final" / "garbage-name").write_text("x")
    job = runner.submit("test.sleep_count", QUICK)  # every call keeps working
    assert runner.status(job.job_id).job_id == job.job_id
    runner.wait(job.job_id, 60)
    listing = runner.list_jobs()
    assert {j.job_id for j in listing.jobs} == {done.job_id, job.job_id}
    paths = {p.path for p in listing.problems}
    assert f"queued/{900:012d}~job-eeeeeeeeeeee~-" in paths
    assert f"running/{900:012d}~job-eeeeeeeeeeee~-" in paths
    assert "final/garbage-name" in paths
    assert {p.code for p in listing.problems} == {"index_entry_unusable"}
    assert str(runner.jobs_dir) not in " ".join(p.message for p in listing.problems)


def test_rebuild_index_removes_stray_entries_files_links_and_directories(
    runner: JobRunner, tmp_path: Path
) -> None:
    job = runner.submit("test.sleep_count", QUICK)
    runner.wait(job.job_id, 60)
    (runner.jobs_dir / "queued" / f"{800:012d}~job-aaaaaaaaaaaa~-").write_text("")
    (runner.jobs_dir / "running" / "x").mkdir()
    (runner.jobs_dir / "running" / "x" / "inner").write_text("1")
    (runner.jobs_dir / "final" / "link").symlink_to(tmp_path)
    (runner.jobs_dir / "final" / "stale~name").write_text("")
    assert runner.rebuild_index() == 1
    assert sorted(p.name for p in (runner.jobs_dir / "queued").iterdir()) == []
    assert sorted(p.name for p in (runner.jobs_dir / "running").iterdir()) == []
    assert len(list((runner.jobs_dir / "final").iterdir())) == 1
    assert tmp_path.exists()  # the link was removed, not followed
    assert runner.list_jobs().problems == ()


def test_prune_trusts_state_json_not_a_wrong_final_index_entry(
    runner: JobRunner, prepare: Any
) -> None:
    ok = runner.submit("test.sleep_count", QUICK)
    bad = runner.submit("test.fail", {})
    for job in (ok, bad):
        runner.wait(job.job_id, 60)
    final = runner.jobs_dir / "final"
    (entry,) = [p for p in final.iterdir() if ok.job_id in p.name]
    entry.rename(final / entry.name.replace("~succeeded", "~failed"))  # the index lies
    assert runner.prune(0, states=["failed"]).deleted == (bad.job_id,)  # not the succeeded one
    assert runner.status(ok.job_id).state == "succeeded"
    assert runner.list_jobs().total == 1


def test_a_wrong_final_entry_for_a_failed_job_does_not_stop_it_being_pruned_later(
    runner: JobRunner,
) -> None:
    bad = runner.submit("test.fail", {})
    runner.wait(bad.job_id, 60)
    final = runner.jobs_dir / "final"
    (entry,) = list(final.iterdir())
    entry.rename(final / entry.name.replace("~failed", "~succeeded"))
    assert runner.prune(0, states=["failed"]).deleted == ()  # the index decides the candidates
    assert runner.prune(0).deleted == (bad.job_id,)  # state.json decides the deletion


def test_prune_reads_the_state_again_under_the_lock_before_deleting(
    runner: JobRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first pass reads without the lock; what it saw may no longer hold at the delete."""
    job = runner.submit("test.sleep_count", QUICK)
    runner.wait(job.job_id, 60)
    real = store_module.JobStore.read_state
    reads: list[str] = []

    def first_read_is_out_of_date(self: Any, job_id: str) -> StateFile:
        state = real(self, job_id)
        reads.append(job_id)
        return state.model_copy(update={"state": "failed"}) if len(reads) == 1 else state

    monkeypatch.setattr(store_module.JobStore, "read_state", first_read_is_out_of_date)
    entry = next((runner.jobs_dir / "final").iterdir())
    entry.rename(entry.with_name(entry.name.replace("~succeeded", "~failed")))
    assert runner.prune(0, states=["failed"]).deleted == ()
    assert len(reads) >= 2
    assert (runner.jobs_dir / job.job_id).is_dir()


# ----------------------------------------------------------------- a stray process holding the lock


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="only POSIX can fork or leave a process holding a lock; a job object ends both",
)
@pytest.mark.parametrize("mode", ["grandchild", "fork_holder"])
def test_a_stray_process_holding_the_lock_does_not_keep_a_finished_job_running(
    runner: JobRunner, poll: Callable[..., Any], mode: str
) -> None:
    job = runner.submit(
        "test.stress", {"mode": mode, "delay_s": 1.5, "interval_s": 40, "note": "x"}
    )
    details = poll(lambda: (d := runner.inspect(job.job_id)).worker_pid and d.supervisor_pid and d)
    os.kill(details.supervisor_pid, _KILL)  # processes this test started
    stray: int | None = None
    try:
        final = runner.wait(job.job_id, 40).status
        assert final.state == "succeeded"
        stray = int(runner.result(job.job_id).result["text"])  # type: ignore[index,arg-type]
        assert alive(stray)  # the job ended although the stray process still runs
    finally:
        if stray is None:
            with contextlib.suppress(Exception):
                stray = int(runner.result(job.job_id).result["text"])  # type: ignore[index,arg-type]
        if stray:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(stray, _KILL)  # the pid the operation reported


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="no lock is passed on, and the job object ends what a job started",
)
def test_the_lock_descriptor_is_not_inherited_by_programs_the_operation_starts(
    runner: JobRunner, poll: Callable[..., Any]
) -> None:
    job = runner.submit("test.stress", {"mode": "grandchild", "interval_s": 40})
    final = runner.wait(job.job_id, 40).status
    stray = int(runner.result(job.job_id).result["text"])  # type: ignore[index,arg-type]
    try:
        assert final.state == "succeeded"
        assert alive(stray)
        # the supervisor exits a moment after the final state; once it has, nothing holds the lock
        poll(lambda: not lock_is_held(runner.jobs_dir / job.job_id / "worker.lock"))
        assert alive(stray)  # freed while the program it started still runs: not inherited
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(stray, _KILL)


# ----------------------------------------------------------------- the deadline path


@pytest.mark.skipif(
    sys.platform == "win32", reason="SIGTERM cannot be ignored: ending a process is immediate"
)
def test_enforcing_a_deadline_never_sleeps_while_holding_the_directory_lock(
    runner: JobRunner,
    prepare: Any,
    spawned: list[subprocess.Popen[bytes]],
    quick_deadline: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = prepare(runner.jobs_dir, "j1", state="running", grace_s=0.1)
    stubborn = subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(600)",
        ],
        pass_fds=(fd := os.open(paths.worker_lock, os.O_RDWR | os.O_CREAT),),
        start_new_session=True,
        stdout=subprocess.PIPE,
    )
    _os.lock(fd, blocking=True)
    os.close(fd)
    spawned.append(stubborn)
    assert stubborn.stdout is not None
    assert stubborn.stdout.readline().strip() == b"ready"
    paths.state.write_text(StateFile(state="running", worker_pid=stubborn.pid).model_dump_json())
    old_cancel(paths, 3600)
    sleeps: list[bool] = []
    real_sleep = time.sleep

    def held_throughout() -> bool:
        """Held by the sleeper itself, which cannot let go meanwhile. Someone else's hold is
        short: a process being started elsewhere inherits a probe's descriptor until it runs."""
        for _ in range(200):
            if not lock_is_held(runner.jobs_dir / ".lock"):
                return False
            real_sleep(0.005)
        return True

    def spy(seconds: float) -> None:
        sleeps.append(held_throughout())
        real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", spy)
    assert runner.status("j1").state == "cancelled"
    assert len(sleeps) >= 3  # it really waited for the stubborn process
    assert sleeps == [False] * len(sleeps)  # and never with the lock held
    assert stubborn.wait(timeout=10) == -signal.SIGKILL


@pytest.mark.skipif(sys.platform == "win32", reason="a process cannot be stopped with a signal")
def test_a_stopped_supervisor_does_not_block_the_deadline_for_ever(
    runner: JobRunner,
    prepare: Any,
    spawned: list[subprocess.Popen[bytes]],
    quick_deadline: None,
) -> None:
    """Decision: a supervisor that is still alive ``SUPERVISOR_STUCK_S`` past the deadline has not
    ended the job (stopped, starved or deadlocked), so a status call kills it and the worker."""
    paths = prepare(runner.jobs_dir, "j1", state="running", grace_s=0.1)
    worker = hold(paths.worker_lock, spawned)
    supervisor = hold(paths.supervisor_lock, spawned)
    os.kill(supervisor.pid, signal.SIGSTOP)  # a stopped process is alive and silent
    paths.state.write_text(
        StateFile(
            state="running", worker_pid=worker.pid, supervisor_pid=supervisor.pid
        ).model_dump_json()
    )
    old_cancel(paths, 3600)
    deadline = time.monotonic() + 30
    while runner.status("j1").state == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    final = runner.status("j1")
    assert (final.state, final.cancel_mode) == ("cancelled", "hard_deadline")
    assert worker.wait(timeout=10) == -signal.SIGKILL
    assert supervisor.wait(timeout=10) == -signal.SIGKILL


def test_a_live_supervisor_is_not_killed_before_the_stuck_period(
    runner: JobRunner,
    prepare: Any,
    spawned: list[subprocess.Popen[bytes]],
    monkeypatch: pytest.MonkeyPatch,
    quick_deadline: None,
) -> None:
    monkeypatch.setattr(store_module, "SUPERVISOR_STUCK_S", 1e9)
    paths = prepare(runner.jobs_dir, "j1", state="running", grace_s=0.1)
    worker = hold(paths.worker_lock, spawned)
    supervisor = hold(paths.supervisor_lock, spawned)
    paths.state.write_text(
        StateFile(
            state="running", worker_pid=worker.pid, supervisor_pid=supervisor.pid
        ).model_dump_json()
    )
    old_cancel(paths, 3600)
    assert runner.status("j1").state == "running"
    assert worker.poll() is None
    assert supervisor.poll() is None


@pytest.mark.parametrize("who", ["supervisor", "status"])
def test_the_cancel_grace_is_neither_ignored_nor_exceeded_by_much(
    runner: JobRunner,
    wait_for_start: Callable[..., Any],
    quick_deadline: None,
    who: str,
) -> None:
    """Both enforcers: the supervisor (alive) and a status call (supervisor killed). Not before
    the grace, and within grace + the SIGTERM wait + a margin ten times as large."""
    if who == "status" and sys.platform == "win32":
        pytest.skip("on Windows the worker ends with its supervisor, so no grace runs out")
    grace = 1.5
    job = runner.submit(
        "test.sleep_count",
        {"steps": 1, "step_interval_s": 60, "cooperative": False},
        cancel_grace_s=grace,
    )
    wait_for_start(runner, job.job_id)
    if who == "status":
        os.kill(runner.inspect(job.job_id).supervisor_pid or 0, _KILL)
    began = time.monotonic()
    runner.cancel(job.job_id)
    status = runner.wait(job.job_id, 60).status
    elapsed = time.monotonic() - began
    assert status.cancel_mode == "hard_deadline"
    assert elapsed >= grace  # never earlier: time can only add to it
    assert elapsed < 10 * (grace + 2.0 + 5.0)


@pytest.mark.skipif(
    sys.platform == "win32", reason="the lock cannot be handed to an operation process"
)
def test_a_worker_whose_supervisor_never_recorded_it_can_still_be_cancelled(
    runner: JobRunner,
    prepare: Any,
    spawned: list[subprocess.Popen[bytes]],
    poll: Callable[..., Any],
    quick_deadline: None,
) -> None:
    """The supervisor starts the worker and then records its pid. If it dies in between, only
    the worker itself can say which process to stop; without that a cancelled job ran to its
    end. Here the worker is started without any supervisor, so nobody else records it."""
    paths = prepare(
        runner.jobs_dir,
        "j1",
        state="running",
        parameters={"steps": 10, "step_interval_s": 60, "cooperative": False},
        grace_s=0.1,
    )
    fd = os.open(paths.worker_lock, os.O_RDWR | os.O_CREAT)
    try:
        _os.lock(fd, blocking=True)
        command = [sys.executable, "-P", "-m", "orss.services.jobs._child"]
        worker = subprocess.Popen(
            [*command, str(runner.jobs_dir), "j1", str(fd)], pass_fds=(fd,), start_new_session=True
        )
        spawned.append(worker)
    finally:
        os.close(fd)
    poll(lambda: runner.status("j1").progress.stage or worker.poll() is not None)
    assert worker.poll() is None
    assert runner.inspect("j1").worker_pid == worker.pid
    runner.cancel("j1")
    poll(lambda: worker.poll() is not None or runner.status("j1").is_terminal)
    assert runner.wait("j1", 60).status.cancel_mode == "hard_deadline"


# ----------------------------------------------------------------- markers


def test_a_refused_job_writes_no_marker_into_a_directory_it_never_created(
    make_runner: Callable[..., JobRunner], poll: Callable[..., Any], tmp_path: Path
) -> None:
    runner = make_runner(max_concurrent=1)
    blocker = runner.submit("test.sleep_count", LONG)
    poll(lambda: runner.status(blocker.job_id).progress.stage)
    out = tmp_path / "somebody-elses"
    queued = runner.submit("test.sleep_count", QUICK, output_dir=out)
    out.mkdir()
    (out / "precious.txt").write_text("keep")  # filled after the submit check
    runner.cancel(blocker.job_id)
    final = runner.wait(queued.job_id, 60).status
    assert final.state == "failed"
    assert final.error is not None
    assert final.error.code == "unsafe_job_output"
    assert not final.outputs_partial
    assert sorted(p.name for p in out.iterdir()) == ["precious.txt"]  # no marker, nothing else


def test_a_failed_job_marks_the_directory_it_created(runner: JobRunner, tmp_path: Path) -> None:
    out = tmp_path / "mine"
    job = runner.submit(
        "test.sleep_count", {"steps": 1, "step_interval_s": 60, "write_files": True},
        output_dir=out, cancel_grace_s=0.5,
    )  # fmt: skip
    deadline = time.monotonic() + 30
    while not (out / "step_00001.txt").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    runner.cancel(job.job_id)
    final = runner.wait(job.job_id, 60).status
    assert final.outputs_partial
    assert (out / "ORSS-JOB-PARTIAL.json").is_file()
    assert (runner.jobs_dir / job.job_id / "output_prepared").is_file()


def test_the_marker_is_refused_for_an_output_dir_that_does_not_match_the_project_layout(
    runner: JobRunner, prepare: Any, tmp_path: Path
) -> None:
    project = tmp_path / "project"
    create_project(project, "p")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    prepare(
        runner.jobs_dir,
        "j1",
        state="running",
        project_root=project.resolve(),
        area="outputs",
        output_dir=elsewhere,  # rewritten record: not <project>/outputs/j1
    )
    status = runner.status("j1")
    assert status.state == "failed"
    assert not status.outputs_partial
    assert list(elsewhere.iterdir()) == []
    assert any("no longer matches the project layout" in w for w in status.warnings)


# ----------------------------------------------------------------- directory products


def make_context(directory: Path) -> tuple[JobContext, int]:
    fd = open_chain(directory.resolve())
    context = JobContext(
        job_id="j",
        output_dir=directory.resolve(),
        progress=ProgressReporter(directory.parent / "p.json", directory.parent / "l.txt"),
        cancel=CancellationToken(directory.parent / "cancel"),
        output_dir_fd=fd,
    )
    return context, fd


def test_output_subdir_creates_a_real_directory_and_writes_through_its_descriptor(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    context, fd = make_context(out)
    try:
        with context.output_subdir("radiance.zarr") as sub:
            assert isinstance(sub, OutputDirectory)
            handle = os.fdopen(sub.open("zarr.json"), "w")
            handle.write("{}")
            handle.close()
            sub.mkdir("c")
            with sub.subdir("c") as nested:
                os.close(nested.open("0"))
            assert sub.path == out.resolve() / "radiance.zarr"
        assert (out / "radiance.zarr" / "zarr.json").read_text() == "{}"
        assert (out / "radiance.zarr" / "c" / "0").is_file()
        with context.output_subdir("radiance.zarr"):  # an existing real directory is reopened
            pass
        with pytest.raises(UnsafeJobOutputError, match="closed"):
            sub.fd  # noqa: B018
    finally:
        _os.close(fd)


@pytest.mark.parametrize("name", ["../x", "a/b", "", "..", ".", "a\x00", "x" * 200, 5])
def test_output_subdir_refuses_names_that_are_not_plain(tmp_path: Path, name: Any) -> None:
    out = tmp_path / "out"
    out.mkdir()
    context, fd = make_context(out)
    try:
        with pytest.raises(UnsafeJobOutputError, match="plain name"):
            context.output_subdir(name)
        with context.output_subdir("ok") as sub:
            for method in (sub.mkdir, sub.subdir, sub.open):
                with pytest.raises(UnsafeJobOutputError, match="plain name"):
                    method(name)
    finally:
        _os.close(fd)


def test_output_subdir_refuses_a_link_a_file_and_a_replaced_directory(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    (out / "link").symlink_to(victim, target_is_directory=True)
    (out / "file").write_text("x")
    context, fd = make_context(out)
    try:
        for name in ("link", "file"):
            with pytest.raises(UnsafeJobOutputError, match="symbolic link or not a directory"):
                context.output_subdir(name)
        assert list(victim.iterdir()) == []
        sub = context.output_subdir("store")
        (out / "store").rename(out / "moved")
        (out / "store").symlink_to(victim, target_is_directory=True)
        with pytest.raises(UnsafeJobOutputError, match="no longer the directory"):
            sub.check()
        with pytest.raises(UnsafeJobOutputError, match="no longer the directory"):
            _ = sub.path
        if sys.platform == "win32":  # no directory descriptor: the path is checked instead
            with pytest.raises(OSError, match="moved or replaced"):
                sub.open("still-in-moved")
        else:
            os.close(sub.open("still-in-moved"))  # the descriptor still writes into the real one
            assert (out / "moved" / "still-in-moved").is_file()
        assert list(victim.iterdir()) == []
        sub.close()
        sub.close()  # twice is fine
    finally:
        _os.close(fd)


def test_output_subdir_needs_an_output_directory(tmp_path: Path) -> None:
    context = JobContext(
        job_id="j",
        output_dir=None,
        progress=ProgressReporter(tmp_path / "p", tmp_path / "l"),
        cancel=CancellationToken(tmp_path / "c"),
    )
    with pytest.raises(UnsafeJobOutputError, match="no output directory"):
        context.output_subdir("x")


def test_an_operation_writes_a_directory_product_in_a_project_job(
    runner: JobRunner, tmp_path: Path
) -> None:
    project = tmp_path / "project"
    create_project(project, "p")
    job = runner.submit(
        "test.stress", {"mode": "subdir", "note": "cube.zarr"}, project_root=project
    )
    assert runner.wait(job.job_id, 60).status.state == "succeeded"
    assert (project / "outputs" / job.job_id / "cube.zarr" / "chunk.0").read_text() == "data\n"


# ----------------------------------------------------------------- bounds and pids


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"timeout_s": float("inf")}, "finite"),
        ({"timeout_s": float("nan")}, "finite"),
        ({"timeout_s": 60.5}, "at most 60"),
        ({"timeout_s": 10**400}, "too large"),
        ({"timeout_s": True}, "number"),
        ({"timeout_s": 1, "poll_interval_s": 0.01}, "0.05 or more"),
        ({"timeout_s": 1, "poll_interval_s": 0}, "0.05 or more"),
        ({"timeout_s": 1, "poll_interval_s": float("inf")}, "finite"),
    ],
)
def test_wait_refuses_unbounded_timeouts_and_busy_polling(
    runner: JobRunner, kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(InvalidJobRequestError, match=match):
        runner.wait("job-x", **kwargs)


def test_wait_accepts_the_documented_limits(runner: JobRunner) -> None:
    from orss.services.jobs.runner import MAX_WAIT_S, MIN_POLL_INTERVAL_S

    assert (MAX_WAIT_S, MIN_POLL_INTERVAL_S) == (60.0, 0.05)
    job = runner.submit("test.sleep_count", QUICK)
    assert not runner.wait(job.job_id, 60, poll_interval_s=0.05).timed_out


def test_the_supervisor_pid_is_recorded_by_the_submitter_when_it_writes_running(
    make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record the submitter writes right after starting the supervisor carries its pid (the
    supervisor writes the same pid itself a moment later, so only the write is observed)."""
    popen_pids: list[int] = []
    running_writes: list[int | None] = []
    real_popen = subprocess.Popen
    real_write = store_module.JobStore.write_state

    def spy_popen(*args: Any, **kwargs: Any) -> Any:
        process = real_popen(*args, **kwargs)
        popen_pids.append(process.pid)
        return process

    def spy_write(self: Any, job_id: str, state: StateFile, record: Any = None) -> None:
        if state.state == "running" and state.supervisor_pid is not None and popen_pids:
            running_writes.append(state.supervisor_pid)
        real_write(self, job_id, state, record)

    monkeypatch.setattr(_os.subprocess, "Popen", spy_popen)
    monkeypatch.setattr(store_module.JobStore, "write_state", spy_write)
    runner = make_runner()
    job = runner.submit("test.sleep_count", QUICK)
    assert running_writes[0] == popen_pids[0]
    runner.wait(job.job_id, 60)
    assert runner.inspect(job.job_id).supervisor_pid is not None
