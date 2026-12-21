"""The operation process and the supervisor, run in this process so they are measured.

``run_job`` is the whole of the operation process; ``supervise`` is the whole of the supervisor
(it starts one real child interpreter). The same behaviour is also covered end to end, with
the real command lines, in ``test_process_jobs.py``.
"""

import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from orss.errors import InvalidProgressError, JobCancelledError
from orss.services.jobs import JobRunner, OperationSpec, _child, _worker
from orss.services.jobs._layout import OutcomeFile, StateFile
from orss.services.jobs._store import JobStore, crash_error, reap_children
from orss.services.jobs.context import (
    MAX_LOG_BYTES,
    MAX_LOG_LINE_CHARS,
    MAX_STAGE_CHARS,
    CancellationToken,
    ProgressReporter,
)

Prepare = Callable[..., Any]
BUILTIN = "orss.services.jobs.builtin"


def outcome_of(paths: Any) -> OutcomeFile:
    return OutcomeFile.model_validate_json(paths.outcome.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- operation process


def test_run_job_success_writes_outcome_progress_and_log(tmp_path: Path, prepare: Prepare) -> None:
    out = tmp_path / "out"
    paths = prepare(
        tmp_path,
        "j1",
        parameters={"steps": 2, "step_interval_s": 0, "write_files": True},
        output_dir=out,
    )
    assert _child.run_job(str(tmp_path), "j1") == 0
    outcome = outcome_of(paths)
    assert outcome.kind == "succeeded"
    assert outcome.result == {
        "steps_completed": 2,
        "files_written": ["step_00001.txt", "step_00002.txt"],
    }
    assert json.loads(paths.progress.read_text())["fraction"] == 1.0
    assert paths.log.read_text().splitlines() == ["finished step 1", "finished step 2"]
    assert (out / "step_00002.txt").read_text() == "step 2\n"


def test_run_job_revalidates_parameters(tmp_path: Path, prepare: Prepare) -> None:
    paths = prepare(tmp_path, "j1", parameters={"steps": 0})
    assert _child.run_job(str(tmp_path), "j1") == 0
    outcome = outcome_of(paths)
    assert outcome.kind == "failed"
    assert outcome.error is not None
    assert outcome.error.code == "operation_failed"
    assert outcome.error.exception_type == "ValidationError"
    assert outcome.error.field_errors[0].path == "steps"


def test_run_job_sees_a_cancel_requested_before_it_started(
    tmp_path: Path, prepare: Prepare
) -> None:
    paths = prepare(tmp_path, "j1", parameters={"steps": 5, "step_interval_s": 0})
    paths.cancel_marker.write_text("{}")
    _child.run_job(str(tmp_path), "j1")
    outcome = outcome_of(paths)
    assert outcome.kind == "cancelled"
    assert outcome.result is None
    assert outcome.error is None


def test_run_job_records_an_exception_with_traceback(tmp_path: Path, prepare: Prepare) -> None:
    paths = prepare(tmp_path, "j1", operation="test.fail", parameters={"message": "kaput"})
    _child.run_job(str(tmp_path), "j1")
    error = outcome_of(paths).error
    assert error is not None
    assert error.message == "RuntimeError: kaput"
    assert error.detail is not None
    assert error.detail.startswith("Traceback")
    assert len(error.detail) <= 4000


def test_run_job_rejects_a_result_that_does_not_match_its_model(
    tmp_path: Path, prepare: Prepare
) -> None:
    wrong = OperationSpec(
        name="wrong.result",
        function=f"{BUILTIN}:sleep_count",
        parameters=f"{BUILTIN}:SleepCountParameters",
        result=f"{BUILTIN}:FailResult",
    )
    paths = prepare(tmp_path, "j1", spec=wrong, parameters={"steps": 1, "step_interval_s": 0})
    _child.run_job(str(tmp_path), "j1")
    error = outcome_of(paths).error
    assert error is not None
    assert error.exception_type == "ValidationError"
    assert error.field_errors  # names the offending result field(s)


def test_run_job_unresolvable_operation_is_a_failed_job_with_a_clear_message(
    tmp_path: Path, prepare: Prepare
) -> None:
    gone = OperationSpec(
        name="gone.op",
        function="no_such_pkg_xyz.mod:f",
        parameters=f"{BUILTIN}:SleepCountParameters",
        result=f"{BUILTIN}:SleepCountResult",
    )
    paths = prepare(tmp_path, "j1", spec=gone)
    _child.run_job(str(tmp_path), "j1")
    error = outcome_of(paths).error
    assert error is not None
    assert error.code == "invalid_operation_registration"
    assert "cannot import module 'no_such_pkg_xyz.mod'" in error.message


def test_run_job_refuses_output_outside_the_project_through_a_symlink(
    tmp_path: Path, prepare: Prepare
) -> None:
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    project.mkdir()
    elsewhere.mkdir()
    (project / "outputs").symlink_to(elsewhere, target_is_directory=True)
    jobs = tmp_path / "jobs"
    paths = prepare(
        jobs.mkdir() or jobs,
        "j1",
        parameters={"steps": 1, "step_interval_s": 0, "write_files": True},
        output_dir=project / "outputs" / "j1",
        project_root=project,
    )
    _child.run_job(str(jobs), "j1")
    error = outcome_of(paths).error
    assert error is not None
    assert "outside the project" in error.message
    assert list(elsewhere.iterdir()) == []  # nothing was created through the symlink


def test_child_main_takes_the_command_line_arguments(tmp_path: Path, prepare: Prepare) -> None:
    paths = prepare(tmp_path, "j1", parameters={"steps": 1, "step_interval_s": 0})
    assert _child.main([str(tmp_path), "j1"]) == 0
    assert outcome_of(paths).kind == "succeeded"


# ----------------------------------------------------------------------------- context


def test_progress_reporter_validates_and_bounds(tmp_path: Path) -> None:
    reporter = ProgressReporter(tmp_path / "p.json", tmp_path / "l.txt", clock=lambda: 12.5)
    for bad in (float("nan"), float("inf"), -0.1, 1.1, True, "0.5", None):
        with pytest.raises(InvalidProgressError, match="from 0 to 1"):
            reporter.report(bad)  # type: ignore[arg-type]
    reporter.report(0.25, "x" * (MAX_STAGE_CHARS + 50))
    saved = json.loads((tmp_path / "p.json").read_text())
    assert saved["fraction"] == 0.25
    assert saved["updated_at"] == 12.5
    assert len(saved["stage"]) == MAX_STAGE_CHARS
    reporter.report(0)  # an int is fine; the stage is kept
    assert json.loads((tmp_path / "p.json").read_text())["stage"] == "x" * MAX_STAGE_CHARS
    assert not list(tmp_path.glob(".*.tmp"))


def test_log_lines_are_single_line_bounded_and_capped(tmp_path: Path) -> None:
    reporter = ProgressReporter(tmp_path / "p.json", tmp_path / "l.txt")
    reporter.log("two\nlines\twith   gaps")
    reporter.log("y" * (MAX_LOG_LINE_CHARS + 100))
    lines = (tmp_path / "l.txt").read_text().splitlines()
    assert lines[0] == "two lines with gaps"
    assert len(lines[1]) == MAX_LOG_LINE_CHARS
    for _ in range(MAX_LOG_BYTES // MAX_LOG_LINE_CHARS + 10):
        reporter.log("z" * MAX_LOG_LINE_CHARS)
    reporter.log("after the cap")
    text = (tmp_path / "l.txt").read_text()
    assert len(text.encode()) <= MAX_LOG_BYTES + 64
    assert text.endswith("[log truncated: size limit reached]\n")
    assert "after the cap" not in text


def test_cancellation_token_is_sticky(tmp_path: Path) -> None:
    marker = tmp_path / "cancel_requested"
    token = CancellationToken(marker)
    token.raise_if_cancelled()
    assert not token.is_cancelled()
    marker.write_text("{}")
    assert token.is_cancelled()
    marker.unlink()
    assert token.is_cancelled()  # once seen, it stays set
    with pytest.raises(JobCancelledError, match="cancellation was requested"):
        token.raise_if_cancelled()


# ----------------------------------------------------------------------------- supervisor


@pytest.fixture
def lock_fd() -> Iterator[Callable[[Path], int]]:
    """Open and ``flock`` a job's ``worker.lock`` as the runner does before spawning."""
    fds: list[int] = []

    def open_lock(path: Path) -> int:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fds.append(fd)
        return fd

    yield open_lock
    for fd in fds:
        os.close(fd)


def final_state(jobs_dir: Path, job_id: str) -> StateFile:
    return JobStore(jobs_dir).read_state(job_id)


def test_supervise_runs_a_job_to_success(
    tmp_path: Path, prepare: Prepare, lock_fd: Callable[[Path], int]
) -> None:
    paths = prepare(tmp_path, "j1", state="running", parameters={"steps": 2, "step_interval_s": 0})
    assert _worker.supervise(str(tmp_path), "j1", lock_fd(paths.worker_lock), 1) == 0
    state = final_state(tmp_path, "j1")
    assert state.state == "succeeded"
    assert state.exit_code == 0
    assert state.worker_pid is not None
    assert state.finished_at is not None


def test_supervise_reports_a_crash_with_exit_status(
    tmp_path: Path, prepare: Prepare, lock_fd: Callable[[Path], int]
) -> None:
    paths = prepare(
        tmp_path,
        "j1",
        state="running",
        operation="test.fail",
        parameters={"mode": "exit", "exit_status": 9},
    )
    _worker.supervise(str(tmp_path), "j1", lock_fd(paths.worker_lock), 1)
    state = final_state(tmp_path, "j1")
    assert state.state == "failed"
    assert state.exit_code == 9
    assert state.error is not None
    assert state.error.code == "worker_crashed"


def run_with_cancel(
    jobs_dir: Path, paths: Any, fd: int, job_id: str, grace_wait: float = 60.0
) -> None:
    """Run ``supervise`` in a thread, wait until the operation reported, then cancel."""
    thread = threading.Thread(
        target=_worker.supervise, args=(str(jobs_dir), job_id, fd, 1), daemon=True
    )
    thread.start()
    end = time.monotonic() + grace_wait
    while not paths.progress.exists():
        assert time.monotonic() < end, "operation never reported"
        time.sleep(0.02)
    paths.cancel_marker.write_text("{}")
    thread.join(timeout=grace_wait)
    assert not thread.is_alive()


def test_supervise_escalates_to_sigkill_when_sigterm_is_ignored(
    tmp_path: Path,
    prepare: Prepare,
    lock_fd: Callable[[Path], int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_worker, "_TERM_WAIT_S", 0.3)
    paths = prepare(
        tmp_path,
        "j1",
        state="running",
        grace_s=0.3,
        parameters={
            "steps": 1,
            "step_interval_s": 60,
            "cooperative": False,
            "ignore_sigterm": True,
        },
    )
    run_with_cancel(tmp_path, paths, lock_fd(paths.worker_lock), "j1")
    state = final_state(tmp_path, "j1")
    assert state.state == "cancelled"
    assert state.cancel_mode == "hard_deadline"
    assert state.exit_code == -signal.SIGKILL  # SIGTERM was ignored, so only SIGKILL ended it


def test_supervise_lets_a_cooperative_job_finish_inside_the_grace_period(
    tmp_path: Path, prepare: Prepare, lock_fd: Callable[[Path], int]
) -> None:
    paths = prepare(
        tmp_path,
        "j1",
        state="running",
        grace_s=3600,
        parameters={"steps": 100_000, "step_interval_s": 0.05},
    )
    run_with_cancel(tmp_path, paths, lock_fd(paths.worker_lock), "j1")
    state = final_state(tmp_path, "j1")
    assert (state.state, state.cancel_mode, state.exit_code) == ("cancelled", "cooperative", 0)


def test_supervisor_failure_is_recorded_and_raised(
    tmp_path: Path,
    prepare: Prepare,
    lock_fd: Callable[[Path], int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(self: JobStore, job_id: str, pid: int) -> None:
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(JobStore, "note_worker_pid", broken)
    paths = prepare(tmp_path, "j1", state="running", parameters={"steps": 1, "step_interval_s": 0})
    with pytest.raises(RuntimeError, match="disk on fire"):
        _worker.supervise(str(tmp_path), "j1", lock_fd(paths.worker_lock), 1)
    state = final_state(tmp_path, "j1")
    assert state.state == "failed"
    assert state.error is not None
    assert state.error.code == "worker_crashed"
    assert state.error.message == "the job supervisor failed: disk on fire"
    assert state.error.detail is not None
    assert "RuntimeError" in state.error.detail


def test_worker_main_parses_the_command_line(
    tmp_path: Path, prepare: Prepare, lock_fd: Callable[[Path], int]
) -> None:
    paths = prepare(tmp_path, "j1", state="running", parameters={"steps": 1, "step_interval_s": 0})
    fd = lock_fd(paths.worker_lock)
    assert _worker.main([str(tmp_path), "j1", str(fd), "1"]) == 0
    assert final_state(tmp_path, "j1").state == "succeeded"


def test_finishing_a_job_starts_the_next_queued_one(
    tmp_path: Path,
    prepare: Prepare,
    lock_fd: Callable[[Path], int],
    poll: Callable[..., Any],
    make_runner: Callable[..., JobRunner],
) -> None:
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    quick = {"steps": 1, "step_interval_s": 0}
    first = prepare(jobs, "j1", state="running", seq=1, parameters=quick)
    prepare(jobs, "j2", state="queued", seq=2, parameters=quick)
    runner = make_runner(jobs_dir=jobs, max_concurrent=1)
    _worker.supervise(str(jobs), "j1", lock_fd(first.worker_lock), 1)
    # the supervisor itself started j2: nobody has called the runner since
    assert JobStore(jobs).read_state("j2").state in ("running", "succeeded")
    status = poll(lambda: (s := runner.status("j2")).is_terminal and s)
    assert status.state == "succeeded"


# ----------------------------------------------------------------------------- store helpers


def test_crash_error_texts() -> None:
    assert crash_error(None, None).message.endswith("its exit status is unknown")
    assert "exited with status 3" in crash_error(3, None).message
    known = crash_error(-signal.SIGSEGV, "detail")
    assert known.signal == "SIGSEGV"
    assert known.detail == "detail"
    assert crash_error(-200, None).signal == "signal 200"


def test_reap_children_collects_finished_and_keeps_running_ones(poll: Callable[..., Any]) -> None:
    sleeper = subprocess.Popen([sys.executable, "-P", "-c", "import time; time.sleep(600)"])
    quick = subprocess.Popen([sys.executable, "-P", "-c", "pass"])
    pids = [sleeper.pid, quick.pid, 2**22 + 12345]  # two children of ours and a pid that is not
    try:
        quick.returncode = 0  # Popen must not reap it first: reap_children does, as in the runner

        def only_sleeper_left() -> bool:
            reap_children(pids)
            return pids == [sleeper.pid]

        poll(only_sleeper_left)
    finally:
        sleeper.kill()
        sleeper.wait()
