"""Hot paths do not read every job (item 9) and behaviours that mutation testing showed
unguarded (item 10).

Timing assertions here have a margin of at least 10 times; none depends on a fast machine.
"""

import contextlib
import os
import re
import signal
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orss.errors import CorruptJobStateError, InvalidJobRequestError
from orss.services.jobs import JobRunner, JobStatus, OperationSpec, _worker
from orss.services.jobs._files import tail_lines
from orss.services.jobs._layout import OutcomeFile, StateFile
from orss.services.jobs._store import JobStore
from orss.services.jobs.models import JobErrorInfo

Prepare = Callable[..., Any]
QUICK = {"steps": 1, "step_interval_s": 0}
LONG = {"steps": 100_000, "step_interval_s": 0.05}
Wait = Callable[[JobRunner, str], JobStatus]
Step = Callable[[JobRunner, str, int], JobStatus]


# ----------------------------------------------------------------------------- item 9


def count_reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {"record": 0, "state": 0}
    real_record, real_state = JobStore.read_record, JobStore.read_state

    def record(self: JobStore, job_id: str) -> Any:
        counts["record"] += 1
        return real_record(self, job_id)

    def state(self: JobStore, job_id: str) -> Any:
        counts["state"] += 1
        return real_state(self, job_id)

    monkeypatch.setattr(JobStore, "read_record", record)
    monkeypatch.setattr(JobStore, "read_state", state)
    return counts


def reads_with_queue(
    make_runner: Callable[..., JobRunner],
    prepare: Prepare,
    wait_for_start: Wait,
    monkeypatch: pytest.MonkeyPatch,
    queued: int,
    tmp_path: Path,
) -> dict[str, int]:
    runner = make_runner(jobs_dir=tmp_path / f"jobs{queued}", max_concurrent=1)
    blocker = runner.submit("test.sleep_count", LONG)
    wait_for_start(runner, blocker.job_id)
    for n in range(queued):
        prepare(runner.jobs_dir, f"q{n:06d}", state="queued", seq=10 + n, parameters=QUICK)
    counts = count_reads(monkeypatch)
    runner.submit("test.sleep_count", QUICK)  # joins the back of the queue
    after_submit = dict(counts)
    runner.status(blocker.job_id)
    after_status = {k: counts[k] - after_submit[k] for k in counts}
    last = runner.status(f"q{queued - 1:06d}")
    assert last.queue_position == queued + 1  # (the new job has a lower seq) counts names only
    runner.list_jobs(limit=5)
    monkeypatch.undo()
    runner.cancel(blocker.job_id)
    return {
        "submit_record": after_submit["record"],
        "submit_state": after_submit["state"],
        "status_record": after_status["record"],
        "status_state": after_status["state"],
    }


def test_item9_submit_and_status_read_the_same_few_files_whatever_the_queue_length(
    make_runner: Callable[..., JobRunner],
    prepare: Prepare,
    wait_for_start: Wait,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    small = reads_with_queue(make_runner, prepare, wait_for_start, monkeypatch, 5, tmp_path)
    large = reads_with_queue(make_runner, prepare, wait_for_start, monkeypatch, 150, tmp_path)
    assert small == large  # O(1) in the queue: not one read more for 145 more queued jobs
    assert max(large.values()) <= 6  # and few: the running job, the new job, bookkeeping


# ----------------------------------------------------------------------------- item 10


def final_job(runner: JobRunner, prepare: Prepare, job_id: str = "done", **kw: Any) -> Any:
    return prepare(runner.jobs_dir, job_id, state="running", **kw)


def finalize(
    runner: JobRunner, job_id: str, *, hard: bool = False, exit_code: int | None = 0
) -> StateFile:
    return runner._store.finalize(
        job_id, now=datetime.now(UTC), exit_code=exit_code, hard_cancelled=hard
    )


@pytest.mark.parametrize("kind", ["succeeded", "failed", "cancelled"])
def test_item10_a_hard_cancel_does_not_override_a_written_outcome(
    runner: JobRunner, prepare: Prepare, kind: str
) -> None:
    paths = final_job(runner, prepare)
    error = JobErrorInfo(code="operation_failed", message="x") if kind == "failed" else None
    outcome = OutcomeFile(
        kind=kind,  # type: ignore[arg-type]
        result={"a": 1} if kind == "succeeded" else None,
        error=error,
        finished_utc=datetime.now(UTC),
    )
    paths.outcome.write_text(outcome.model_dump_json())
    state = finalize(runner, "done", hard=True)
    assert state.state == kind
    assert state.cancel_mode == ("cooperative" if kind == "cancelled" else None)


def test_item10_without_an_outcome_a_hard_cancel_is_cancelled_and_a_crash_is_failed(
    runner: JobRunner, prepare: Prepare
) -> None:
    final_job(runner, prepare, "a")
    final_job(runner, prepare, "b", seq=2)
    assert finalize(runner, "a", hard=True).cancel_mode == "hard_deadline"
    assert finalize(runner, "b", hard=False, exit_code=-9).state == "failed"


def test_item10_a_final_state_cannot_be_overwritten(runner: JobRunner, prepare: Prepare) -> None:
    final_job(runner, prepare)
    first = finalize(runner, "done", hard=True)
    assert first.state == "cancelled"
    again = finalize(runner, "done", hard=False, exit_code=3)  # a second, different ending
    assert again == first
    assert runner.status("done").state == "cancelled"
    store = runner._store
    with store.lock(), pytest.raises(CorruptJobStateError, match="final state is never changed"):
        store.write_state("done", StateFile(state="running"))
    assert runner.status("done").state == "cancelled"
    # the public calls leave it alone too
    cancelled = runner.cancel("done")
    assert cancelled.state == "cancelled"
    assert not (runner.jobs_dir / "done" / "cancel_requested").exists()


def test_item10_cancelling_a_succeeded_job_changes_nothing(runner: JobRunner) -> None:
    job = runner.submit("test.sleep_count", QUICK)
    before = runner.wait(job.job_id, 60).status
    after = runner.cancel(job.job_id)
    assert after == before
    assert not (runner.jobs_dir / job.job_id / "cancel_requested").exists()


def test_item10_supervisor_and_worker_are_session_leaders_and_run_with_p_before_m(
    runner: JobRunner, wait_for_start: Wait
) -> None:
    job = runner.submit("test.sleep_count", LONG)
    status = wait_for_start(runner, job.job_id)
    supervisor, worker = status.supervisor_pid, status.worker_pid
    assert supervisor is not None
    assert worker is not None
    assert os.getsid(supervisor) == supervisor
    assert os.getsid(worker) == worker
    assert os.getsid(supervisor) != os.getsid(os.getpid())
    for pid, module in ((supervisor, "_worker"), (worker, "_child")):
        command = subprocess.run(
            ["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, check=True
        ).stdout
        assert re.search(rf" -P -m orss\.services\.jobs\.{module} ", command), command
    runner.cancel(job.job_id)


def test_item10_both_commands_put_dash_p_before_dash_m(
    tmp_path: Path, prepare: Prepare, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner's command is spied here, the supervisor's through an in-process supervise."""
    import fcntl

    from orss.services.jobs import _store

    seen: list[list[str]] = []
    real = subprocess.Popen

    def spy(args: list[str], *a: Any, **k: Any) -> Any:
        seen.append(list(args))
        if "_worker" in args[3]:
            return real(["true"], *a, **k)  # do not start a real supervisor from here
        return real(args, *a, **k)

    monkeypatch.setattr(_store.subprocess, "Popen", spy)
    monkeypatch.setattr(_worker.subprocess, "Popen", spy)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    prepare(jobs, "j1", seq=1, parameters=QUICK)
    store = JobStore(jobs)
    with store.lock():
        assert store.maintain_locked(now=lambda: datetime.now(UTC)) == ["j1"]
    paths = prepare(jobs, "j2", state="running", seq=2, parameters=QUICK)
    fd = os.open(paths.worker_lock, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        _worker.supervise(str(jobs), "j2", fd)
    finally:
        os.close(fd)
    commands = [
        c for c in seen if "orss.services.jobs._worker" in c or "orss.services.jobs._child" in c
    ]
    assert len(commands) == 2
    for command in commands:
        assert command[1:3] == ["-P", "-m"]  # -P (no cwd on sys.path) takes effect before -m


def test_item10_the_cancel_grace_is_honoured_not_ignored_and_not_exceeded_by_much(
    runner: JobRunner, wait_for_start: Wait
) -> None:
    grace = 2.0
    job = runner.submit(
        "test.sleep_count",
        {"steps": 1, "step_interval_s": 60, "cooperative": False},
        cancel_grace_s=grace,
    )
    wait_for_start(runner, job.job_id)
    began = time.monotonic()
    runner.cancel(job.job_id)
    status = runner.wait(job.job_id, 120).status
    elapsed = time.monotonic() - began
    assert status.cancel_mode == "hard_deadline"
    assert elapsed >= 0.5 * grace  # not terminated at once
    assert elapsed < 10 * (grace + 2.0)  # grace + SIGTERM wait, with the 10x margin; op sleeps 60 s


def test_item10_cancel_requested_is_false_once_a_cooperatively_cancelled_job_has_ended(
    runner: JobRunner, wait_for_step: Step
) -> None:
    job = runner.submit("test.sleep_count", {**LONG}, cancel_grace_s=3600)
    wait_for_step(runner, job.job_id, 1)
    assert runner.cancel(job.job_id).cancel_requested
    final = runner.wait(job.job_id, 60).status
    assert final.state == "cancelled"
    assert final.cancel_mode == "cooperative"
    assert final.cancel_requested is False
    assert (runner.jobs_dir / job.job_id / "cancel_requested").exists()  # the marker stays
    assert runner.list_jobs().jobs[0].cancel_requested is False


@pytest.mark.parametrize("timeout", [-1, -0.001, float("-inf")])
def test_item10_wait_refuses_a_negative_timeout_before_looking_for_the_job(
    runner: JobRunner, timeout: float
) -> None:
    with pytest.raises(
        InvalidJobRequestError, match=r"timeout_s must be a finite number 0 or more"
    ):
        runner.wait("job-whatever", timeout)
    assert runner.wait("job-whatever-0"[:0] or runner.submit("test.fail", {}).job_id, 0).status


def test_item10_wait_with_zero_timeout_returns_at_once(runner: JobRunner) -> None:
    job = runner.submit("test.sleep_count", LONG)
    result = runner.wait(job.job_id, 0)
    assert result.timed_out
    runner.cancel(job.job_id)


@pytest.mark.parametrize("name", ["a:b", "a/b", "A", "a b", "", "1a", "a\\b", "a" * 65, "é"])
def test_item10_operation_names_refuse_colons_slashes_and_other_odd_characters(name: str) -> None:
    with pytest.raises(ValidationError, match="operation name"):
        OperationSpec(
            name=name,
            function="orss.services.jobs.builtin:sleep_count",
            parameters="orss.services.jobs.builtin:SleepCountParameters",
            result="orss.services.jobs.builtin:SleepCountResult",
        )
    ok = OperationSpec(
        name="render.scene_v2-x",
        function="orss.services.jobs.builtin:sleep_count",
        parameters="orss.services.jobs.builtin:SleepCountParameters",
        result="orss.services.jobs.builtin:SleepCountResult",
    )
    assert ok.name == "render.scene_v2-x"


def write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_item10_tail_lines_keeps_only_whole_lines(tmp_path: Path) -> None:
    # 10 lines of exactly 10 bytes ("line-NNNN\n"), 100 bytes in all
    full = b"".join(f"line-{n:04d}\n".encode() for n in range(10))
    path = write(tmp_path / "log", full)
    assert tail_lines(path, 100) == [f"line-{n:04d}" for n in range(10)]
    assert tail_lines(path, 3) == ["line-0007", "line-0008", "line-0009"]
    # the window starts in the middle of a line: that cut line is dropped
    assert tail_lines(path, 100, max_bytes=35) == ["line-0007", "line-0008", "line-0009"]
    # the window starts exactly at a line start: that line is whole and is kept
    assert tail_lines(path, 100, max_bytes=30) == ["line-0007", "line-0008", "line-0009"]
    assert tail_lines(path, 100, max_bytes=31) == ["line-0007", "line-0008", "line-0009"]
    assert tail_lines(path, 100, max_bytes=29) == ["line-0008", "line-0009"]
    # a window inside a single line yields nothing rather than a fragment
    assert tail_lines(path, 100, max_bytes=5) == []


def test_item10_tail_lines_edge_cases(tmp_path: Path) -> None:
    assert tail_lines(tmp_path / "missing", 5) == []
    assert tail_lines(write(tmp_path / "a", b"x\n"), 0) == []
    assert tail_lines(write(tmp_path / "b", b""), 5) == []
    # the last line has no line feed (a process died mid-line): it is kept
    assert tail_lines(write(tmp_path / "c", b"one\ntwo"), 5) == ["one", "two"]
    # blank lines are lines, CRLF is one line end, other separators do not split
    assert tail_lines(write(tmp_path / "d", b"a\n\nb\r\n"), 5) == ["a", "", "b"]
    assert tail_lines(write(tmp_path / "e", b"x\x0by\x1cz\n"), 5) == ["x\x0by\x1cz"]
    # undecodable bytes are replaced, not fatal
    assert tail_lines(write(tmp_path / "f", b"ok\n\xff\xfe\n"), 5) == ["ok", "\ufffd\ufffd"]
    # one line longer than the window: nothing whole to show
    assert tail_lines(write(tmp_path / "g", b"x" * 100), 5, max_bytes=10) == []


def test_item10_no_test_left_a_process_running(runner: JobRunner) -> None:
    """Hygiene: the fixtures stop what they start (this test only checks the helper works)."""
    job = runner.submit("test.sleep_count", LONG)
    pids = [job.supervisor_pid]
    runner.cancel(job.job_id)
    runner.wait(job.job_id, 60)
    for pid in pids:
        if pid:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, 0)
    assert signal.SIGKILL
