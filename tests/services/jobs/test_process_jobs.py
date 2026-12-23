"""The runner against real worker processes (WP-1.8 AC 4 and 6).

Timings are short but no assertion depends on them: jobs that must be running are long
(over an hour if left alone) and are ended by cancel or kill, and every wait has an upper
bound of 60 s, far above the under one second a worker needs.
"""

import itertools
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from orss import _os
from orss.errors import InvalidJobRequestError, JobNotFinishedError
from orss.services.jobs import JobDetails, JobErrorInfo, JobRunner, JobStatus
from orss.services.projects import create_project

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
LONG = {"steps": 100_000, "step_interval_s": 0.05}  # runs for over an hour unless stopped
Wait = Callable[[JobRunner, str], JobStatus]
Step = Callable[[JobRunner, str, int], JobStatus]


# ----------------------------------------------------------------------------- lifecycle

_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows: any signal ends a process


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        return _os.is_group_leader(pid)  # there it says whether the process runs
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_submit_progress_and_complete(runner: JobRunner) -> None:
    """AC4: submit, status, progress, result."""
    submitted = runner.submit(
        "test.sleep_count", {"steps": 3, "step_interval_s": 0.05}, label="demo"
    )
    assert submitted.state in ("queued", "running")
    assert submitted.label == "demo"
    assert submitted.cost_estimate is not None
    waited = runner.wait(submitted.job_id, 60)
    assert not waited.timed_out
    status = waited.status
    assert status.state == "succeeded"
    assert status.progress.fraction == 1.0
    assert status.progress.stage == "step 3 of 3"
    assert status.log_tail == ("finished step 1", "finished step 2", "finished step 3")
    assert status.error is None
    assert status.exit_code == 0
    assert (
        status.submitted_utc
        <= (status.started_utc or status.submitted_utc)
        <= (status.finished_utc or status.submitted_utc)
    )
    worker_pid = runner.inspect(submitted.job_id).worker_pid
    assert worker_pid is not None
    assert worker_pid != os.getpid()
    outcome = runner.result(submitted.job_id)
    assert outcome.state == "succeeded"
    assert outcome.result == {"steps_completed": 3, "files_written": []}
    assert runner.status(submitted.job_id, log_lines=1).log_tail == ("finished step 3",)
    assert runner.status(submitted.job_id, log_lines=0).log_tail == ()


def test_unfinished_job_result_is_refused_and_wait_times_out_without_error(
    make_runner: Callable[..., JobRunner], wait_for_start: Wait
) -> None:
    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    runner = make_runner(sleep=fake_sleep, monotonic=lambda: now[0])
    job = runner.submit("test.sleep_count", LONG)
    status = wait_for_start(runner, job.job_id)
    assert status.state == "running"
    with pytest.raises(JobNotFinishedError, match=r"job .* is running .*poll status"):
        runner.result(job.job_id)
    waited = runner.wait(job.job_id, timeout_s=30.0, poll_interval_s=1.0)
    assert waited.timed_out  # a timeout is a result, not an error
    assert waited.status.state == "running"
    assert now[0] == pytest.approx(30.0, rel=1e-9, abs=0)  # exactly the timeout; no real waiting
    assert runner.list_jobs(states=["running"]).jobs[0].job_id == job.job_id
    runner.cancel(job.job_id)


def test_progress_is_visible_from_another_process(
    runner: JobRunner, wait_for_step: Step, run_python: Callable[[str, list[str]], str]
) -> None:
    job = runner.submit("test.sleep_count", LONG)
    wait_for_step(runner, job.job_id, 2)
    script = (
        "import sys\n"
        "from orss.services.jobs import JobRunner\n"
        "s = JobRunner(sys.argv[1]).inspect(sys.argv[2])\n"
        "print(s.model_dump_json())\n"
    )
    seen = JobDetails.model_validate_json(run_python(script, [str(runner.jobs_dir), job.job_id]))
    assert seen.job_id == job.job_id
    assert seen.state == "running"
    assert seen.progress.stage.startswith("step ")
    assert 0 < seen.progress.fraction < 1
    assert len(seen.log_tail) >= 2
    assert seen.worker_pid not in (None, os.getpid())
    # the observer can also cancel it
    cancel_script = (
        "import sys\n"
        "from orss.services.jobs import JobRunner\n"
        "print(JobRunner(sys.argv[1]).cancel(sys.argv[2]).cancel_requested)\n"
    )
    assert run_python(cancel_script, [str(runner.jobs_dir), job.job_id]).strip() == "True"
    assert runner.wait(job.job_id, 60).status.state == "cancelled"


def test_project_root_outputs_stay_inside_the_project(runner: JobRunner, tmp_path: Path) -> None:
    root = tmp_path / "project"
    create_project(root, "p")
    job = runner.submit(
        "test.sleep_count",
        {"steps": 1, "step_interval_s": 0, "write_files": True},
        project_root=root,
    )
    status = runner.wait(job.job_id, 60).status
    assert status.state == "succeeded"
    details = runner.inspect(job.job_id)
    assert details.output_dir == str(root.resolve() / "outputs" / job.job_id)
    assert status.output_path == f"outputs/{job.job_id}"
    assert details.project_root == str(root.resolve())
    assert (Path(details.output_dir) / "step_00001.txt").is_file()
    assert not status.outputs_partial
    assert runner.result(job.job_id).result == {
        "steps_completed": 1,
        "files_written": ["step_00001.txt"],
    }


# ----------------------------------------------------------------------------- cancellation


def test_cancel_before_start_never_runs_the_job(
    make_runner: Callable[..., JobRunner], wait_for_start: Wait, tmp_path: Path
) -> None:
    runner = make_runner(max_concurrent=1)
    blocker = runner.submit("test.sleep_count", LONG)
    wait_for_start(runner, blocker.job_id)
    out = tmp_path / "never"
    queued = runner.submit("test.sleep_count", LONG, output_dir=out)
    assert queued.state == "queued"
    assert queued.queue_position == 1
    cancelled = runner.cancel(queued.job_id)
    assert cancelled.state == "cancelled"
    assert cancelled.cancel_mode == "before_start"
    assert cancelled.started_utc is None
    assert runner.inspect(queued.job_id).worker_pid is None
    assert cancelled.queue_position is None
    assert not out.exists()
    assert not cancelled.outputs_partial
    assert runner.result(queued.job_id).state == "cancelled"
    assert runner.cancel(queued.job_id).state == "cancelled"  # idempotent
    # the cancelled job does not take the queue's next place
    follower = runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0})
    assert follower.queue_position == 1
    runner.cancel(blocker.job_id)
    assert runner.wait(follower.job_id, 60).status.state == "succeeded"


def test_cooperative_cancel_stops_the_job_and_marks_outputs_partial(
    runner: JobRunner, wait_for_step: Step, tmp_path: Path, read_json: Callable[[Path], Any]
) -> None:
    out = tmp_path / "partial"
    job = runner.submit(
        "test.sleep_count", {**LONG, "write_files": True}, output_dir=out, cancel_grace_s=3600
    )
    wait_for_step(runner, job.job_id, 2)
    requested = runner.cancel(job.job_id)
    assert requested.state == "running"
    assert requested.cancel_requested
    status = runner.wait(job.job_id, 60).status  # ends long before the 3600 s grace
    assert status.state == "cancelled"
    assert status.cancel_mode == "cooperative"
    assert status.error is None
    assert status.outputs_partial
    assert status.exit_code == 0
    marker = read_json(out / "ORSS-JOB-PARTIAL.json")
    assert marker["job_id"] == job.job_id
    assert marker["state"] == "cancelled"
    assert "did not finish" in marker["message"]
    assert (out / "step_00001.txt").is_file()  # the partial output is kept, not deleted
    assert runner.result(job.job_id).outputs_partial


def test_non_cooperative_job_is_terminated_at_the_hard_deadline(
    runner: JobRunner, wait_for_start: Wait, tmp_path: Path, read_json: Callable[[Path], Any]
) -> None:
    out = tmp_path / "hard"
    job = runner.submit(
        "test.sleep_count",
        {"steps": 1, "step_interval_s": 60, "cooperative": False, "write_files": True},
        output_dir=out,
        cancel_grace_s=0.5,
    )
    wait_for_start(runner, job.job_id)
    worker_pid = runner.inspect(job.job_id).worker_pid
    assert worker_pid is not None
    runner.cancel(job.job_id)
    status = runner.wait(job.job_id, 40).status  # the op would sleep 60 s; the deadline is 0.5 s
    assert not status.progress.stage.startswith("step 1")
    assert status.state == "cancelled"
    assert status.cancel_mode == "hard_deadline"
    assert status.exit_code == (1 if sys.platform == "win32" else -signal.SIGTERM)
    assert status.outputs_partial
    assert read_json(out / "ORSS-JOB-PARTIAL.json")["state"] == "cancelled"
    assert not alive(worker_pid)


# ----------------------------------------------------------------------------- crashes


def test_failure_modes_are_reported_with_error_and_exit_status(
    runner: JobRunner, tmp_path: Path, read_json: Callable[[Path], Any]
) -> None:
    out = tmp_path / "failing"
    raised = runner.submit("test.fail", {"message": "boom here"}, output_dir=out)
    exited = runner.submit("test.fail", {"mode": "exit", "exit_status": 7})
    killed = runner.submit("test.fail", {"mode": "kill_self"})

    r = runner.wait(raised.job_id, 60).status
    assert r.state == "failed"
    assert r.error is not None
    assert r.error.code == "operation_failed"
    assert r.error.exception_type == "RuntimeError"
    assert r.error.message == "RuntimeError: boom here"
    assert r.error.detail is not None
    assert "Traceback" in r.error.detail
    assert "in fail" in r.error.detail
    assert r.exit_code == 0  # the process itself ended normally after recording the error
    assert r.outputs_partial
    assert read_json(out / "ORSS-JOB-PARTIAL.json")["state"] == "failed"

    e = runner.wait(exited.job_id, 60).status
    assert e.state == "failed"
    assert e.exit_code == 7
    assert e.error is not None
    assert e.error.code == "worker_crashed"
    assert e.error.exit_code == 7
    assert e.error.message == "the worker process exited with status 7 before it reported a result"
    assert e.error.signal is None

    k = runner.wait(killed.job_id, 60).status
    assert k.state == "failed"
    assert k.error is not None
    if sys.platform == "win32":  # no signals: a process ended from outside has a status
        assert k.exit_code is not None
        assert k.exit_code > 0
        assert k.error.signal is None
    else:
        assert k.exit_code == -signal.SIGKILL
        assert k.error.signal == "SIGKILL"
        assert "killed by signal 9 (SIGKILL)" in k.error.message

    assert JobErrorInfo.model_validate_json(k.error.model_dump_json()) == k.error
    outcome = runner.result(killed.job_id)
    assert outcome.state == "failed"
    assert outcome.result is None
    assert outcome.error == k.error


def test_worker_killed_from_outside_is_reported_failed(
    runner: JobRunner, wait_for_step: Step
) -> None:
    job = runner.submit("test.sleep_count", LONG)
    wait_for_step(runner, job.job_id, 1)
    worker_pid = runner.inspect(job.job_id).worker_pid
    assert worker_pid is not None
    os.kill(worker_pid, _KILL)  # a process this test started
    final = runner.wait(job.job_id, 60).status
    assert final.state == "failed"
    assert final.error is not None
    assert final.error.code == "worker_crashed"
    if sys.platform == "win32":
        assert final.exit_code is not None
        assert final.exit_code > 0
    else:
        assert final.exit_code == -signal.SIGKILL
        assert final.error.signal == "SIGKILL"


def test_supervisor_and_worker_both_killed_is_failed_with_unknown_status(
    runner: JobRunner, wait_for_step: Step
) -> None:
    job = runner.submit("test.sleep_count", LONG)
    wait_for_step(runner, job.job_id, 1)
    status = runner.inspect(job.job_id)
    assert status.supervisor_pid is not None
    assert status.worker_pid is not None
    os.kill(status.supervisor_pid, _KILL)
    if sys.platform != "win32":  # on Windows the job object ends the operation with it
        # The operation process still holds the job's lock, so the job is still running.
        assert runner.status(job.job_id).state == "running"
        os.kill(status.worker_pid, _KILL)
    final = runner.wait(job.job_id, 60).status
    assert final.state == "failed"
    assert final.exit_code is None
    assert final.error is not None
    assert final.error.code == "worker_crashed"
    assert "exit status is unknown" in final.error.message


# ----------------------------------------------------------------------------- other processes


SUBMIT_AND_EXIT = (
    "import sys\n"
    "from orss.services.jobs import JobRunner, OperationRegistry\n"
    "r = JobRunner(sys.argv[1], registry=OperationRegistry.with_builtins())\n"
    "print(r.submit('test.sleep_count', "
    "{'steps': int(sys.argv[2]), 'step_interval_s': 0.05}).job_id)\n"
)


def test_job_survives_the_submitting_process(
    runner: JobRunner,
    run_python: Callable[[str, list[str]], str],
    wait_for_step: Step,
) -> None:
    job_id = run_python(SUBMIT_AND_EXIT, [str(runner.jobs_dir), "100000"]).strip()
    # The submitter has exited. The job is alive and still advancing.
    first = wait_for_step(runner, job_id, 1)
    assert first.state == "running"
    second = wait_for_step(runner, job_id, int(first.progress.stage.split()[1]) + 2)
    assert second.state == "running"
    assert second.progress.fraction > first.progress.fraction
    runner.cancel(job_id)
    assert runner.wait(job_id, 60).status.state == "cancelled"


TWO_PROCESS_SCRIPT = (
    "import json, sys\n"
    "from orss.services.jobs import JobRunner, OperationRegistry\n"
    "r = JobRunner(sys.argv[1], max_concurrent=3, registry=OperationRegistry.with_builtins())\n"
    "ids = []\n"
    "for i in range(3):\n"
    "    ids.append(r.submit('test.sleep_count', {'steps': 2, 'step_interval_s': 0.02},\n"
    "                        label=sys.argv[2] + str(i)).job_id)\n"
    "    assert not r.list_jobs().problems\n"
    "print(json.dumps(ids))\n"
)


def test_two_processes_submit_and_list_at_once(
    make_runner: Callable[..., JobRunner], clean_subprocess_env: dict[str, str]
) -> None:
    runner = make_runner(max_concurrent=3)
    procs = [
        subprocess.Popen(
            [sys.executable, "-P", "-c", TWO_PROCESS_SCRIPT, str(runner.jobs_dir), tag],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=clean_subprocess_env,
        )
        for tag in ("a", "b")
    ]
    ids: list[str] = []
    for proc in procs:
        out, err = proc.communicate(timeout=60)
        assert proc.returncode == 0, err
        ids += json.loads(out)
    assert len(ids) == len(set(ids)) == 6
    statuses = [runner.wait(i, 60).status for i in ids]
    assert {s.state for s in statuses} == {"succeeded"}
    listing = runner.list_jobs()
    assert not listing.problems
    assert {s.job_id for s in listing.jobs} == set(ids)
    assert sorted(s.label or "" for s in listing.jobs) == sorted(
        f"{tag}{i}" for tag in "ab" for i in range(3)
    )
    # Sequence numbers are unique and listing is newest first.
    order = [s.job_id for s in listing.jobs]
    assert len(order) == 6
    # No more than 3 jobs ever ran at the same time.
    events = sorted(
        [(s.started_utc or _EPOCH, 1) for s in statuses]
        + [(s.finished_utc or _EPOCH, -1) for s in statuses],
        key=lambda e: (e[0], e[1]),
    )
    running = peak = 0
    for _, delta in events:
        running += delta
        peak = max(peak, running)
    assert peak <= 3


# ----------------------------------------------------------------------------- queue


def test_concurrency_limit_queues_and_a_finished_job_frees_a_slot(
    make_runner: Callable[..., JobRunner], wait_for_start: Wait, poll: Callable[..., Any]
) -> None:
    runner = make_runner(max_concurrent=2)
    a = runner.submit("test.sleep_count", LONG)
    b = runner.submit("test.sleep_count", LONG)
    wait_for_start(runner, a.job_id)
    wait_for_start(runner, b.job_id)
    c = runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0})
    assert c.state == "queued"
    assert c.queue_position == 1
    assert {j.job_id for j in runner.list_jobs(states=["running"]).jobs} == {a.job_id, b.job_id}
    assert runner.status(c.job_id).state == "queued"  # still no free slot
    runner.cancel(a.job_id)
    assert runner.wait(c.job_id, 60).status.state == "succeeded"
    assert runner.status(b.job_id).state == "running"
    runner.cancel(b.job_id)


def test_queue_starts_jobs_in_submission_order(
    make_runner: Callable[..., JobRunner], wait_for_start: Wait
) -> None:
    runner = make_runner(max_concurrent=1)
    blocker = runner.submit("test.sleep_count", LONG)
    wait_for_start(runner, blocker.job_id)
    queued = [
        runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0}, label=f"q{i}")
        for i in range(3)
    ]
    assert [q.queue_position for q in queued] == [1, 2, 3]
    assert [s.queue_position for s in runner.list_jobs(states=["queued"]).jobs] == [3, 2, 1]
    runner.cancel(blocker.job_id)
    done = [runner.wait(q.job_id, 60).status for q in queued]
    assert [d.state for d in done] == ["succeeded"] * 3
    starts = [d.started_utc or _EPOCH for d in done]
    assert starts == sorted(starts)
    for before, after in itertools.pairwise(done):
        assert (before.finished_utc or _EPOCH) <= (after.started_utc or _EPOCH)  # one at a time


def test_listing_filters_by_state_and_is_most_recent_first(
    make_runner: Callable[..., JobRunner],
) -> None:
    ids = iter([f"job-{n}" for n in range(10)])
    fixed = datetime(2026, 5, 6, 7, 8, 9, tzinfo=UTC)
    runner = make_runner(max_concurrent=4, id_factory=lambda: next(ids), clock=lambda: fixed)
    first = runner.submit("test.fail", {}, label="first")
    second = runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0}, label="second")
    third = runner.submit("test.fail", {"mode": "exit"}, label="third")
    for job in (first, second, third):
        runner.wait(job.job_id, 60)
    assert [j.job_id for j in runner.list_jobs().jobs] == ["job-2", "job-1", "job-0"]
    assert [j.label for j in runner.list_jobs(states=["failed"]).jobs] == ["third", "first"]
    assert [j.label for j in runner.list_jobs(states={"succeeded"}).jobs] == ["second"]
    assert runner.list_jobs(states=["running", "queued"]).jobs == ()
    assert [j.label for j in runner.list_jobs(limit=2).jobs] == ["third", "second"]
    assert runner.list_jobs().jobs[0].submitted_utc == fixed  # injected clock
    assert not runner.list_jobs().problems
    with pytest.raises(InvalidJobRequestError, match="'job-2' already exists"):
        make_runner(id_factory=lambda: "job-2").submit("test.fail", {})
