"""Damaged, missing and stray files in the jobs directory; workers that vanished (AC 4, 6).

Jobs here are written by hand with ``prepare`` so no worker is started, except where a test
needs the runner to start one.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orss import _os
from orss.errors import CorruptJobStateError, JobNotFinishedError
from orss.services.jobs import JobRunner, JobStatus

Prepare = Callable[..., Any]


def terminal(prepare: Prepare, jobs: Path, job_id: str, seq: int = 1) -> Any:
    paths = prepare(jobs, job_id, state="succeeded", seq=seq)
    return paths


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"schema_version": 3, "state": "succ', "truncated or invalid"),
        ("", "truncated or invalid"),
        ("\x00\xff\xfe binary garbage", "truncated or invalid"),
        ('{"schema_version": 3, "state": "paused"}', "state"),
        ('{"schema_version": 4, "state": "queued"}', "newer version"),
        ('{"schema_version": 1, "state": "queued"}', "older version"),
        ('{"schema_version": 2, "state": "queued"}', "older version"),
        ('{"schema_version": 3, "state": "queued", "surprise": 1}', "surprise"),
        ("[1, 2, 3]", "truncated or invalid"),
    ],
)
def test_damaged_state_file_is_reported_with_its_name(
    runner: JobRunner, prepare: Prepare, content: str, expected: str
) -> None:
    paths = terminal(prepare, runner.jobs_dir, "broken")
    paths.state.write_bytes(content.encode("utf-8", errors="surrogateescape"))
    with pytest.raises(CorruptJobStateError) as info:
        runner.status("broken")
    message = str(info.value)
    assert str(paths.state) in message
    assert expected in message
    assert "remove the job directory" in message


def test_listing_reports_unreadable_jobs_and_still_lists_the_rest(
    runner: JobRunner, prepare: Prepare
) -> None:
    terminal(prepare, runner.jobs_dir, "good-1", seq=1)
    bad_state = terminal(prepare, runner.jobs_dir, "bad-state", seq=2)
    bad_state.state.write_text('{"schema_ve')
    bad_record = terminal(prepare, runner.jobs_dir, "bad-record", seq=3)
    bad_record.record.write_text("not json")
    no_record = terminal(prepare, runner.jobs_dir, "no-record", seq=4)
    no_record.record.unlink()
    no_state = terminal(prepare, runner.jobs_dir, "no-state", seq=5)
    no_state.state.unlink()
    terminal(prepare, runner.jobs_dir, "good-2", seq=6)
    listing = runner.list_jobs()
    assert [j.job_id for j in listing.jobs] == ["good-2", "good-1"]
    problems = {p.path: p for p in listing.problems}
    assert set(problems) == {"bad-state", "bad-record", "no-record", "no-state"}
    assert all(p.code == "corrupt_job_state" for p in problems.values())
    assert "is missing" in problems["no-state"].message
    assert str(runner.jobs_dir) not in " ".join(p.message for p in problems.values())
    assert "<jobs>" in problems["no-state"].message
    assert "state.json" in problems["bad-state"].message
    assert "job.json" in problems["bad-record"].message
    # status of a healthy job is unaffected
    assert runner.status("good-1").state == "succeeded"
    # and a filtered listing does not crash either
    assert [j.job_id for j in runner.list_jobs(states=["failed"]).jobs] == []


def test_damaged_progress_and_log_are_warnings_not_errors(
    runner: JobRunner, prepare: Prepare
) -> None:
    paths = terminal(prepare, runner.jobs_dir, "j1")
    paths.progress.write_text('{"fraction": 0.5, "sta')
    paths.log.write_bytes(b"ok line\n\xff\xfe broken \xc3\n")
    status = runner.status("j1")
    assert status.state == "succeeded"
    assert status.progress.stage == ""
    assert status.progress.fraction == 1.0  # a succeeded job is complete whatever the file says
    assert len(status.warnings) == 1
    assert "<jobs>/j1/progress.json" in status.warnings[0].replace(
        os.sep, "/"
    )  # no absolute server path
    assert str(runner.jobs_dir) not in status.warnings[0]
    assert status.log_tail[0] == "ok line"
    assert "\ufffd" in status.log_tail[1]
    # a damaged progress file of an unfinished job reads as no progress
    other = prepare(runner.jobs_dir, "j2", state="succeeded", seq=2)
    other.progress.write_text('{"schema_version": 1, "fraction": 7, "stage": "x", "updated_at": 1}')
    assert runner.status("j2").warnings


def test_progress_and_log_of_a_job_that_never_reported(runner: JobRunner, prepare: Prepare) -> None:
    prepare(runner.jobs_dir, "j1", state="succeeded")
    status = runner.status("j1")
    assert status.progress.fraction == 1.0
    assert status.progress.updated_utc is None
    assert status.log_tail == ()
    assert status.warnings == ()


def test_running_job_whose_workers_are_gone_is_reported_failed(
    runner: JobRunner, prepare: Prepare, tmp_path: Path
) -> None:
    out = tmp_path / "lost-out"
    out.mkdir()
    (out / "half.bin").write_text("x")
    paths = prepare(runner.jobs_dir, "lost", state="running", output_dir=out)
    paths.worker_log.write_text("Traceback ...\nSegmentation fault\n")
    paths.worker_lock.write_text("")  # a stale lock file nobody holds
    status = runner.status("lost")
    assert status.state == "failed"
    assert status.exit_code is None
    assert status.error is not None
    assert status.error.code == "worker_crashed"
    assert "exit status is unknown" in status.error.message
    assert status.error.detail is not None
    assert "Segmentation fault" in status.error.detail
    assert status.outputs_partial
    assert json.loads((out / "ORSS-JOB-PARTIAL.json").read_text())["state"] == "failed"
    assert (out / "half.bin").exists()


def test_running_job_with_no_lock_file_is_reported_failed(
    runner: JobRunner, prepare: Prepare
) -> None:
    prepare(runner.jobs_dir, "lost", state="running")
    assert runner.status("lost").state == "failed"


def test_a_running_job_with_a_live_lock_is_left_alone(runner: JobRunner, prepare: Prepare) -> None:

    paths = prepare(runner.jobs_dir, "alive", state="running")
    fd = os.open(paths.worker_lock, os.O_RDWR | os.O_CREAT)
    _os.lock(fd, blocking=True)
    try:
        assert runner.status("alive").state == "running"
        assert runner.list_jobs(states=["running"]).jobs[0].job_id == "alive"
        with pytest.raises(JobNotFinishedError):
            runner.result("alive")
    finally:
        os.close(fd)
    assert runner.status("alive").state == "failed"  # the holder is gone


def test_result_of_a_succeeded_job_without_its_result_file(
    runner: JobRunner, prepare: Prepare
) -> None:
    paths = prepare(runner.jobs_dir, "j1", state="succeeded")
    with pytest.raises(CorruptJobStateError, match="missing or unreadable"):
        runner.result("j1")
    paths.outcome.write_text('{"schema_version": 3, "kind": "succ')
    with pytest.raises(CorruptJobStateError, match="missing or unreadable"):
        runner.result("j1")


def test_stray_entries_in_the_jobs_directory_are_ignored(
    runner: JobRunner, prepare: Prepare, tmp_path: Path
) -> None:
    terminal(prepare, runner.jobs_dir, "real")
    (runner.jobs_dir / "a-file").write_text("x")
    (runner.jobs_dir / ".hidden").mkdir()
    (runner.jobs_dir / "bad name").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (runner.jobs_dir / "linked").symlink_to(outside, target_is_directory=True)
    listing = runner.list_jobs()
    assert [j.job_id for j in listing.jobs] == ["real"]
    assert listing.problems == ()


def test_sequence_counter_survives_damage(runner: JobRunner, prepare: Prepare) -> None:
    from orss.services.jobs._store import JobStore

    terminal(prepare, runner.jobs_dir, "old", seq=7)
    store = JobStore(runner.jobs_dir)
    with store.lock():
        assert store.next_seq() == 8  # no counter file yet: rebuilt from the records
        assert store.next_seq() == 9
    (runner.jobs_dir / ".seq").write_text("garbage")
    with store.lock():
        assert store.next_seq() == 8  # damaged counter: rebuilt again (no job holds 8 or 9)
    (runner.jobs_dir / ".seq").unlink()
    with store.lock():
        assert store.next_seq() == 8


def test_a_damaged_job_does_not_block_the_queue(
    make_runner: Callable[..., JobRunner], prepare: Prepare
) -> None:
    runner = make_runner(max_concurrent=1)
    broken = terminal(prepare, runner.jobs_dir, "broken", seq=1)
    broken.state.write_text("{")
    job = runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0})
    final: JobStatus = runner.wait(job.job_id, 60).status
    assert final.state == "succeeded"
    assert [p.path for p in runner.list_jobs().problems] == ["broken"]


def test_state_file_rewritten_atomically_leaves_no_temporary_files(runner: JobRunner) -> None:
    job = runner.submit("test.sleep_count", {"steps": 2, "step_interval_s": 0})
    runner.wait(job.job_id, 60)
    names = sorted(p.name for p in (runner.jobs_dir / job.job_id).iterdir())
    assert names == [
        "job.json",
        "log.txt",
        "outcome.json",
        "progress.json",
        "state.json",
        "supervisor.lock",
        "worker.lock",
        "worker.log",
    ]
    assert list((runner.jobs_dir / ".staging").iterdir()) == []


def test_project_dir_output_is_not_created_for_a_job_that_fails_to_start(
    make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("exec format error")

    monkeypatch.setattr("orss._os.subprocess.Popen", refuse)
    runner = make_runner(max_concurrent=1)
    out = tmp_path / "never-made"
    job = runner.submit("test.fail", {}, output_dir=out)
    assert job.state == "failed"
    assert job.error is not None
    assert job.error.code == "worker_start_failed"
    assert "exec format error" in job.error.message
    assert not out.exists()
    # the failed start did not take the slot
    assert runner.status(job.job_id).state == "failed"
