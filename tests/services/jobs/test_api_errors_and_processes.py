"""Only job errors escape (item 5), threads and processes (item 7), bounded text (item 8)."""

import contextlib
import os
import shutil
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from orss.errors import (
    InvalidJobRequestError,
    JobError,
    UnknownOperationError,
)
from orss.services.jobs import (
    JobErrorInfo,
    JobRunner,
    OperationRegistry,
    _worker,
    error_info,
)
from orss.services.jobs._layout import MAX_OUTCOME_READ_BYTES
from orss.services.jobs.context import ProgressReporter

Prepare = Callable[..., Any]
QUICK = {"steps": 1, "step_interval_s": 0}
LONG = {"steps": 100_000, "step_interval_s": 0.05}


# ----------------------------------------------------------------------------- item 5

BAD_CALLS: dict[str, Callable[[JobRunner], object]] = {
    "submit-list": lambda r: r.submit(["x"]),  # type: ignore[arg-type]
    "submit-int": lambda r: r.submit(5),  # type: ignore[arg-type]
    "submit-none": lambda r: r.submit(None),  # type: ignore[arg-type]
    "submit-output-dir-int": lambda r: r.submit("test.sleep_count", {}, output_dir=3),  # type: ignore[arg-type]
    "submit-output-dir-bytes": lambda r: r.submit("test.sleep_count", {}, output_dir=b"/x"),  # type: ignore[arg-type]
    "submit-output-dir-nul": lambda r: r.submit("test.sleep_count", {}, output_dir="a\x00b"),
    "submit-project-int": lambda r: r.submit("test.sleep_count", {}, project_root=3),  # type: ignore[arg-type]
    "submit-project-nul": lambda r: r.submit("test.sleep_count", {}, project_root="a\x00b"),
    "submit-parameters-int": lambda r: r.submit("test.sleep_count", 3),  # type: ignore[arg-type]
    "submit-parameters-bad-key": lambda r: r.submit("test.sleep_count", {1: 2}),  # type: ignore[dict-item]
    "submit-label-int": lambda r: r.submit("test.sleep_count", {}, label=5),  # type: ignore[arg-type]
    "submit-grace-list": lambda r: r.submit("test.sleep_count", {}, cancel_grace_s=[1]),  # type: ignore[arg-type]
    "submit-key-int": lambda r: r.submit("test.sleep_count", {}, idempotency_key=5),  # type: ignore[arg-type]
    "submit-inputs-int": lambda r: r.submit("test.sleep_count", {}, inputs=3),  # type: ignore[arg-type]
    "submit-area-int": lambda r: r.submit("test.sleep_count", {}, area=3),  # type: ignore[arg-type]
    "estimate-dict": lambda r: r.estimate({"a": 1}),  # type: ignore[arg-type]
    "estimate-params-int": lambda r: r.estimate("test.sleep_count", 5),  # type: ignore[arg-type]
    "list-states-nested": lambda r: r.list_jobs(states=[["queued"]]),  # type: ignore[list-item]
    "list-states-str": lambda r: r.list_jobs(states="queued"),
    "list-states-int": lambda r: r.list_jobs(states=3),  # type: ignore[arg-type]
    "list-limit-str": lambda r: r.list_jobs(limit="3"),  # type: ignore[arg-type]
    "list-limit-float": lambda r: r.list_jobs(limit=2.5),  # type: ignore[arg-type]
    "list-before-int": lambda r: r.list_jobs(before=5),  # type: ignore[arg-type]
    "list-project-int": lambda r: r.list_jobs(project_root=3),  # type: ignore[arg-type]
    "list-log-lines": lambda r: r.list_jobs(log_lines="x"),  # type: ignore[arg-type]
    "wait-str-timeout": lambda r: r.wait("job-x", "5"),  # type: ignore[arg-type]
    "wait-none-timeout": lambda r: r.wait("job-x", None),  # type: ignore[arg-type]
    "wait-nan-timeout": lambda r: r.wait("job-x", float("nan")),
    "wait-huge-timeout": lambda r: r.wait("job-x", 10**400),
    "wait-poll-str": lambda r: r.wait("job-x", 1, poll_interval_s="1"),  # type: ignore[arg-type]
    "wait-id-int": lambda r: r.wait(5, 1),  # type: ignore[arg-type]
    "status-int": lambda r: r.status(5),  # type: ignore[arg-type]
    "status-list": lambda r: r.status(["a"]),  # type: ignore[arg-type]
    "status-log-lines": lambda r: r.status("job-x", log_lines="5"),  # type: ignore[arg-type]
    "status-negative-log-lines": lambda r: r.status("job-x", log_lines=-1),
    "cancel-none": lambda r: r.cancel(None),  # type: ignore[arg-type]
    "result-dict": lambda r: r.result({}),  # type: ignore[arg-type]
    "delete-int": lambda r: r.delete(3),  # type: ignore[arg-type]
    "prune-str": lambda r: r.prune("1"),  # type: ignore[arg-type]
    "prune-none": lambda r: r.prune(None),  # type: ignore[arg-type]
    "prune-states-int": lambda r: r.prune(1, states=3),  # type: ignore[arg-type]
    "unknown-job": lambda r: r.status("job-nope"),
    "unknown-operation": lambda r: r.submit("render.scene"),
}


@pytest.mark.parametrize("name", sorted(BAD_CALLS))
def test_every_public_call_raises_only_job_errors(runner: JobRunner, name: str) -> None:
    """Item 5: type errors used to escape as raw TypeError or AttributeError."""
    with pytest.raises(JobError):
        BAD_CALLS[name](runner)
    assert list(runner.jobs_dir.glob("job-*")) == []


@pytest.mark.parametrize(
    "bad",
    [
        {"default_cancel_grace_s": "5"},
        {"default_cancel_grace_s": None},
        {"max_concurrent": "2"},
        {"max_concurrent": 2.5},
        {"registry": object()},
        {"clock": 5},
        {"id_factory": None},
    ],
)
def test_every_public_call_raises_only_job_errors_constructor(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(JobError):
        JobRunner(tmp_path / "j", **bad)
    for path in (3, None, b"x", "a\x00b", [1]):
        with pytest.raises(JobError):
            JobRunner(path)  # type: ignore[arg-type]


def test_a_clock_that_returns_the_wrong_thing_is_a_job_error(
    make_runner: Callable[..., JobRunner],
) -> None:
    runner = make_runner(clock=lambda: 5.0)  # type: ignore[arg-type,return-value]
    with pytest.raises(InvalidJobRequestError, match="timezone-aware datetime"):
        runner.submit("test.sleep_count", QUICK)


CALLS_ON_A_BROKEN_DIRECTORY: dict[str, Callable[[JobRunner], object]] = {
    "submit": lambda r: r.submit("test.sleep_count", QUICK),
    "status": lambda r: r.status("job-x"),
    "list_jobs": lambda r: r.list_jobs(),
    "cancel": lambda r: r.cancel("job-x"),
    "result": lambda r: r.result("job-x"),
    "wait": lambda r: r.wait("job-x", 0),
    "delete": lambda r: r.delete("job-x"),
    "prune": lambda r: r.prune(0),
    "rebuild_index": lambda r: r.rebuild_index(),
    "max_concurrent": lambda r: r.max_concurrent,
}


def _delete_dir(path: Path) -> None:
    shutil.rmtree(path)


def _replace_by_file(path: Path) -> None:
    shutil.rmtree(path)
    path.write_text("not a directory")


def _read_only(path: Path) -> None:
    path.chmod(0o500)


@pytest.mark.parametrize("call", sorted(CALLS_ON_A_BROKEN_DIRECTORY))
@pytest.mark.parametrize("damage", [_delete_dir, _replace_by_file, _read_only])
def test_a_deleted_or_read_only_jobs_directory_raises_job_errors(
    make_runner: Callable[..., JobRunner],
    tmp_path: Path,
    damage: Callable[[Path], None],
    call: str,
) -> None:
    if damage is _read_only and os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    runner = make_runner()
    damage(runner.jobs_dir)
    try:
        # a JobError is the expected outcome; success is fine too (a read-only directory reads)
        with contextlib.suppress(JobError):
            CALLS_ON_A_BROKEN_DIRECTORY[call](runner)
    finally:
        if runner.jobs_dir.is_dir():
            runner.jobs_dir.chmod(0o700)


def test_a_full_disk_while_submitting_raises_a_job_error_and_leaves_no_job(
    make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    from orss.errors import JobStorageError
    from orss.services.jobs import runner as runner_module

    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    runner = make_runner()
    monkeypatch.setattr(runner_module, "write_atomic", full)
    with pytest.raises(JobStorageError, match="No space left"):
        runner.submit("test.sleep_count", QUICK)
    monkeypatch.undo()
    assert list(runner.jobs_dir.glob("job-*")) == []
    assert list((runner.jobs_dir / ".staging").iterdir()) == []  # nothing left behind


# ----------------------------------------------------------------------------- item 7


def test_item7_the_runner_can_be_shared_by_threads(runner: JobRunner) -> None:
    errors: list[BaseException] = []
    ids: list[str] = []

    def work(n: int) -> None:
        try:
            for i in range(3):
                job = runner.submit("test.sleep_count", QUICK, label=f"t{n}-{i}")
                ids.append(job.job_id)
                runner.status(job.job_id)
                runner.list_jobs(limit=5)
                if i == 2:
                    runner.cancel(job.job_id)
                runner.wait(job.job_id, 60)
        except BaseException as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(work, range(8)))
    assert errors == []
    assert len(ids) == len(set(ids)) == 24
    listing = runner.list_jobs(limit=100)
    assert not listing.problems
    assert {j.job_id for j in listing.jobs} == set(ids)
    assert all(j.is_terminal for j in listing.jobs)
    assert {j.state for j in listing.jobs} <= {"succeeded", "cancelled"}


def test_item7_job_ids_are_lower_case_only(make_runner: Callable[..., JobRunner]) -> None:
    runner = make_runner(id_factory=lambda: "Job-UPPER")
    with pytest.raises(InvalidJobRequestError, match="lower-case"):
        runner.submit("test.sleep_count", QUICK)
    with pytest.raises(InvalidJobRequestError, match="lower-case"):
        runner.status("Job-UPPER")
    ok = make_runner().submit("test.sleep_count", QUICK)
    assert ok.job_id == ok.job_id.lower()


def test_item7_the_default_registry_is_empty(tmp_path: Path) -> None:
    runner = JobRunner(tmp_path / "j")
    assert runner.operations() == ()
    with pytest.raises(UnknownOperationError, match=r"registered operations: \(none\)"):
        runner.submit("test.sleep_count", QUICK)
    assert "test.fail" in OperationRegistry.with_builtins().names()


def test_item7_max_concurrent_is_stored_in_the_directory_and_shared(
    make_runner: Callable[..., JobRunner], wait_for_start: Callable[..., Any], tmp_path: Path
) -> None:
    first = make_runner(max_concurrent=1)
    second = make_runner()  # no value: it takes the stored one
    assert second.max_concurrent == 1
    jobs = [second.submit("test.sleep_count", LONG) for _ in range(3)]
    wait_for_start(second, jobs[0].job_id)
    states = [first.status(j.job_id).state for j in jobs]
    assert states.count("running") == 1
    assert states.count("queued") == 2
    third = make_runner(max_concurrent=2)  # an explicit value replaces it for everybody
    assert first.max_concurrent == 2
    assert third.max_concurrent == 2
    assert (first.jobs_dir / ".config.json").read_text().count("max_concurrent") == 1
    assert [first.status(j.job_id).state for j in jobs].count("running") == 2


def test_item7_a_finished_supervisor_is_reaped_not_left_a_zombie(
    runner: JobRunner, poll: Callable[..., Any]
) -> None:
    job = runner.submit("test.sleep_count", QUICK)
    assert job.supervisor_pid is not None
    pid = job.supervisor_pid
    runner.wait(job.job_id, 60)

    def gone() -> bool:
        out = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
        ).stdout.strip()
        return out == ""

    # no runner call is made while we wait: only the reaper thread can collect the process
    poll(gone)


def test_item7_stale_staging_directories_are_cleaned_and_fresh_ones_kept(
    runner: JobRunner,
) -> None:
    staging = runner.jobs_dir / ".staging"
    old = staging / "new-dead"
    fresh = staging / "new-live"
    for path in (old, fresh):
        path.mkdir()
        (path / "job.json").write_text("{}")
    long_ago = time.time() - 3600
    os.utime(old, (long_ago, long_ago))
    runner.submit("test.sleep_count", QUICK)
    assert not old.exists()
    assert fresh.exists()


def test_item7_an_interrupted_submit_leaves_nothing_after_cleanup(
    runner: JobRunner, clean_subprocess_env: dict[str, str]
) -> None:
    script = textwrap.dedent(
        """
        import os, sys
        from pathlib import Path
        from orss.services.jobs import JobRunner, OperationRegistry

        real_rename = Path.rename

        def dying(self, target):
            if self.name.startswith("new-"):
                os._exit(0)  # killed after the index entry, before the directory moved
            return real_rename(self, target)

        Path.rename = dying
        r = JobRunner(sys.argv[1], registry=OperationRegistry.with_builtins())
        r.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0})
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
    leftovers = list((runner.jobs_dir / ".staging").iterdir())
    assert len(leftovers) == 1
    assert len(list((runner.jobs_dir / "queued").iterdir())) == 1  # an entry without a job
    assert list(runner.jobs_dir.glob("job-*")) == []
    # the next calls clean up: the entry at once, the staging directory once it is stale
    assert runner.list_jobs().jobs == ()
    assert list((runner.jobs_dir / "queued").iterdir()) == []
    long_ago = time.time() - 3600
    os.utime(leftovers[0], (long_ago, long_ago))
    runner.list_jobs()
    assert list((runner.jobs_dir / ".staging").iterdir()) == []


def test_item7_status_documents_its_side_effects() -> None:
    doc = " ".join((JobRunner.status.__doc__ or "").replace("**", "").split())
    for word in (
        "Side effects",
        "finishes jobs whose worker vanished",
        "starts queued jobs",
        "GET",
    ):
        assert word in doc


def test_item7_rebuilding_the_index_restores_listings(runner: JobRunner) -> None:
    a = runner.submit("test.sleep_count", QUICK).job_id
    b = runner.submit("test.fail", {}).job_id
    runner.wait(a, 60)
    runner.wait(b, 60)
    for kind in ("queued", "running", "final"):
        for entry in (runner.jobs_dir / kind).iterdir():
            entry.unlink()
    assert runner.list_jobs().jobs == ()
    assert runner.rebuild_index() == 2
    assert [j.job_id for j in runner.list_jobs().jobs] == [b, a]
    assert [j.state for j in runner.list_jobs(states=["failed"]).jobs] == ["failed"]


def test_item7_a_jobs_directory_from_version_1_is_refused_clearly(tmp_path: Path) -> None:
    from orss.errors import CorruptJobStateError

    old = tmp_path / "old"
    (old / "job-aaaaaaaaaaaa").mkdir(parents=True)
    (old / "job-aaaaaaaaaaaa" / "job.json").write_text('{"schema_version": 1}')
    with pytest.raises(CorruptJobStateError, match="older version of ORSS"):
        JobRunner(old)


# ----------------------------------------------------------------------------- item 8


def test_item8_error_messages_are_truncated_and_control_characters_escaped(
    runner: JobRunner,
) -> None:
    job = runner.submit("test.stress", {"mode": "control_error"})
    status = runner.wait(job.job_id, 60).status
    assert status.state == "failed"
    error = status.error
    assert error is not None
    assert "\x1b" not in error.message
    assert "\\x1b[31mred" in error.message
    assert "\u202e" not in error.message
    assert "\\u202eevil" in error.message
    assert len(error.message) == 2000
    assert error.message.endswith("...[truncated]")
    assert error.detail is not None
    assert len(error.detail) <= 4000
    assert not [c for c in error.detail if ord(c) < 32 and c not in "\n\t"]
    assert "\u202e" not in error.detail


def test_item8_job_error_info_bounds_whatever_it_is_given() -> None:
    info = JobErrorInfo(
        code="x",
        message="a\x00b\x1b\u202e\u2028" * 3000,
        detail="\x07" * 10_000 + "\nline",
        exception_type="E\x1bT",
    )
    assert len(info.message) <= 2000
    assert len(info.detail or "") <= 4000
    assert "\x00" not in info.message
    assert info.exception_type == "E\\x1bT"
    exc = InvalidJobRequestError("bad\x1b[0m" + "y" * 5000)
    assert len(error_info(exc).message) == 2000
    assert "\x1b" not in error_info(exc).message


@pytest.mark.parametrize(
    "char", ["\n", "\r", "\t", "\x00", "\x1b", "\x7f", "\u202e", "\u2066", "\u2028"]
)
def test_item8_label_refuses_control_and_bidirectional_characters(
    runner: JobRunner, char: str
) -> None:
    with pytest.raises(InvalidJobRequestError, match="control characters"):
        runner.submit("test.sleep_count", QUICK, label=f"a{char}b")
    ok = runner.submit("test.sleep_count", QUICK, label="plain text, ünïcode ✓ is fine")
    assert ok.label == "plain text, ünïcode ✓ is fine"


def test_item8_log_and_stage_texts_are_escaped_when_written_and_when_read(
    runner: JobRunner, prepare: Prepare, tmp_path: Path
) -> None:
    reporter = ProgressReporter(tmp_path / "p.json", tmp_path / "l.txt")
    reporter.log("clear\x1b[2Jscreen \u202e")
    reporter.report(0.5, "stage\x1b[31m")
    assert "\x1b" not in (tmp_path / "l.txt").read_text()
    assert "\x1b" not in (tmp_path / "p.json").read_text()
    paths = prepare(runner.jobs_dir, "j1", state="succeeded")
    paths.log.write_bytes(b"raw \x1b[2J line\n")  # written by something else
    paths.progress.write_text(
        '{"schema_version": 2, "sequence": 1, "fraction": 0.5, "stage": "s\\u001b[0m", '
        '"updated_utc": "2026-01-01T00:00:00Z"}'
    )
    status = runner.status("j1")
    assert status.log_tail == ("raw \\x1b[2J line",)
    assert status.progress.stage == "s\\x1b[0m"


def test_item8_an_oversized_result_is_reported_as_such(runner: JobRunner) -> None:
    job = runner.submit("test.stress", {"mode": "big_result", "size_bytes": 5_000_000})
    status = runner.wait(job.job_id, 120).status
    assert status.state == "failed"
    assert status.error is not None
    assert status.error.code == "outcome_too_large"
    assert "over the limit of 4194304" in status.error.message
    assert "exited" not in status.error.message
    assert (runner.jobs_dir / job.job_id / "outcome.json").stat().st_size < 4096  # not the 5 MB


def test_item8_an_outcome_file_over_the_read_limit_is_not_called_a_crash(
    runner: JobRunner, prepare: Prepare
) -> None:
    paths = prepare(runner.jobs_dir, "j1", state="running")
    with paths.outcome.open("wb") as handle:
        handle.truncate(MAX_OUTCOME_READ_BYTES + 1)  # sparse: costs no disk
    status = runner.status("j1")
    assert status.state == "failed"
    assert status.error is not None
    assert status.error.code == "outcome_too_large"
    assert "write large data to files" in status.error.message


def test_item8_an_unparsable_outcome_is_reported_as_unreadable(
    runner: JobRunner, prepare: Prepare
) -> None:
    paths = prepare(runner.jobs_dir, "j1", state="running")
    paths.outcome.write_text('{"schema_version": 2, "kind": "succ')
    status = runner.status("j1")
    assert status.state == "failed"
    assert status.error is not None
    assert status.error.code == "outcome_unreadable"
    assert "outcome" in status.error.message


def test_item8_worker_log_stays_bounded(
    tmp_path: Path, prepare: Prepare, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    limit = 64 * 1024
    monkeypatch.setattr(_worker, "MAX_WORKER_LOG_BYTES", limit)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    paths = prepare(
        jobs,
        "j1",
        state="running",
        operation="test.stress",
        parameters={"mode": "noisy", "size_bytes": 1 << 20, "interval_s": 0.003},
    )
    fd = os.open(paths.worker_lock, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert _worker.supervise(str(jobs), "j1", fd, poll_interval_s=0.005) == 0
    finally:
        os.close(fd)
    assert paths.worker_log.stat().st_size < 8 * limit  # 1 MiB was written in total
