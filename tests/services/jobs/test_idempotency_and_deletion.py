"""Idempotency keys and deletion under crashes: a process killed between two steps must not
create a second job, release a key while its job exists, or hide a job without a trace."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orss.errors import IdempotencyConflictError, UnknownJobError
from orss.services.jobs import JobRunner

QUICK = {"steps": 1, "step_interval_s": 0}

CRASH_SCRIPT = """
import os, sys
import pathlib
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.jobs import runner as R, _store as S

jobs_dir, action, point, arg = sys.argv[1:5]
runner = JobRunner(jobs_dir, registry=OperationRegistry.with_builtins())

def die():
    os._exit(9)  # what SIGKILL does: no cleanup, no finally block

if point == "after_rename":
    original = pathlib.Path.rename
    def rename(self, target):
        result = original(self, target)
        die()
    pathlib.Path.rename = rename
elif point == "before_rename":
    def rename(self, target):
        die()
    pathlib.Path.rename = rename
elif point == "after_drop_entries":
    original = S.JobStore.drop_entries
    def drop(self, record):
        original(self, record)
        die()
    S.JobStore.drop_entries = drop
elif point == "after_place_entry":
    original = S.JobStore.place_entry
    def place(self, record, state):
        original(self, record, state)
        die()
    S.JobStore.place_entry = place

if action == "submit":
    runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0}, idempotency_key="key-1")
elif action == "delete":
    runner.delete(arg)
elif action == "prune":
    runner.prune(0)
sys.exit(0)
"""


def crash(
    jobs_dir: Path, env: dict[str, str], action: str, point: str, arg: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-P", "-c", CRASH_SCRIPT, str(jobs_dir), action, point, arg],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def job_dirs(runner: JobRunner) -> list[str]:
    return sorted(p.name for p in runner.jobs_dir.glob("job-*"))


@pytest.mark.parametrize("point", ["before_rename", "after_place_entry", "after_rename"])
def test_a_process_killed_while_submitting_never_lets_a_retry_create_a_second_job(
    runner: JobRunner, clean_subprocess_env: dict[str, str], point: str
) -> None:
    done = crash(runner.jobs_dir, clean_subprocess_env, "submit", point)
    assert done.returncode == 9, done.stderr
    retried = runner.submit("test.sleep_count", QUICK, idempotency_key="key-1")
    again = runner.submit("test.sleep_count", QUICK, idempotency_key="key-1")
    assert again.job_id == retried.job_id
    assert job_dirs(runner) == [retried.job_id]  # exactly one job, whichever step it died at
    assert runner.wait(retried.job_id, 60).status.state == "succeeded"
    assert [j.job_id for j in runner.list_jobs().jobs] == [retried.job_id]


def test_a_job_that_survived_the_kill_holds_its_key(
    runner: JobRunner, clean_subprocess_env: dict[str, str]
) -> None:
    """The step the review found: killed right after the staging rename, the key must already
    point at the job."""
    done = crash(runner.jobs_dir, clean_subprocess_env, "submit", "after_rename")
    assert done.returncode == 9
    (existing,) = job_dirs(runner)
    retried = runner.submit("test.sleep_count", QUICK, idempotency_key="key-1")
    assert retried.job_id == existing


@pytest.mark.parametrize("action", ["delete", "prune"])
def test_a_delete_killed_before_it_changed_anything_leaves_the_job_and_its_key(
    runner: JobRunner, clean_subprocess_env: dict[str, str], action: str
) -> None:
    job = runner.submit("test.sleep_count", QUICK, idempotency_key="key-d")
    runner.wait(job.job_id, 60)
    done = crash(runner.jobs_dir, clean_subprocess_env, action, "before_rename", job.job_id)
    assert done.returncode == 9
    assert [j.job_id for j in runner.list_jobs().jobs] == [job.job_id]  # visible
    assert runner.status(job.job_id).state == "succeeded"
    assert runner.submit("test.sleep_count", QUICK, idempotency_key="key-d").job_id == job.job_id


@pytest.mark.parametrize("action", ["delete", "prune"])
def test_a_delete_killed_after_removing_the_directory_has_deleted_the_job_entirely(
    runner: JobRunner, clean_subprocess_env: dict[str, str], action: str
) -> None:
    job = runner.submit("test.sleep_count", QUICK, idempotency_key="key-d")
    runner.wait(job.job_id, 60)
    done = crash(runner.jobs_dir, clean_subprocess_env, action, "after_rename", job.job_id)
    assert done.returncode == 9
    assert job_dirs(runner) == []
    with pytest.raises(UnknownJobError):
        runner.status(job.job_id)
    assert runner.list_jobs().jobs == ()  # no job hidden behind a stale entry
    assert list((runner.jobs_dir / "final").iterdir()) == []  # the stale entry was cleaned
    fresh = runner.submit("test.sleep_count", QUICK, idempotency_key="key-d")  # key is free
    assert fresh.job_id != job.job_id
    runner.wait(fresh.job_id, 60)


def test_a_delete_killed_after_the_entries_still_deleted_the_job(
    runner: JobRunner, clean_subprocess_env: dict[str, str]
) -> None:
    job = runner.submit("test.sleep_count", QUICK, idempotency_key="key-d")
    runner.wait(job.job_id, 60)
    done = crash(runner.jobs_dir, clean_subprocess_env, "delete", "after_drop_entries", job.job_id)
    assert done.returncode == 9
    assert job_dirs(runner) == []
    assert runner.list_jobs().jobs == ()
    assert runner.submit("test.sleep_count", QUICK, idempotency_key="key-d").job_id != job.job_id


# ----------------------------------------------------------------- lookup before the free-dir check


def test_resubmitting_a_finished_output_dir_job_with_the_same_key_returns_it(
    runner: JobRunner, tmp_path: Path
) -> None:
    out = tmp_path / "free-out"
    first = runner.submit(
        "test.sleep_count", {**QUICK, "write_files": True}, output_dir=out, idempotency_key="k"
    )
    assert runner.wait(first.job_id, 60).status.state == "succeeded"
    assert any(out.iterdir())  # the directory is no longer empty
    again = runner.submit(
        "test.sleep_count", {**QUICK, "write_files": True}, output_dir=out, idempotency_key="k"
    )
    assert again.job_id == first.job_id
    from orss.errors import UnsafeJobOutputError

    with pytest.raises(UnsafeJobOutputError, match="not empty"):  # without the key it is refused
        runner.submit("test.sleep_count", {**QUICK, "write_files": True}, output_dir=out)
    assert len(job_dirs(runner)) == 1


@pytest.mark.parametrize(
    "changed",
    [{"label": "other"}, {"cancel_grace_s": 7.0}, {"label": None}],
    ids=["label", "grace", "label-removed"],
)
def test_the_fingerprint_covers_label_and_cancel_grace(
    runner: JobRunner, changed: dict[str, Any]
) -> None:
    base: dict[str, Any] = {"label": "one", "cancel_grace_s": 5.0}
    first = runner.submit("test.sleep_count", QUICK, idempotency_key="k", **base)
    same = runner.submit("test.sleep_count", QUICK, idempotency_key="k", **base)
    assert same.job_id == first.job_id
    with pytest.raises(IdempotencyConflictError) as caught:
        runner.submit("test.sleep_count", QUICK, idempotency_key="k", **{**base, **changed})
    assert caught.value.details["existing_job_id"] == first.job_id


def test_an_unreadable_key_target_is_treated_as_free_not_as_a_conflict(
    runner: JobRunner, make_runner: Callable[..., JobRunner]
) -> None:
    first = runner.submit("test.sleep_count", QUICK, idempotency_key="k")
    runner.wait(first.job_id, 60)
    (runner.jobs_dir / first.job_id / "job.json").write_text("{")
    second = runner.submit("test.sleep_count", QUICK, idempotency_key="k")
    assert second.job_id != first.job_id
