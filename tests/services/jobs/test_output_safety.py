"""Outputs cannot escape their directory (item 3).

Attacks tested: a symbolic link planted at the output path before the runner writes the
partial-output marker; the output directory replaced by a symbolic link while the job runs; a
link planted at the marker's own name; a link planted between submit and start; and the rules for
a free ``output_dir``.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orss import _os
from orss.errors import UnsafeJobOutputError
from orss.services.jobs import JobRunner, JobStatus, _child
from orss.services.jobs._layout import PARTIAL_MARKER_NAME
from orss.services.jobs._safedir import (
    check_free_output_dir,
    open_chain,
    same_directory,
    write_file_atomic_in,
)
from orss.services.jobs._store import JobStore
from orss.services.jobs.context import CancellationToken, JobContext, ProgressReporter
from orss.services.projects import create_project

Prepare = Callable[..., Any]
QUICK = {"steps": 1, "step_interval_s": 0}


@pytest.fixture
def jobs_dir(tmp_path: Path) -> Path:
    path = tmp_path / "jobs"
    path.mkdir()
    return path


@pytest.fixture
def victim(tmp_path: Path) -> Path:
    """A directory outside everything a job may write to."""
    path = tmp_path / "victim"
    path.mkdir()
    return path


def finalize_failed(jobs_dir: Path, job_id: str) -> Any:
    from datetime import UTC, datetime

    return JobStore(jobs_dir).finalize(
        job_id, now=datetime.now(UTC), exit_code=1, hard_cancelled=False
    )


# ----------------------------------------------------------------------------- the marker


def test_marker_is_not_written_through_a_symlink_planted_at_the_output_path(
    tmp_path: Path, jobs_dir: Path, victim: Path, prepare: Prepare
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    prepare(jobs_dir, "j1", state="running", output_dir=out.resolve())
    out.rmdir()
    out.symlink_to(victim, target_is_directory=True)  # planted before the marker is written
    state = finalize_failed(jobs_dir, "j1")
    assert state.state == "failed"
    assert not state.outputs_partial
    assert list(victim.iterdir()) == []  # nothing was written outside
    assert any("symbolic link" in note for note in state.notes)


def test_marker_is_not_written_through_a_symlinked_parent(
    tmp_path: Path, jobs_dir: Path, victim: Path, prepare: Prepare
) -> None:
    parent = tmp_path / "parent"
    (parent / "out").mkdir(parents=True)
    prepare(jobs_dir, "j1", state="running", output_dir=(parent / "out").resolve())
    (parent / "out").rmdir()
    parent.rmdir()
    parent.symlink_to(victim, target_is_directory=True)
    (victim / "out").mkdir()
    state = finalize_failed(jobs_dir, "j1")
    assert not state.outputs_partial
    assert list((victim / "out").iterdir()) == []


def test_a_link_planted_at_the_marker_name_is_replaced_not_followed(
    tmp_path: Path, jobs_dir: Path, victim: Path, prepare: Prepare
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    prepare(jobs_dir, "j1", state="running", output_dir=out.resolve())
    target = victim / "precious.txt"
    target.write_text("keep me")
    (out / PARTIAL_MARKER_NAME).symlink_to(target)
    state = finalize_failed(jobs_dir, "j1")
    assert state.outputs_partial
    assert target.read_text() == "keep me"  # the link was replaced, not written through
    marker = out / PARTIAL_MARKER_NAME
    assert not marker.is_symlink()
    assert json.loads(marker.read_text())["job_id"] == "j1"


def test_project_job_marker_is_not_written_when_the_job_directory_became_a_link(
    tmp_path: Path, jobs_dir: Path, victim: Path, prepare: Prepare
) -> None:
    project = tmp_path / "project"
    create_project(project, "p")
    out = project.resolve() / "outputs" / "j1"
    out.mkdir()
    prepare(
        jobs_dir,
        "j1",
        state="running",
        output_dir=out,
        project_root=project.resolve(),
        area="outputs",
    )
    out.rmdir()
    out.symlink_to(victim, target_is_directory=True)
    state = finalize_failed(jobs_dir, "j1")
    assert not state.outputs_partial
    assert list(victim.iterdir()) == []
    assert any("symbolic link" in note for note in state.notes)


def test_a_missing_output_directory_just_has_no_marker(
    tmp_path: Path, jobs_dir: Path, prepare: Prepare
) -> None:
    prepare(jobs_dir, "j1", state="running", output_dir=(tmp_path / "never").resolve())
    state = finalize_failed(jobs_dir, "j1")
    assert not state.outputs_partial
    assert state.notes == ()
    assert not (tmp_path / "never").exists()


def test_the_marker_itself_is_still_written_for_a_normal_directory(
    tmp_path: Path, jobs_dir: Path, prepare: Prepare
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "half.bin").write_text("x")
    prepare(jobs_dir, "j1", state="running", output_dir=out.resolve())
    state = finalize_failed(jobs_dir, "j1")
    assert state.outputs_partial
    assert json.loads((out / PARTIAL_MARKER_NAME).read_text())["state"] == "failed"
    assert not list(out.glob(".*.tmp"))
    assert (out / "half.bin").read_text() == "x"


# ----------------------------------------------------------------------------- mid-run replacement


def test_replacing_the_output_directory_mid_run_writes_nothing_outside(
    runner: JobRunner,
    tmp_path: Path,
    victim: Path,
    wait_for_step: Callable[..., JobStatus],
    poll: Callable[..., Any],
) -> None:
    project = tmp_path / "project"
    create_project(project, "p")
    job = runner.submit(
        "test.sleep_count",
        {"steps": 200, "step_interval_s": 0.05, "write_files": True},
        project_root=project,
    )
    wait_for_step(runner, job.job_id, 2)
    out = project / "outputs" / job.job_id
    moved = project / "outputs" / "moved-away"
    out.rename(moved)  # the attacker swaps the directory for a link to somewhere else
    out.symlink_to(victim, target_is_directory=True)
    final = poll(lambda: (s := runner.status(job.job_id)).is_terminal and s)
    assert final.state == "failed"
    assert final.error is not None
    assert final.error.code == "unsafe_job_output"
    assert "no longer the directory" in final.error.message
    assert list(victim.iterdir()) == []  # nothing escaped, not even the partial marker
    assert not final.outputs_partial
    assert any("symbolic link" in w for w in final.warnings)
    assert (moved / "step_00001.txt").is_file()  # what was written before stays where it was


def test_context_checks_and_plain_names(tmp_path: Path, victim: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    fd = open_chain(out.resolve())
    try:
        reporter = ProgressReporter(tmp_path / "p.json", tmp_path / "l.txt")
        context = JobContext(
            job_id="j",
            output_dir=out.resolve(),
            progress=reporter,
            cancel=CancellationToken(tmp_path / "c"),
            output_dir_fd=fd,
        )
        assert context.output_path("a.txt") == out.resolve() / "a.txt"
        for bad in ("../x", "a/b", "", ".hidden", "a.", "x" * 129, 5):
            with pytest.raises(UnsafeJobOutputError, match="plain name"):
                context.output_path(bad)  # type: ignore[arg-type]
        handle = context.open_output("f.txt")
        os.close(handle)
        assert (out / "f.txt").exists()
        with pytest.raises(FileExistsError):
            context.open_output("f.txt")  # O_EXCL: never overwrites
        out.rename(tmp_path / "gone")
        out.symlink_to(victim, target_is_directory=True)
        with pytest.raises(UnsafeJobOutputError, match="no longer the directory"):
            context.check_output_dir()
        with pytest.raises(UnsafeJobOutputError):
            context.open_output("g.txt")
        assert list(victim.iterdir()) == []
        bare = JobContext("j", None, reporter, CancellationToken(tmp_path / "c"))
        bare.check_output_dir()  # no directory: nothing to check
        with pytest.raises(UnsafeJobOutputError, match="no output directory"):
            bare.output_path("a")
    finally:
        _os.close(fd)


def test_a_context_without_a_descriptor_still_refuses_links(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    reporter = ProgressReporter(tmp_path / "p.json", tmp_path / "l.txt")
    context = JobContext("j", out, reporter, CancellationToken(tmp_path / "c"))
    secret = tmp_path / "secret"
    secret.write_text("s")
    (out / "link").symlink_to(secret)
    with pytest.raises(OSError):  # noqa: PT011 - ELOOP from O_NOFOLLOW; the errno differs by OS
        context.open_output("link", os.O_WRONLY)
    assert secret.read_text() == "s"


# ----------------------------------------------------------------------------- the worker's check


def test_worker_refuses_a_link_planted_between_submit_and_start(
    tmp_path: Path, jobs_dir: Path, victim: Path, prepare: Prepare
) -> None:
    project = tmp_path / "project"
    create_project(project, "p")
    (project / "outputs" / "j1").symlink_to(victim, target_is_directory=True)
    paths = prepare(
        jobs_dir,
        "j1",
        parameters={**QUICK, "write_files": True},
        output_dir=project.resolve() / "outputs" / "j1",
        project_root=project.resolve(),
        area="outputs",
    )
    _child.run_job(str(jobs_dir), "j1")
    error = json.loads(paths.outcome.read_text())["error"]
    assert "symbolic link" in error["message"]
    assert list(victim.iterdir()) == []


def test_worker_refuses_a_free_directory_that_became_a_link(
    tmp_path: Path, jobs_dir: Path, victim: Path, prepare: Prepare
) -> None:
    out = tmp_path / "out"
    out.symlink_to(victim, target_is_directory=True)
    paths = prepare(jobs_dir, "j1", parameters={**QUICK, "write_files": True}, output_dir=out)
    _child.run_job(str(jobs_dir), "j1")
    error = json.loads(paths.outcome.read_text())["error"]
    assert error["code"] == "unsafe_job_output"
    assert list(victim.iterdir()) == []


def test_worker_refuses_a_directory_that_filled_up_since_submit(
    tmp_path: Path, jobs_dir: Path, prepare: Prepare
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "mine.txt").write_text("not yours")
    paths = prepare(
        jobs_dir, "j1", parameters={**QUICK, "write_files": True}, output_dir=out.resolve()
    )
    _child.run_job(str(jobs_dir), "j1")
    assert "not empty" in json.loads(paths.outcome.read_text())["error"]["message"]
    assert (out / "mine.txt").read_text() == "not yours"


def test_worker_refuses_a_project_directory_that_no_longer_matches_the_layout(
    tmp_path: Path, jobs_dir: Path, prepare: Prepare
) -> None:
    project = tmp_path / "project"
    create_project(project, "p")
    paths = prepare(
        jobs_dir,
        "j1",
        parameters=QUICK,
        output_dir=project.resolve() / "outputs" / "somewhere-else",
        project_root=project.resolve(),
        area="outputs",
    )
    _child.run_job(str(jobs_dir), "j1")
    assert (
        "does not match the project layout"
        in json.loads(paths.outcome.read_text())["error"]["message"]
    )


# ----------------------------------------------------------------------------- free directories


def test_free_output_dir_rules(
    runner: JobRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orss.errors import InvalidJobRequestError

    home = tmp_path / "home" / "me"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # the home directory on Windows
    nonempty = tmp_path / "full"
    nonempty.mkdir()
    (nonempty / "f").write_text("x")
    empty = tmp_path / "empty"
    empty.mkdir()
    afile = tmp_path / "afile"
    afile.write_text("x")
    refused = {
        "/": "file system root",
        str(home): "home directory",
        str(home.parent): "home directory or one of its parents",
        str(nonempty): "not empty",
        str(afile): "not a directory",
        str(runner.jobs_dir): "overlaps the jobs directory",
        str(runner.jobs_dir / "sub"): "overlaps the jobs directory",
    }
    for path, why in refused.items():
        with pytest.raises(UnsafeJobOutputError, match=why):
            runner.submit("test.sleep_count", QUICK, output_dir=path)
    nested = JobRunner(tmp_path / "x" / "jobs", registry=runner._registry)
    with pytest.raises(UnsafeJobOutputError, match="overlaps the jobs directory"):
        nested.submit("test.sleep_count", QUICK, output_dir=tmp_path / "x")  # a parent of it
    with pytest.raises(InvalidJobRequestError, match="output_dir must be a path"):
        runner.submit("test.sleep_count", QUICK, output_dir=3)  # type: ignore[arg-type]
    with pytest.raises(InvalidJobRequestError, match="non-empty path"):
        runner.submit("test.sleep_count", QUICK, output_dir="")
    assert list(runner.jobs_dir.glob("job-*")) == []
    # an empty or missing directory below the home directory is fine
    ok = runner.submit("test.sleep_count", {**QUICK, "write_files": True}, output_dir=empty)
    new = runner.submit("test.sleep_count", {**QUICK, "write_files": True}, output_dir=home / "new")
    assert runner.wait(ok.job_id, 60).status.state == "succeeded"
    assert runner.wait(new.job_id, 60).status.state == "succeeded"
    assert (home / "new" / "step_00001.txt").is_file()


def test_free_directory_is_stored_as_its_real_path(runner: JobRunner, tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    job = runner.submit("test.sleep_count", QUICK, output_dir=link)
    assert runner.inspect(job.job_id).output_dir == str(real.resolve())
    runner.wait(job.job_id, 60)


def test_safedir_helpers(tmp_path: Path, victim: Path) -> None:
    out = tmp_path / "a" / "b"
    fd = open_chain(out.resolve() if out.exists() else tmp_path.resolve() / "a" / "b", create=True)
    try:
        assert (tmp_path / "a" / "b").is_dir()
        assert same_directory(tmp_path.resolve() / "a" / "b", fd)
        assert not same_directory(tmp_path.resolve() / "a", fd)
        assert not same_directory(tmp_path.resolve() / "missing", fd)
        write_file_atomic_in(fd, "x.json", "1")
        write_file_atomic_in(fd, "x.json", "2")
        assert (tmp_path / "a" / "b" / "x.json").read_text() == "2"
    finally:
        _os.close(fd)
    with pytest.raises(FileNotFoundError):
        open_chain(tmp_path.resolve() / "nope")
    with pytest.raises(UnsafeJobOutputError, match="must be absolute"):
        open_chain(Path("relative"))
    (tmp_path / "ln").symlink_to(victim, target_is_directory=True)
    with pytest.raises(UnsafeJobOutputError, match="symbolic link"):
        open_chain(tmp_path.resolve() / "ln")
    (tmp_path / "afile").write_text("x")
    with pytest.raises(UnsafeJobOutputError, match="not a directory"):
        open_chain(tmp_path.resolve() / "afile")
    assert check_free_output_dir(tmp_path / "new", tmp_path / "jobs", check_empty=True) == (
        tmp_path.resolve() / "new"
    )
