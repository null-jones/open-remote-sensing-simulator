"""Renaming, sizing and deleting a project (WP-2.18c): distinct names, running jobs stopped,
links never followed, and no job records left behind."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from orss.errors import (
    InvalidProjectError,
    ProjectBusyError,
    ProjectNotEmptyError,
    ProjectNotFoundError,
)
from orss.services.jobs import JobRunner, OperationRegistry, delete_project
from orss.services.jobs.runner import _jobs_of
from orss.services.projects import Workspace

QUICK = {"steps": 1, "step_interval_s": 0}
LONG = {"steps": 100_000, "step_interval_s": 0.05}


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    ws = Workspace(tmp_path / "ws", create=True)
    ws.create("site", "Car park")
    return ws


@pytest.fixture
def ws_runner(workspace: Workspace, make_runner: Callable[..., JobRunner]) -> JobRunner:
    registry = OperationRegistry.with_builtins()
    return make_runner(workspace=workspace, registry=registry, default_cancel_grace_s=30.0)


def test_a_name_in_use_gets_a_number_when_asked(workspace: Workspace) -> None:
    second = workspace.create("b", "car park ", distinct=True)
    third = workspace.create("c", "Car park", distinct=True)
    assert [second.name, third.name] == ["car park 2", "Car park 3"]
    assert workspace.create("d", "Car park").name == "Car park"  # not asked


def test_renaming_keeps_the_folder_and_numbers_a_taken_name(workspace: Workspace) -> None:
    workspace.create("other", "Harbour")
    renamed = workspace.rename("site", "Harbour")
    assert (renamed.slug, renamed.name) == ("site", "Harbour 2")
    assert workspace.open("site").name == "Harbour 2"
    assert workspace.rename("site", "Harbour 2").name == "Harbour 2"  # its own name is free
    with pytest.raises(InvalidProjectError, match="name"):
        workspace.rename("site", "two\nlines")


def test_the_footprint_counts_the_files_and_never_follows_a_link(
    workspace: Workspace, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "large.bin").write_bytes(b"x" * 1_000_000)
    root = workspace.path("site")
    before = workspace.footprint("site")
    (root / "outputs" / "run-1").mkdir()
    (root / "outputs" / "run-1" / "cube.bin").write_bytes(b"y" * 1234)
    (root / "outputs" / "run-1" / "escape").symlink_to(outside, target_is_directory=True)
    (root / "outputs" / "exports").mkdir()
    found = workspace.footprint("site")
    assert found.outputs == 1  # the exports are no result of their own
    assert found.files == before.files + 2  # the file and the link itself
    added = found.bytes - before.bytes
    assert 1234 <= added < 1234 + 1000  # the link's own size, not what it points to

    delete_project(
        workspace, JobRunner.for_workspace(workspace), "site", force=True, stop_jobs=True
    )
    assert not root.exists()
    assert (outside / "large.bin").stat().st_size == 1_000_000


def test_a_busy_project_is_deleted_only_when_its_jobs_may_be_stopped(
    workspace: Workspace,
    ws_runner: JobRunner,
    wait_for_step: Callable[[JobRunner, str, int], Any],
) -> None:
    done = ws_runner.submit("test.sleep_count", QUICK, project="site")
    ws_runner.wait(done.job_id, 60)
    running = ws_runner.submit("test.sleep_count", LONG, project="site")
    wait_for_step(ws_runner, running.job_id, 1)
    with pytest.raises(ProjectBusyError):
        delete_project(workspace, ws_runner, "site", force=True)
    workspace.create("full", "Full")
    (workspace.path("full") / "outputs" / "x").mkdir()
    with pytest.raises(ProjectNotEmptyError):
        delete_project(workspace, ws_runner, "full", stop_jobs=True)

    delete_project(workspace, ws_runner, "site", force=True, stop_jobs=True)

    workspace.create("site", "Car park")  # the same folder again
    assert ws_runner.list_jobs(project="site").jobs == ()


def test_a_refused_delete_stops_no_job(
    workspace: Workspace,
    ws_runner: JobRunner,
    wait_for_step: Callable[[JobRunner, str, int], Any],
) -> None:
    running = ws_runner.submit("test.sleep_count", LONG, project="site")
    wait_for_step(ws_runner, running.job_id, 1)
    (workspace.path("site") / "outputs" / "x").mkdir()
    with pytest.raises(ProjectNotEmptyError):
        delete_project(workspace, ws_runner, "site", stop_jobs=True)
    assert ws_runner.status(running.job_id).state == "running"
    ws_runner.cancel(running.job_id)


def test_queued_jobs_are_stopped_too(
    workspace: Workspace,
    make_runner: Callable[..., JobRunner],
    wait_for_step: Callable[[JobRunner, str, int], Any],
) -> None:
    registry = OperationRegistry.with_builtins()
    runner = make_runner(workspace=workspace, registry=registry, max_concurrent=1)
    running = runner.submit("test.sleep_count", LONG, project="site")
    wait_for_step(runner, running.job_id, 1)
    queued = runner.submit("test.sleep_count", LONG, project="site")
    assert runner.status(queued.job_id).state == "queued"
    delete_project(workspace, runner, "site", force=True, stop_jobs=True)
    assert not (workspace.root / "site").exists()


def test_an_unknown_project_or_a_wrong_flag_stops_nothing(
    workspace: Workspace,
    ws_runner: JobRunner,
    wait_for_step: Callable[[JobRunner, str, int], Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped: list[str] = []
    monkeypatch.setattr("orss.services.jobs.runner._stop_jobs", lambda _, s: stopped.append(s))
    with pytest.raises(ProjectNotFoundError):
        delete_project(workspace, ws_runner, "nowhere", force=True, stop_jobs=True)
    with pytest.raises(InvalidProjectError, match="stop_jobs"):
        delete_project(workspace, ws_runner, "site", force=True, stop_jobs="false")  # type: ignore[arg-type]
    assert stopped == []
    assert workspace.open("site").name == "Car park"


def test_more_jobs_than_one_page_are_all_found(
    workspace: Workspace, ws_runner: JobRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = {None: (["a"] * 200, "next"), "next": (["b"], None)}

    def listed(**query: Any) -> Any:
        ids, cursor = pages[query["cursor"]]
        return SimpleNamespace(jobs=[SimpleNamespace(job_id=i) for i in ids], next_cursor=cursor)

    monkeypatch.setattr(ws_runner, "list_jobs", listed)
    assert _jobs_of(ws_runner, "site") == ["a"] * 200 + ["b"]


def test_a_damaged_neighbour_does_not_stop_a_rename(workspace: Workspace) -> None:
    workspace.create("broken", "Harbour")
    (workspace.root / "broken" / "project.yaml").write_text(": : :")
    assert workspace.rename("site", "Harbour").name == "Harbour"
