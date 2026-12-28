"""Renaming, sizing and deleting a project (WP-2.18c): distinct names, running jobs stopped,
links never followed, and no job records left behind."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orss.errors import InvalidProjectError, ProjectBusyError, ProjectNotEmptyError
from orss.services.jobs import JobRunner, OperationRegistry, delete_project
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
    found = workspace.footprint("site")
    assert found.outputs == 1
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
