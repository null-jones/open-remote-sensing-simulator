"""An untouched example project is opened again instead of making another (WP-2.18c)."""

from pathlib import Path

import pytest

from orss.services import save_document
from orss.services.car_park_example import save_car_park_example
from orss.services.example_projects import unused_example
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import Workspace


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path / "ws", create=True)


@pytest.fixture
def runner(workspace: Workspace) -> JobRunner:
    return JobRunner.for_workspace(workspace, registry=OperationRegistry.with_builtins())


def car_park(workspace: Workspace, slug: str, name: str = "Car park") -> None:
    workspace.create(slug, name)
    save_car_park_example(workspace.path(slug), author="studio")


def test_only_an_untouched_example_is_reopened(workspace: Workspace, runner: JobRunner) -> None:
    assert unused_example(workspace, runner, "car-park") is None
    car_park(workspace, "a")
    assert unused_example(workspace, runner, "car-park") == "a"
    assert unused_example(workspace, runner, "flat-site") is None
    with pytest.raises(ValueError, match="car-park"):
        unused_example(workspace, runner, "castle")  # type: ignore[arg-type]

    # an image was written
    (workspace.path("a") / "outputs" / "job-1").mkdir()
    assert unused_example(workspace, runner, "car-park") is None


def test_a_renamed_or_edited_example_is_not_reopened(
    workspace: Workspace, runner: JobRunner
) -> None:
    car_park(workspace, "a")
    workspace.rename("a", "Mine")
    assert unused_example(workspace, runner, "car-park") is None

    car_park(workspace, "b", "Car park 2")
    assert unused_example(workspace, runner, "car-park") == "b"
    root = workspace.path("b")
    from orss.services import get_document

    sensor = get_document(root, "sensor", "uav_multispectral")
    save_document(
        root,
        "sensor",
        "uav_multispectral",
        sensor.text + "\n# changed\n",
        author="studio",
        message="From Set up",
        base_revision=sensor.revision.number,
    )
    assert unused_example(workspace, runner, "car-park") is None


def test_an_example_with_a_job_is_not_reopened(workspace: Workspace, runner: JobRunner) -> None:
    car_park(workspace, "a")
    job = runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0}, project="a")
    runner.wait(job.job_id, 60)
    assert unused_example(workspace, runner, "car-park") is None
