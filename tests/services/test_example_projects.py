"""An untouched example project is opened again instead of making another (WP-2.18c)."""

import shutil
from pathlib import Path

import pytest

from orss.services import save_document
from orss.services.car_park_example import save_car_park_example
from orss.services.catalog import get_example
from orss.services.example_projects import example_projects, unused_example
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
    for made in (workspace.path("a") / "outputs").iterdir():
        shutil.rmtree(made)  # only the record of the job says so
    assert unused_example(workspace, runner, "car-park") is None


def as_the_studio_makes_it(workspace: Workspace, slug: str, name: str = "Flat site") -> None:
    """The flat site, from the service's own definition."""
    (example,) = [e for e in example_projects() if e.key == "flat-site"]
    workspace.create(slug, name)
    for document in example.documents:
        save_document(
            workspace.path(slug),
            document.kind,
            document.name,
            get_example(document.kind, document.name).text,
            author="studio",
            message=example.message,
        )


def test_the_flat_site_made_from_its_definition_is_reopened(
    workspace: Workspace, runner: JobRunner
) -> None:
    as_the_studio_makes_it(workspace, "a")
    assert unused_example(workspace, runner, "flat-site") == "a"
    flat = example_projects()[1]
    assert ("run", flat.run) in {(d.kind, d.name) for d in flat.documents}


def test_an_example_someone_else_wrote_to_is_not_reopened(
    workspace: Workspace, runner: JobRunner
) -> None:
    workspace.create("a", "Car park")
    save_car_park_example(workspace.path("a"), author="agent")
    assert unused_example(workspace, runner, "car-park") is None


def test_the_newest_unused_example_is_the_one_reopened(
    workspace: Workspace, runner: JobRunner
) -> None:
    for slug in ("b", "c", "a"):
        as_the_studio_makes_it(workspace, slug, workspace.distinct_name("Flat site"))
    assert unused_example(workspace, runner, "flat-site") == "a"
