"""The car park example: with real models where the server has a library, without where not."""

from pathlib import Path

import pytest
import yaml
from tests.scene.recipes.fake_library import make_library

from orss.errors import InvalidJobRequestError, RevisionConflictError
from orss.services.car_park_example import save_car_park_example
from orss.services.geometry.report import run_report
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import create_project, get_document
from orss.services.run.job import register_run_operation

ASSETS = "ORSS_ASSET_LIBRARY"


def _made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, library: str | None):
    if library is None:
        monkeypatch.delenv(ASSETS, raising=False)
    else:
        monkeypatch.setenv(ASSETS, library)
    root = tmp_path / "project"
    create_project(root, "Example")
    return root, save_car_park_example(root, author="test")


def _objects(root: Path) -> dict:
    return yaml.safe_load(get_document(root, "scene", "car_park").text)["objects"]


@pytest.mark.parametrize("library", [None, "/nowhere/at/all"])
def test_without_a_library_there_are_fewer_box_cars_and_no_ball_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, library: str | None
) -> None:
    root, written = _made(tmp_path, monkeypatch, library)
    assert (written.run, written.vehicle_models) == ("car_park", False)
    objects = _objects(root)
    assert sum(name.startswith("car_") for name in objects) == round(0.35 * 60)
    assert not any(o["geometry"]["type"] == "sphere" for o in objects.values())
    assert any(name.startswith("island_") for name in objects)  # the beds stay
    assert run_report(root, "car_park").simple_shapes
    run = yaml.safe_load(get_document(root, "run", "car_park").text)
    assert run["acquisition"]["sensor_altitude_m"] == 90


def test_with_a_library_the_cars_are_its_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, written = _made(tmp_path, monkeypatch, str(make_library(tmp_path / "library")))
    assert written.vehicle_models
    objects = _objects(root)
    cars = [o for name, o in objects.items() if name.startswith("car_")]
    assert len(cars) == round(0.7 * 60)
    assert all(o["geometry"]["type"] == "mesh" for o in cars)
    assert list((root / "documents" / "scenes" / "assets").rglob("*.glb"))
    assert not run_report(root, "car_park").simple_shapes


def test_a_project_that_has_the_example_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _made(tmp_path, monkeypatch, None)
    with pytest.raises(RevisionConflictError):
        save_car_park_example(root, author="test")


def test_the_estimate_of_a_named_run_is_that_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _made(tmp_path, monkeypatch, None)
    registry = OperationRegistry()
    register_run_operation(registry)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    preview = {"preview": True}
    unnamed = runner.estimate("render.run", preview)
    named = runner.estimate("render.run", preview, project_root=root, run_name="car_park")
    assert unnamed is not None
    assert named is not None
    assert "order of magnitude" in unnamed.basis
    assert "320 x 240 pixels" in named.basis
    with pytest.raises(InvalidJobRequestError, match="cannot pin run"):
        runner.estimate("render.run", preview, project_root=root, run_name="none")
