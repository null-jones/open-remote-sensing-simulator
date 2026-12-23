"""The car park example: with real models where the server has a library, without where not."""

import os
import shutil
from pathlib import Path

import pytest
import yaml
from tests.scene.recipes.fake_library import make_library

from orss.errors import InvalidJobRequestError, RevisionConflictError, SpecValidationError
from orss.scene.recipes._place import shapes_note
from orss.services.car_park_example import SENSOR, save_car_park_example
from orss.services.catalog import get_example
from orss.services.geometry import check_project_run, check_run_file
from orss.services.geometry.report import run_report
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import create_project, get_document, list_documents, save_document
from orss.services.run.job import register_run_operation
from orss.services.run.notes import sun_override_warning
from orss.services.run.plan import open_materials, plan_run
from orss.services.specs.crosscheck import load_run_bundle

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


#: what the Studio offers: the two shipped sensor documents and two presets
SENSORS: dict[str, dict[str, str]] = {
    "drone": {"path": f"sensors/{SENSOR}.yaml"},
    "spectrometer": {"path": "sensors/airborne_spectrometer.yaml"},
    "sentinel2a": {"preset": "sentinel2a_msi"},
    "landsat8": {"preset": "landsat8_oli"},
}
#: the library of the machine, if it names one: then its materials are checked, not stand-ins
REAL_LIBRARY = os.environ.get(ASSETS)


@pytest.mark.external
@pytest.mark.skipif(
    not os.environ.get("ORSS_OPENSPECLIB_DIR"), reason="ORSS_OPENSPECLIB_DIR is not set"
)
def test_every_sensor_the_studio_offers_can_look_at_the_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _made(tmp_path, monkeypatch, REAL_LIBRARY)
    documents = root / "documents"
    spectrometer = get_example("sensor", "airborne_spectrometer").text
    (documents / "sensors" / "airborne_spectrometer.yaml").write_text(spectrometer)
    pack = open_materials(None)
    failed = []
    for name, sensor in SENSORS.items():
        run = yaml.safe_load(get_document(root, "run", "car_park").text)
        run["sensor"] = sensor
        if name != "drone":
            del run["acquisition"]["sensor_altitude_m"]  # the drone's height, not theirs
        file = documents / "probe.yaml"
        file.write_text(yaml.safe_dump(run))
        check_run_file(file)
        try:
            plan_run(load_run_bundle(file), documents, pack=pack, preview=True)
        except SpecValidationError as error:
            failed.append(f"{name}: {error}")
    assert not failed, "\n".join(failed)


def test_the_examples_sun_is_up_and_is_the_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _made(tmp_path, monkeypatch, None)
    bundle = check_project_run(root, "car_park").bundle
    sun = bundle.scene.sun
    # London at 10:30 UTC on 21 June: within a few degrees of 30 from the vertical
    assert sun.type == "angles"
    assert 25.0 < sun.solar_zenith_deg < 40.0
    assert sun_override_warning(bundle) is None


@pytest.mark.parametrize("plants", [False, True])
def test_the_note_on_shapes_names_trees_only_where_there_are_some(plants: bool) -> None:
    note = shapes_note(None, plants=plants)
    assert ("there are no trees" in note) is not plants
    assert ("trees are simple shapes" in note) is plants


def test_a_damaged_library_gives_the_simple_car_park_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = make_library(tmp_path / "library")
    for mesh in library.rglob("*.glb"):
        mesh.write_bytes(b"damaged")
    root, written = _made(tmp_path, monkeypatch, str(library))
    assert not written.vehicle_models
    assert sum(name.startswith("car_") for name in _objects(root)) == round(0.35 * 60)
    for kind, name in (("sensor", SENSOR), ("scene", "car_park"), ("run", "car_park")):
        assert get_document(root, kind, name).text


def test_a_library_without_vehicles_gives_as_few_simple_cars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = make_library(tmp_path / "library")
    shutil.rmtree(library / "vehicles")
    root, written = _made(tmp_path, monkeypatch, str(library))
    assert not written.vehicle_models
    assert sum(name.startswith("car_") for name in _objects(root)) == round(0.35 * 60)
    assert run_report(root, "car_park").simple_shapes


def test_no_example_scene_has_a_table_that_stops_short_of_the_reflective_range(
    repo_root: Path,
) -> None:
    """A table that stops short would be held at its end value by every run that reads past it."""
    short = []
    for file in sorted((repo_root / "examples" / "scenes").glob("*.yaml")):
        materials = yaml.safe_load(file.read_text()).get("materials", {})
        for name, material in materials.items():
            source = material.get("reflectance")
            if isinstance(source, dict) and source.get("type") == "tabulated":
                wavelength = source["wavelength_nm"]
                if wavelength[0] > 400 or wavelength[-1] < 2500:
                    short.append(f"{file.name}: {name}")
    assert not short


def test_the_scene_alone_leaves_the_sensor_and_run_of_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ASSETS, raising=False)
    root = tmp_path / "project"
    create_project(root, "Example")
    save_document(root, "sensor", SENSOR, get_example("sensor", SENSOR).text, author="test")

    save_car_park_example(root, author="test", scene_only=True)

    assert _objects(root)
    found = {(d.kind, d.name) for d in list_documents(root).documents}
    assert found == {("sensor", SENSOR), ("scene", "car_park")}
