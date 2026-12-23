"""WP-2.3c: what is wrong with the configured material spectra, said before a run."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from tests.services.run.conftest import plate_scene

from orss.materials.starter import load_starter_definition
from orss.scene.spec.models import ClassSpectrum, SceneSpec
from orss.services.geometry.report import RunCheck
from orss.services.geometry.run import materials_needed_problem
from orss.services.jobs import OperationRegistry
from orss.services.run.job import register_run_operation
from orss.services.run.plan import materials_problem


@pytest.fixture(autouse=True)
def nothing_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR"):
        monkeypatch.delenv(name, raising=False)


def test_nothing_is_set() -> None:
    assert str(materials_problem()).startswith("no material spectra are set up (`orss data get")


def test_a_saved_pack_must_be_a_readable_pack_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(tmp_path / "gone.parquet"))
    assert "cannot be read" in str(materials_problem())
    (tmp_path / "gone.parquet").write_text("not a pack")
    assert materials_problem() == "ORSS_MATERIAL_PACK does not name a pack file"
    (tmp_path / "gone.parquet").write_bytes(b"PAR1....")
    assert materials_problem() is None


def test_a_release_folder_must_hold_the_files_the_pack_is_built_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", str(tmp_path / "gone"))
    assert materials_problem() == "the folder ORSS_OPENSPECLIB_DIR names does not exist"
    monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", str(tmp_path))
    said = str(materials_problem())
    names = load_starter_definition().collections
    assert all(f"{name}.parquet" in said for name in names)
    assert str(tmp_path) not in said
    for name in names:
        (tmp_path / f"{name}.parquet").touch()
    assert materials_problem() is None


def test_the_surroundings_alone_can_ask_for_a_pack() -> None:
    """A scene of plain numbers needs spectra once its surroundings name a class."""
    scene = SceneSpec.model_validate(plate_scene())
    plain = SimpleNamespace(
        bundle=SimpleNamespace(run=SimpleNamespace(surroundings=None), expanded_scene=scene)
    )
    assert materials_needed_problem(cast(RunCheck, plain)) is None
    around = SimpleNamespace(
        reflectance=ClassSpectrum.model_validate({"type": "class", "class": "vegetation.grass"})
    )
    plain.bundle.run.surroundings = around
    assert str(materials_needed_problem(cast(RunCheck, plain))).startswith("no material spectra")


def test_only_the_simulation_needs_a_run() -> None:
    registry = OperationRegistry.with_builtins()
    register_run_operation(registry)
    needs = {info.name: info.needs_run for info in registry.infos()}
    assert needs.pop("render.run") is True
    assert needs
    assert not any(needs.values())
