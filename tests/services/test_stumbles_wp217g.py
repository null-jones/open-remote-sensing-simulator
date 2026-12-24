"""WP-2.17g: further stumbling blocks a new user met."""

# ruff: noqa: F811 - the fixtures of test_models are imported, then named as parameters

import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.services.test_models import (  # noqa: F401 - fixtures
    cache,
    index,
    published,
    release,
    server,
)
from tests.services.test_stumbles_wp217f import hand_written, orss

from orss import rust_core
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.spec.models import SceneSpec
from orss.services import find_data, recipes
from orss.services.find_data import data_in_brief, rust_component
from orss.services.material_classes import class_catalog, with_configured_pack
from orss.services.run import plan as run_plan
from orss.services.specs.documents import check_data
from orss.specs.codes import IssueCode

EXAMPLE = str(Path(__file__).parents[2] / "examples" / "vehicles_uav.run.yaml")


def test_wp217g_a_fetched_pack_is_not_said_to_be_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point 3: ``orss scene new`` looks the spectra up in the pack that was fetched."""
    fetched = find_data.Finding("ORSS_MATERIAL_PACK", tmp_path)
    findings = SimpleNamespace(pack=fetched)
    monkeypatch.setenv("ORSS_MATERIAL_PACK", "")  # so that what is set here is undone
    monkeypatch.delenv("ORSS_MATERIAL_PACK")
    monkeypatch.setattr(find_data, "find_data", lambda *_, **__: findings)
    pack = SimpleNamespace()
    monkeypatch.setattr(
        run_plan,
        "open_materials",
        lambda _: pack if os.environ.get("ORSS_MATERIAL_PACK") else None,
    )
    known = replace(class_catalog(), spectrum_ids=frozenset(recipes._starter_ids()))
    monkeypatch.setattr(recipes, "pack_catalog", lambda _: known)
    said = orss("scene", "new", "car-park", "--out", str(tmp_path / "a.yaml"), "--seed", "1")
    assert "without a material pack" not in said

    findings.pack = None  # nothing fetched: the sentence is right
    monkeypatch.delenv("ORSS_MATERIAL_PACK")
    said = orss("scene", "new", "car-park", "--out", str(tmp_path / "b.yaml"), "--seed", "1")
    assert "without a material pack" in said


@pytest.mark.parametrize("installed", [True, False])
def test_wp217g_only_a_checkout_is_told_of_the_rust_core_in_a_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    installed: bool,
) -> None:
    """Point 4."""
    if installed:
        package = tmp_path / "site-packages" / "orss" / "rust_core.py"
        monkeypatch.setattr(rust_core, "__file__", str(package))
    monkeypatch.setitem(sys.modules, "orss_core", None)
    monkeypatch.delenv("ORSS_CORE", raising=False)
    monkeypatch.setenv("ORSS_NOTICES", "off")  # said every time
    rust_core._load.cache_clear()
    rust_core._say_once.cache_clear()
    with caplog.at_level(logging.WARNING, logger="orss"):
        assert rust_core.module() is None
    detail = rust_component().detail
    rust_core._load.cache_clear()
    rust_core._say_once.cache_clear()
    assert bool(caplog.records) is not installed
    assert ("mise run" in detail) is not installed
    assert "install ORSS" not in detail
    assert "1.5 times as long" in detail


def test_wp217g_the_brief_line() -> None:
    """Point 5: what is missing, else what is used; never a folder."""
    used = [
        "Data: material pack /somewhere/packs (in the data folder) [ORSS_MATERIAL_PACK]",
        "Data: leaf pack /somewhere/leaves.parquet [ORSS_LEAF_PACK]",
        "Data: measured sun /somewhere/sun.nc [ORSS_SOLAR_SPECTRUM]",
        "Data: gas table /somewhere/gas.npz [ORSS_GAS_TABLE]",
    ]
    assert data_in_brief(used) == "Data: spectra, measured sun, gas table (--verbose shows where)"
    gone = "Data: no gas table (`orss data get gas-table` gets it) [ORSS_GAS_TABLE]"
    assert data_in_brief([*used[:3], gone]) == (
        "Data: no gas table (`orss data get`; --verbose says more)"
    )
    off = "Data: no gas table [ORSS_GAS_TABLE]"
    assert data_in_brief([off]) == "Data: no gas table (--verbose says more)"
    assert data_in_brief([]) is None


@pytest.mark.parametrize("command", [["check"], ["run", "--preview", "-o", "out"]])
def test_wp217g_run_and_check_say_one_short_line_about_data(
    published: AssetLibrary,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
) -> None:
    """Point 5: the folders only with ``--verbose``."""
    hand_written(tmp_path, published)  # a model is missing, so that neither goes on to render
    monkeypatch.chdir(tmp_path)
    table = tmp_path / "gas_table.npz"
    monkeypatch.setenv("ORSS_GAS_TABLE", "")
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(table))
    arguments = [command[0], "run.yaml", *command[1:]]
    (short,) = [x for x in orss(*arguments, code=1).splitlines() if x.startswith("Data:")]
    assert len(short) < 100, short
    assert str(tmp_path) not in short
    long = [x for x in orss(*arguments, "--verbose", code=1).splitlines() if x.startswith("Data:")]
    assert any(str(table) in line for line in long)


def test_wp217g_a_check_speaks_of_a_scene_and_of_no_cost(
    published: AssetLibrary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point 6."""
    hand_written(tmp_path, published, "Written by the lawn recipe; edit freely.")
    monkeypatch.chdir(tmp_path)
    said = orss("check", "run.yaml", code=1)
    assert "write the scene again" in said
    assert "dataset" not in said
    valid = orss("check", EXAMPLE)
    assert "cost estimate" not in valid
    assert "camera rays" not in valid


def test_wp217g_a_new_example_has_no_warnings_about_data_still_to_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new car park example opened with seven warnings that there is no material pack."""
    scene = recipes.recipe_document("car_park", {}, None).document
    scene["materials"]["extra"] = {
        "reflectance": {"type": "library", "spectrum_ids": ["lib:not-a-starter-one"]}
    }
    spec = SceneSpec.model_validate(scene)
    issues = check_data(scene, "scene", catalog=class_catalog()).issues
    assert len([i for i in issues if i.code is IssueCode.UNVERIFIED_REFERENCE]) > 1
    monkeypatch.setattr(run_plan, "pack_to_hand", lambda: None)

    monkeypatch.setenv("ORSS_MATERIAL_PACK", "a-pack-of-my-own")
    assert with_configured_pack(issues, spec) == list(issues)

    monkeypatch.delenv("ORSS_MATERIAL_PACK")
    (left,) = [
        i for i in with_configured_pack(issues, spec) if i.code is IssueCode.UNVERIFIED_REFERENCE
    ]
    assert "lib:not-a-starter-one" in left.message
