"""WP-2.17f: small stumbling blocks a new user met."""

# ruff: noqa: F811 - the fixtures of test_models are imported, then named as parameters

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.services.dataserver import Script
from tests.services.test_find_data import (  # noqa: F401 - fixtures
    _checkout,
    _no_look,
    _release,
    _sun_file,
    _table,
)
from tests.services.test_models import (  # noqa: F401 - fixtures
    _fetch,
    cache,
    index,
    published,
    release,
    server,
)
from typer.testing import CliRunner

from orss.api import studio as launcher
from orss.cli.main import build_app
from orss.scene.recipes.assets import AssetLibrary
from orss.services import catalog
from orss.services.find_data import use_found_data

SENSOR = Path(__file__).parents[2] / "examples" / "sensors" / "aerial_rgbn.yaml"
RUN = (
    "kind: run\nschema_version: 0\nscene: {path: scene.yaml}\n"
    "sensor: {path: sensor.yaml}\natmosphere: {preset: midlatitude_summer_clear}\n"
    "seed: 1\n"
)


def hand_written(folder: Path, library: AssetLibrary, description: str = "My own.") -> Path:
    """A scene nobody's recipe wrote, naming one published model that is not beside it."""
    mesh = library.assets["bench_park"].mesh_path("L0")
    scene = folder / "scene.yaml"
    scene.write_text(
        "kind: scene\nschema_version: 0\n"
        f"metadata: {{name: Mine, description: '{description}'}}\n"
        "sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 150}\n"
        "ground: {material: flat, semantic_class: ground}\n"
        "materials: {flat: {reflectance: 0.3}}\n"
        f"objects:\n  bench:\n    geometry: {{type: mesh, path: {mesh}}}\n"
        "    material: flat\n    semantic_class: furniture\n    instance_id: 1\n"
    )
    (folder / "run.yaml").write_text(RUN)
    shutil.copy(SENSOR, folder / "sensor.yaml")
    return scene


def orss(*arguments: str, code: int = 0) -> str:
    result = CliRunner().invoke(build_app(), list(arguments))
    assert result.exit_code == code, result.output
    return result.output


def test_wp217f_check_says_fetched_models_are_only_not_beside_the_scene(
    published: AssetLibrary, server: Script, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point 1: nothing is left to download; the one step is copying the files beside."""
    hand_written(tmp_path, published)
    _fetch(server, {"bench_park": False})
    monkeypatch.chdir(tmp_path)
    said = orss("check", "run.yaml", code=1)
    assert "0.0 MB" not in said
    assert "to download)" not in said
    assert "fetched but not beside the scene" in said
    assert (
        "`orss data get models --scene scene.yaml` copies them beside it; "
        "nothing is downloaded" in said
    )
    assert "ORSS_PUBLISHED_MODELS" not in said
    # and the step it names does cure it
    orss("data", "get", "models", "--scene", "scene.yaml")
    orss("check", "run.yaml")


@pytest.mark.parametrize(
    ("description", "rewritable"),
    [("My own.", False), ("Written by the lawn recipe; edit freely.", True)],
)
def test_wp217f_only_a_written_scene_is_told_to_be_written_again(
    published: AssetLibrary,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    description: str,
    rewritable: bool,
) -> None:
    """Point 2."""
    hand_written(tmp_path, published, description)
    monkeypatch.chdir(tmp_path)
    said = orss("check", "run.yaml", code=1)
    assert "MB to download" in said
    assert "`orss data get models --scene scene.yaml` gets them" in said
    assert ("write the scene" in said) is rewritable
    assert ("ORSS_PUBLISHED_MODELS=off" in said) is rewritable


def _said(environ: dict[str, str], package: Path) -> list[str]:
    said: list[str] = []
    thread = use_found_data(said.append, environ, package, brief=True)
    if thread is not None:
        thread.join(60)
    return said


def test_wp217f_the_studio_says_one_line_about_data_at_most(tmp_path: Path) -> None:
    """Point 5: all that is missing in one line, and nothing when all is there."""
    package = _checkout(tmp_path / "checkout")
    root = tmp_path / "checkout"
    (line,) = _said({}, package)
    assert "material spectra, measured sun, gas table" in line
    assert "`orss data list`" in line
    assert "\n" not in line
    assert _said({"ORSS_SOLAR_SPECTRUM": "", "ORSS_GAS_TABLE": ""}, package) != []  # spectra
    _release(root, "v0.3.0")
    _sun_file(root)
    _table(root)
    assert _said({}, package) == []


def test_wp217f_a_table_that_cannot_be_used_is_said_in_the_one_line(tmp_path: Path) -> None:
    """Point 5: what only shows on opening the file is in the same line."""
    package = _checkout(tmp_path / "checkout")
    _release(tmp_path / "checkout", "v0.3.0")
    _sun_file(tmp_path / "checkout")
    table = tmp_path / "checkout" / "data" / "hitran" / "gas_table.npz"
    table.parent.mkdir(parents=True)
    table.write_bytes(b"not a table")
    (line,) = _said({}, package)
    assert line == "Not usable: gas table (`orss doctor` says why)."


def test_wp217f_orss_studio_asks_for_the_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point 5: the launcher behind ``orss studio``."""
    asked: list[object] = []

    class Stop(Exception):
        pass

    def look(_: object, **options: object) -> None:
        asked.append(options)
        raise Stop

    monkeypatch.setattr(launcher, "use_found_data", look)
    monkeypatch.setattr(launcher, "register_user_operations", lambda: None)
    sock = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 1))
    with pytest.raises(Stop):
        launcher._serve(
            SimpleNamespace(),  # type: ignore[arg-type]
            tmp_path,
            sock,  # type: ignore[arg-type]
            studio_dir=None,
            test_operations=False,
            browse=False,
            log=None,
            say=lambda line: None,
        )
    assert asked == [{"brief": True}]


def test_wp217f_the_scene_with_boxes_for_cars_is_no_example() -> None:
    """Point 6: it ships and loads by name, for the smoke test, and is offered nowhere."""
    listed = [(e.kind, e.name) for e in catalog.list_examples()]
    assert ("run", "car_park") in listed
    assert ("run", "car_park_demo") not in listed
    assert ("scene", "car_park_demo") not in listed
    for kind in ("run", "scene"):
        assert "boxes" in catalog.get_example(kind, "car_park_demo").text.split("\nkind:")[0]
        assert "cars as boxes" in catalog.get_example(kind, "car_park_demo").text
