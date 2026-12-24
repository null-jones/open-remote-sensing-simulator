"""WP-2.17f: small stumbling blocks a new user met."""

# ruff: noqa: F811 - the fixtures of test_models are imported, then named as parameters

import shutil
import socket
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
from orss.services.projects import Workspace, create_project, save_document
from orss.services.recipes import recipe_document
from orss.services.run import plan as run_plan
from orss.services.specs.documents import check_text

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

    class StopError(Exception):
        pass

    def look(_: object, **options: object) -> None:
        asked.append(options)
        raise StopError

    monkeypatch.setattr(launcher, "use_found_data", look)
    monkeypatch.setattr(launcher, "register_user_operations", lambda: None)
    sock = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 1))
    with pytest.raises(StopError):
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


LAWN = (
    "kind: scene\nschema_version: 0\nmetadata: {name: s}\n"
    "sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 150}\n"
    "ground: {material: flat, semantic_class: ground}\n"
    "materials: {flat: {reflectance: {type: library, spectrum_ids: ['%s']}}}\n"
)


@pytest.mark.parametrize(
    ("spectrum", "warned"), [("lib:held", []), ("lib:absent", ["not in the material pack"])]
)
def test_wp217f_saving_over_a_server_with_a_pack_settles_the_spectrum_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spectrum: str, warned: list[str]
) -> None:
    """Point 7: the server has the pack, so it does not say the ids cannot be checked."""
    Workspace(tmp_path / "ws", create=True)
    root = tmp_path / "ws" / "p"
    create_project(root, "p")
    pack = SimpleNamespace(ids=("lib:held",), classes=())
    monkeypatch.setattr(run_plan, "pack_to_hand", lambda: pack)
    saved = save_document(root, "scene", "s", LAWN % spectrum, author="t")
    assert saved.valid, saved.issues
    said = [w.message for w in saved.warnings if w.code == "unverified_reference"]
    assert not any("cannot be checked" in m for m in said)
    assert [m[:24] for m in said] == [w[:24] for w in warned]
    run = (
        "kind: run\nschema_version: 0\nscene: {path: scenes/s.yaml}\n"
        "sensor: {preset: sentinel2a_msi}\n"
        "atmosphere: {preset: midlatitude_summer_clear}\nseed: 1\n"
    )
    saved = save_document(root, "run", "r", run, author="t")
    assert saved.valid, saved.issues
    assert not any("cannot be checked" in w.message for w in saved.warnings)


def test_wp217f_a_recipe_s_roofs_do_not_warn_of_streaks(published: AssetLibrary) -> None:
    """Point 8: the warning is for those who chose a layered material for a steep shape."""
    scene = (
        "kind: scene\nschema_version: 0\nmetadata: {name: s}\n"
        "sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 150}\n"
        "ground: {material: flat, semantic_class: ground}\n"
        "materials:\n  flat: {reflectance: 0.3}\n"
        "  %(name)s:\n    type: layered\n    base: {material: flat}\n"
        "    layers: []\n"
        "objects:\n  house:\n"
        "    geometry: {type: mesh, path: meshes/house.obj}\n"
        "    slots: {roof: %(name)s}\n    semantic_class: building\n    instance_id: 1\n"
    )
    for name, warned in (("membrane_roof_surface", False), ("my_paint", True)):
        result = check_text(scene % {"name": name}, kind="scene")
        assert result.spec is not None, result.issues
        assert any("streaks" in i.message for i in result.issues) is warned
    for seed in (3, 4, 5):  # seeds with a building model of the test library
        built = recipe_document("car_park", {"seed": seed}, published)
        assert not [i for i in built.issues if "streaks" in i.message]


def test_wp217f_serve_on_a_taken_port_says_so(tmp_path: Path) -> None:
    """Point 9."""
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        said = orss("serve", "--workspace", str(tmp_path / "ws"), "--port", str(port), code=2)
    assert f"port {port} on 127.0.0.1 is already in use" in said
    assert "--port" in said
    assert "Errno" not in said


def test_wp217f_the_air_line_is_short_unless_asked(tmp_path: Path) -> None:
    """Point 10."""
    example = str(SENSOR.parents[1] / "vehicles_uav.run.yaml")
    (short,) = [x for x in orss("check", example).splitlines() if x.startswith("  air:")]
    assert len(short) < 130, short
    (long,) = [x for x in orss("check", "-v", example).splitlines() if x.startswith("  air:")]
    assert "sets the surface pressure" in long
    assert "sets the surface pressure" not in short


@pytest.mark.parametrize("fails", [False, True])
def test_wp217f_check_with_a_pack_does_not_say_there_is_none(
    published: AssetLibrary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """Point 7, on the command line: with and without another problem in the way."""
    scene = hand_written(tmp_path, published)
    text = scene.read_text().replace(
        "{reflectance: 0.3}", "{reflectance: {type: library, spectrum_ids: ['lib:held']}}"
    )
    if not fails:
        text = text[: text.index("objects:")]
    scene.write_text(text)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(tmp_path / "pack"))
    pack = SimpleNamespace(ids=("lib:held",), classes=(), absent_files=())
    monkeypatch.setattr(run_plan, "pack_to_hand", lambda: pack)
    monkeypatch.setattr(run_plan, "open_materials", lambda *_, **__: pack)
    monkeypatch.setattr(run_plan, "spectra_issues", lambda *_, **__: ())
    said = orss("check", "run.yaml", code=int(fails))
    assert "cannot be checked" not in said
    assert ("missing_models" in said) is fails
