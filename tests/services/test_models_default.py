"""WP-2.14p: published models are on by default. Every way of meeting a recipe with nothing set
and an empty home folder writes its scene, says what is missing and how to get it, and a refusal
names the way without a network."""

# ruff: noqa: F811 - the fixtures of test_models are imported, then named as parameters

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from tests.example_models import needs_models
from tests.factory.fake_run import fake_render
from tests.factory.test_draws import dataset
from tests.services.dataserver import Script
from tests.services.test_models import (  # noqa: F401 - fixtures
    _catalogue,
    cache,
    index,
    published,
    release,
    server,
)
from tests.services.test_models_everywhere import _call, _mcp
from typer.testing import CliRunner

from mcp import Client
from orss.cli.main import build_app
from orss.scene.recipes.assets import AssetLibrary
from orss.services import datasets, models
from orss.services.geometry import check_run_file
from orss.services.geometry.run import missing_models_of
from orss.services.projects import Workspace, create_project
from orss.services.recipes import asset_library, recipe_document

REPO = Path(__file__).parents[2]
BBOX = "44.9993,-30.0012,45.0007,-29.9988"
SENSOR = REPO / "examples" / "sensors" / "aerial_rgbn.yaml"
LINE = re.compile(
    r"^note: (\d+ 3D models of this scene are|a 3D model of this scene is) not here "
    r"\(\d+\.\d MB to download\); `orss data get models --scene (\S+)` gets them$",
    re.MULTILINE,
)


@pytest.fixture
def fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Nothing set and an empty home folder, as on a computer that has just installed ORSS."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "local"))
    for name in ("ORSS_PUBLISHED_MODELS", "ORSS_ASSET_LIBRARY", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(SENSOR, work / "sensor.yaml")
    shutil.copy(REPO / "tests" / "fixtures" / "hamlet.osm", work / "area.osm")
    monkeypatch.chdir(work)
    return work


def orss(*arguments: str, code: int = 0) -> str:
    result = CliRunner().invoke(build_app(), list(arguments))
    assert result.exit_code == code, result.output
    assert "Traceback" not in result.output
    return result.output


@pytest.mark.parametrize(
    "arguments",
    [
        ("car-park",),
        ("lawn",),
        ("container-terminal",),
        ("osm", "area.osm", "--bbox", BBOX, "--seed", "7"),
    ],
    ids=lambda a: a[0],
)
def test_the_command_line_writes_the_scene_and_says_what_is_missing(
    fresh: Path, arguments: tuple[str, ...]
) -> None:
    """Point 1: ``orss scene new``, in one line."""
    said = orss("scene", "new", *arguments, "--out", "scene.json")
    assert (fresh / "scene.json").is_file()
    assert [m[1] for m in LINE.findall(said)] == ["scene.json"]


def test_a_scene_in_a_project_and_a_scene_on_the_screen(fresh: Path) -> None:
    """Point 1: ``--project`` names the saved file; without ``--out`` there is no file to name."""
    Workspace(fresh / "ws", create=True)
    create_project(fresh / "ws" / "p", "p")
    said = orss("scene", "new", "car-park", "--project", "ws/p", "--name", "park")
    (line,) = LINE.findall(said)
    assert line[1].replace("\\", "/") == "ws/p/documents/scenes/park.yaml"
    assert "have to be fetched before" not in said  # once, with the size and the command
    shown = orss("scene", "new", "lawn")
    assert "not here" in shown
    assert "write it with --out FILE, then `orss data get models --scene FILE`" in shown


@pytest.mark.parametrize("command", ["check", "run"])
def test_a_run_of_a_scene_without_its_models_names_both_ways_out(fresh: Path, command: str) -> None:
    """Points 1 and 2: ``orss check`` and ``orss run`` refuse, with the command and the way
    without a network."""
    orss("scene", "new", "osm", "area.osm", "--bbox", BBOX, "--seed", "7", "--out", "scene.json")
    (fresh / "run.yaml").write_text(
        "kind: run\nschema_version: 0\nscene: {path: scene.json}\n"
        "sensor: {path: sensor.yaml}\natmosphere: {preset: midlatitude_summer_clear}\nseed: 1\n"
    )
    extra = ["--preview"] if command == "run" else []
    said = orss(command, "run.yaml", *extra, code=1)
    assert "MB to download" in said, said
    assert "`orss data get models --scene scene.json` gets them" in said
    assert "without a network: ORSS_PUBLISHED_MODELS=off uses simple shapes" in said


def test_a_dataset_plan_and_build_name_both_ways_out(fresh: Path) -> None:
    """Points 1, 2 and 4: ``orss dataset plan`` names the models, and ``build`` refuses."""
    spec = dataset(count=3, sensor={"chip_px": 32})
    (fresh / "d.json").write_text(json.dumps(spec.model_dump(mode="json", exclude_unset=True)))
    planned = orss("dataset", "plan", "d.json")
    assert "models to fetch before the build (" in planned
    assert "orss data get models " in planned
    assert "ORSS_PUBLISHED_MODELS=off" in planned
    result = CliRunner().invoke(
        build_app(),
        ["dataset", "build", "d.json", "--out", "out"],
        env={"ORSS_DATASET_BUILD_PROCESS": "1"},
    )
    assert result.exit_code == 1, result.output
    assert "MB to download" in result.output
    assert "orss data get models " in result.output
    assert "ORSS_PUBLISHED_MODELS=off" in result.output
    assert not (fresh / "out").exists()


def test_a_fetch_without_a_network_names_the_simple_shapes(
    published: AssetLibrary, server: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point 2: the download cannot reach the site."""
    monkeypatch.setattr(models, "load_catalogue", lambda: _catalogue(server))
    monkeypatch.setattr(models, "BASE_URL", "http://127.0.0.1:9/")
    said = orss("data", "get", "models", "bench_park", "--yes", code=2)
    assert "Without a network: ORSS_PUBLISHED_MODELS=off uses simple shapes" in said
    assert "orss data import" not in said  # models cannot be imported


def test_a_language_model_reads_the_same_as_fields(fresh: Path, tmp_path: Path) -> None:
    """Point 1: MCP ``new_scene`` with nothing set."""

    async def work(client: Client) -> None:
        await _call(client, "create_project", project="p", name="P")
        for recipe in ("car_park", "lawn", "container_terminal"):
            made: dict[str, Any] = await _call(
                client, "new_scene", recipe=recipe, project="p", name=recipe
            )
            missing = made["missing_models"]
            assert missing["count"] >= 1
            assert missing["download_mb"] > 0
            assert "fetch_models" in missing["next"]
            assert "ORSS_PUBLISHED_MODELS=off" in missing["next"]

    _mcp(tmp_path, work)


def test_chips_do_not_depend_on_when_the_models_were_fetched(
    release: Path,
    published: AssetLibrary,
    server: Script,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Point 4: a tiny set built after a fetch from a made-up release has the plan and the chips
    of the same document built from a complete library that never fetched."""
    monkeypatch.setattr(models, "load_catalogue", lambda: _catalogue(server))
    monkeypatch.setattr(models, "BASE_URL", server.url(""))
    spec = dataset(count=4, sensor={"chip_px": 32}, held_out_assets=("hatchback_supermini",))
    before = datasets.plan_dataset(spec, asset_library())
    assert before.missing_models
    models.fetch_models(dict.fromkeys((m.id for m in before.missing_models), True))
    after = datasets.plan_dataset(spec, asset_library())
    assert after.missing_models == ()
    assert (after.splits, after.recipes, after.held_out_assets) == (
        before.splits,
        before.recipes,
        before.held_out_assets,
    )

    def chips(out: str, library: AssetLibrary | None) -> list[tuple[str, str, str]]:
        report = datasets.build_dataset(
            spec, tmp_path / out, library=library, cache=tmp_path / f"{out}-c", render=fake_render
        )
        assert report.chips == 4
        assert report.failed == 0
        lines = (tmp_path / out / "manifest.jsonl").read_text().splitlines()
        return [
            (e["id"], e["input_documents_hash"], json.dumps(e["sha256_of_values"], sort_keys=True))
            for e in map(json.loads, lines)
        ]

    fetched = chips("fetched", asset_library())
    assert fetched == chips("local", AssetLibrary.open([release / "library"]))


@pytest.mark.parametrize("recipe", ["car_park", "lawn", "container_terminal"])
def test_simple_shapes_are_the_documents_of_before(
    fresh: Path, recipe: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point 5: with the switch off a recipe writes what it wrote without any library, which was
    the default before."""
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "off")
    assert asset_library() is None
    assert "type: mesh" not in recipe_document(recipe, {}, asset_library()).text


@pytest.mark.parametrize(
    "run",
    sorted(p for p in REPO.glob("examples/*.run.yaml") if not needs_models(p.name)),
    ids=lambda p: p.name,
)
def test_the_shipped_examples_need_no_download(fresh: Path, run: Path) -> None:
    """Point 5: the pinned examples name no published model; the car park alone does
    (WP-2.17e)."""
    assert missing_models_of(check_run_file(run)) == ()
