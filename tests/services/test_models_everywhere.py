"""WP-2.14k2: missing models from MCP, the command line and datasets."""

# ruff: noqa: F811 - the fixtures of test_models are imported, then named as parameters

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
import yaml
from mcp_types import CallToolResult
from tests.factory.test_draws import dataset
from tests.services import models_job
from tests.services.dataserver import Script
from tests.services.test_models import (  # noqa: F401 - fixtures
    _catalogue,
    cache,
    index,
    published,
    release,
    server,
)
from typer.testing import CliRunner

from mcp import Client
from orss.cli.main import build_app
from orss.errors import ModelsMissingError
from orss.mcp import content
from orss.mcp.server import build_server
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.model_index import ModelIndex
from orss.scene.spec.models import SceneSpec
from orss.services import datasets, model_jobs, models
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.jobs.models import OperationSpec
from orss.services.projects import Workspace
from orss.services.recipes import asset_library, recipe_document
from orss.services.specs.documents import load_text
from orss.specs.codes import IssueCode

ROOT = Path(__file__).parents[2]


@pytest.fixture
def switched_on(published: AssetLibrary, monkeypatch: pytest.MonkeyPatch) -> AssetLibrary:
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "on")
    return published


@pytest.fixture
def online(
    switched_on: AssetLibrary,
    server: Script,
    monkeypatch: pytest.MonkeyPatch,
) -> Script:
    monkeypatch.setattr(models, "load_catalogue", lambda: _catalogue(server))
    monkeypatch.setattr(models, "BASE_URL", server.url(""))
    return server


# ---------------------------------------------------------------- MCP


def _mcp(tmp_path: Path, work: Callable[[Client], Any]) -> None:
    workspace = Workspace(tmp_path / "ws", create=True)
    registry = OperationRegistry()
    model_jobs.register_models_operation(registry)
    built = build_server(workspace, JobRunner.for_workspace(workspace, registry=registry))

    async def go() -> None:
        with anyio.fail_after(120):
            async with Client(built) as client:
                await work(client)

    anyio.run(go)


async def _call(client: Client, tool: str, **arguments: object) -> dict[str, Any]:
    reply: CallToolResult = await client.call_tool(tool, arguments)
    return json.loads(reply.content[0].text)  # type: ignore[union-attr,no-any-return]


def test_a_language_model_sees_and_fetches_missing_models(
    tmp_path: Path,
    online: Script,
    release: Path,
    cache: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """new_scene and check_documents say what is missing and how large; fetch_models asks
    first (dry_run), downloads as a job with progress, and afterwards nothing is missing."""
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("ORSS_TEST_MODELS_INDEX", str(release / "out/models-index.json"))
    monkeypatch.setenv("ORSS_TEST_MODELS_CACHE", str(cache.parent))
    monkeypatch.setenv("ORSS_TEST_MODELS_URL", online.url(""))
    monkeypatch.setattr(models_job, "wire", models_job.wire)
    monkeypatch.setattr(
        model_jobs,
        "_SPEC",
        OperationSpec(
            name="models.fetch",
            function="tests.services.models_job:fetch_job",
            parameters="orss.services.model_jobs:ModelFetchParameters",
            result="orss.services.model_jobs:ModelFetchResult",
        ),
    )

    async def work(client: Client) -> None:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert tools["fetch_models"].annotations.open_world_hint  # type: ignore[union-attr]
        await _call(client, "create_project", project="p", name="P")
        made = await _call(
            client, "new_scene", recipe="car_park", project="p", name="park",
            parameters={"bays": 30, "seed": 3, "pixel_m": 0.1},
        )  # fmt: skip
        missing = made["missing_models"]
        assert missing["count"] >= 1
        assert missing["download_mb"] >= 0
        assert "fetch_models" in missing["next"]
        for kind in ("sensor", "atmosphere", "run"):
            text = content.example(kind, "full").replace("scenes/main.yaml", "scenes/park.yaml")
            await _call(client, "write_document", project="p", kind=kind, name="main", content=text)
        checked_first = await _call(client, "check_documents", project="p")
        assert checked_first["missing_models"]["park"]["models"] == missing["models"]
        asked = await _call(client, "fetch_models", project="p", scene="park", dry_run=True)
        assert asked["missing_models"]["models"] == missing["models"]
        assert "job_id" not in asked
        assert not cache.exists()
        started = await _call(client, "fetch_models", project="p", scene="park")
        job = started["job_id"]
        while True:
            watched = await _call(client, "watch_job", job_id=job, wait_s=20)
            if watched["state"] not in ("queued", "starting", "running"):
                break
        assert watched["state"] == "succeeded", watched
        assert watched["result"]["files_installed"] > 0
        again = await _call(client, "fetch_models", project="p", scene="park", dry_run=True)
        assert again["missing_models"]["count"] == 0
        by_id = await _call(client, "fetch_models", models=["bench_park"], dry_run=True)
        assert [m["id"] for m in by_id["missing_models"]["models"]] == ["bench_park"]
        for wrong in ({}, {"scene": "park"}, {"project": "p", "scene": "park", "models": ["x"]}):
            refused = await client.call_tool("fetch_models", wrong)
            assert refused.is_error
        assert "missing_models" not in await _call(client, "check_documents", project="p")

    _mcp(tmp_path, work)


# ---------------------------------------------------------------- command line


def _cli(*arguments: str, say: str | None = None) -> Any:
    return CliRunner().invoke(build_app(), ["data", "get", *arguments], input=say)


def test_get_models_by_id(online: Script, cache: Path) -> None:
    asked = _cli("models", "bench_park", say="n\n")
    assert asked.exit_code != 0
    assert "nothing was downloaded" in asked.output
    assert "CC-BY-4.0" in asked.output
    assert not (cache / "infrastructure" / "bench_park").exists()
    got = _cli("models", "bench_park", "--yes", "--json")
    assert got.exit_code == 0, got.output
    assert '"fetched": ["bench_park"]' in got.output
    again = _cli("models", "bench_park")
    assert "Nothing to fetch" in again.output


def test_get_models_of_a_scene_file(
    online: Script, switched_on: AssetLibrary, tmp_path: Path
) -> None:
    built = recipe_document("car_park", {"seed": 3, "bays": 30, "pixel_m": 0.1}, switched_on)
    scene = tmp_path / "park.yaml"
    scene.write_text(built.text)
    got = _cli("models", "--scene", str(scene), "--yes")
    assert got.exit_code == 0, got.output
    assert "Copied" in got.output
    assert list(tmp_path.glob("assets/*/*/*.glb"))
    assert "Nothing to fetch" in _cli("models", "--scene", str(scene)).output


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        (("models",), "give model ids"),
        (("models", "no_such_model"), "no published model"),
        (("models", "--scene", "nowhere.yaml"), "cannot be read"),
        (("solar", "--fine"), "go with"),
    ],
)
def test_get_models_refusals(online: Script, arguments: tuple[str, ...], said: str) -> None:
    refused = _cli(*arguments)
    assert refused.exit_code != 0
    assert said in refused.output


# ---------------------------------------------------------------- datasets


def test_a_dataset_plan_names_missing_models_and_a_build_refuses_at_once(
    online: Script, switched_on: AssetLibrary, tmp_path: Path
) -> None:
    spec = dataset(count=4, sensor={"chip_px": 32}, held_out_assets=("hatchback_supermini",))
    plan = datasets.plan_dataset(spec, asset_library())
    assert plan.missing_models
    assert plan.scenes_looked_at == 4
    assert all(m.download_bytes > 0 for m in plan.missing_models)
    out = tmp_path / "out"
    with pytest.raises(ModelsMissingError) as error:
        datasets.build_dataset(spec, out, library=asset_library(), cache=tmp_path / "c")
    assert set(error.value.models) == {m.id for m in plan.missing_models}
    assert not out.exists()
    assert not (tmp_path / "c").exists()
    models.fetch_models(dict.fromkeys(error.value.models, True))
    assert datasets.plan_dataset(spec, asset_library()).missing_models == ()


def test_the_command_line_says_what_a_dataset_lacks(
    online: Script, switched_on: AssetLibrary, tmp_path: Path
) -> None:
    document = tmp_path / "d.json"
    document.write_text(
        json.dumps(
            dataset(count=3, held_out_assets=("hatchback_supermini",)).model_dump(
                mode="json", exclude_unset=True
            )
        )
    )
    planned = CliRunner().invoke(build_app(), ["dataset", "plan", str(document)])
    assert planned.exit_code == 0, planned.output
    assert "orss data get models " in planned.output
    built = CliRunner().invoke(
        build_app(),
        ["dataset", "build", str(document), "--out", str(tmp_path / "o")],
        env={"ORSS_DATASET_BUILD_PROCESS": "1"},
    )
    assert built.exit_code == 1, built.output
    assert "orss data get models " in built.output


def test_the_plan_is_short_and_one_command_fetches_the_models(
    online: Script, switched_on: AssetLibrary, tmp_path: Path
) -> None:
    """WP-2.17e, point 2: a time, one line about the models, their names on request, and a
    command that takes the dataset file."""
    document = tmp_path / "d.json"
    spec = dataset(count=3, held_out_assets=("hatchback_supermini",))
    document.write_text(json.dumps(spec.model_dump(mode="json", exclude_unset=True)))
    ids = [m.id for m in datasets.plan_dataset(spec, asset_library()).missing_models]
    short = _cli_app("dataset", "plan", str(document))
    assert re.search(
        r"\d (min|h) to \d+(\.\d)? (min|h) to make them \(a guess: not measured", short
    )
    (line,) = [x for x in short.splitlines() if "to fetch before the build" in x]
    assert line.startswith(f"{len(ids)} model")
    assert f"`orss data get models --dataset {document}` fetches them" in line
    assert not any(f"  {i}  " in short for i in ids)
    named = _cli_app("dataset", "plan", str(document), "--verbose")
    assert all(f"  {i}  " in named for i in ids)
    got = _cli("models", "--dataset", str(document), "--yes")
    assert got.exit_code == 0, got.output
    assert datasets.plan_dataset(spec, asset_library()).missing_models == ()


def _cli_app(*arguments: str) -> str:
    done = CliRunner().invoke(build_app(), list(arguments))
    assert done.exit_code == 0, done.output
    return done.output


def test_a_library_of_the_users_own_needs_no_search(
    release: Path,
    index: ModelIndex,
) -> None:
    """With nothing published in the library no scene is written to look for missing models."""
    local = AssetLibrary.open([release / "library"])
    assert models.dataset_requests(dataset(count=10_000), local) == {}
    assert models.dataset_requests(dataset(), None) == {}


def test_models_a_scatter_places_are_found_and_fetched(
    tmp_path: Path, online: Script, release: Path, cache: Path
) -> None:
    """WP-2.17e: a scene whose scatter places library models says so and can get them."""
    library = asset_library(published=True)
    assert library is not None
    built = recipe_document("car_park", {"seed": 3, "bays": 8}, library).document
    car = next(
        o for o in built["objects"].values() if str(o["geometry"].get("path", "")).endswith(".glb")
    )
    paint = {"reflectance": 0.3}
    scene = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40, "solar_azimuth_deg": 150},
        "ground": {"material": "paint", "semantic_class": "road"},
        "materials": {"paint": paint},
        "scatter": {
            "cars": {
                "count": 3,
                "region": {"type": "rectangle", "size_m": [20, 8]},
                "layout": {"type": "rows", "spacing_along_m": 3, "spacing_between_m": 7},
                "choices": [
                    {
                        "geometry": car["geometry"],
                        "slots": dict.fromkeys(car["slots"], "paint"),
                        "semantic_class": "vehicle",
                    }
                ],
            }
        },
    }
    document = tmp_path / "scene.yaml"
    document.write_text(yaml.safe_dump(scene), encoding="utf-8")
    loaded = load_text(document.read_text(encoding="utf-8"), kind="scene")
    assert isinstance(loaded, SceneSpec)
    (issue,) = models.missing_model_issues(loaded, tmp_path)
    assert issue.code is IssueCode.MISSING_MODELS
    requests = models.file_requests(document, library)
    assert len(requests) == 1
    models.fetch_models(requests)
    assert models.install_beside(document, library)
    assert (tmp_path / car["geometry"]["path"]).is_file()
    assert models.missing_model_issues(loaded, tmp_path) == ()
