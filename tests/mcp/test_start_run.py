"""WP-1.10a: ``start_run`` over MCP: a job id and an estimate at once, then the picture, and
its files (``export_run``)."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import anyio
import pytest
from PIL import Image
from tests.mcp.conftest import Reply
from tests.services.run.conftest import plate_scene, sensor_document

from mcp import Client
from orss.mcp.server import build_server
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import Workspace, save_document
from orss.services.run.job import register_run_operation


@pytest.fixture
def runner(workspace: Workspace) -> JobRunner:
    registry = OperationRegistry.with_builtins()
    register_run_operation(registry)
    return JobRunner.for_workspace(workspace, registry=registry)


@pytest.fixture
def yard(workspace: Workspace) -> None:
    workspace.create("yard", "Yard")
    root = workspace.path("yard")
    documents: dict[str, dict[str, Any]] = {
        "scene": plate_scene(),
        "sensor": sensor_document(pixels=16),
        "atmosphere": {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}},
        "run": {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scenes/main.yaml"},
            "sensor": {"path": "sensors/main.yaml"},
            "atmosphere": {"path": "atmospheres/main.yaml"},
            "seed": 1,
            "samples_per_pixel": 4,
        },
    }
    for kind, document in documents.items():
        save_document(root, kind, "main", document)


@pytest.mark.usefixtures("yard")
def test_start_run_then_watch_shows_the_picture(workspace: Workspace, runner: JobRunner) -> None:
    server = build_server(workspace, runner)

    async def go() -> tuple[Any, ...]:
        async with Client(server) as client:
            listed = [t.name for t in (await client.list_tools()).tools]
            started = await client.call_tool("start_run", {"project": "yard", "run": "main"})
            job_id = json.loads(started.content[0].text)["job_id"]  # type: ignore[union-attr]
            for _ in range(4):
                watched = await client.call_tool("watch_job", {"job_id": job_id, "wait_s": 30})
                if Reply(watched).data["state"] == "succeeded":
                    break
            exported = await client.call_tool("export_run", {"job_id": job_id, "format": "envi"})
            return listed, started, watched, exported

    listed, started, watched, exported = anyio.run(go)
    assert "start_run" in listed
    estimate = Reply(started).data["estimate"]
    assert estimate["time_s"] < 60
    assert estimate["disk_bytes"] > 0
    assert Reply(watched).data["state"] == "succeeded"
    picture = next(block for block in watched.content if block.type == "image")
    assert Image.open(io.BytesIO(base64.b64decode(picture.data))).size == (16, 16)
    # WP-2.18a: the finished run as files other software opens
    made = Reply(exported).data["result"]
    assert made["path"].startswith("outputs/exports/")
    assert "radiance.img" in [f["name"] for f in made["files"]]
    assert (workspace.path("yard") / made["path"] / "radiance.hdr").is_file()


def test_start_run_is_offered_only_where_rendering_is(workspace: Workspace) -> None:
    server = build_server(
        workspace, JobRunner.for_workspace(workspace, registry=OperationRegistry.with_builtins())
    )

    async def go() -> list[str]:
        async with Client(server) as client:
            return [t.name for t in (await client.list_tools()).tools]

    names = anyio.run(go)
    assert "watch_job" in names
    assert "start_run" not in names


@pytest.mark.usefixtures("yard")
def test_a_job_for_a_run_too_large_to_write_fails_before_rendering(
    workspace: Workspace, runner: JobRunner
) -> None:
    """WP-1.17a."""
    sensor = sensor_document(pixels=16)
    sensor["camera"] = {"type": "gsd", "gsd_m": 0.3, "swath_m": 0.3 * 40000}
    save_document(workspace.path("yard"), "sensor", "main", sensor, base_revision=1)
    server = build_server(workspace, runner)

    async def go() -> str:
        async with Client(server) as client:
            started = await client.call_tool("start_run", {"project": "yard", "run": "main"})
            said = str(Reply(started).data)
            if job_id := Reply(started).data.get("job_id"):
                watched = await client.call_tool("watch_job", {"job_id": job_id, "wait_s": 30})
                said = str(Reply(watched).data)
            return said

    assert "a run can have at most" in anyio.run(go)


@pytest.mark.usefixtures("yard")
def test_a_thermal_band_is_refused_by_the_check_and_the_start(
    workspace: Workspace, runner: JobRunner
) -> None:
    """WP-6.0b: a model is told which band, the limit, the reason and what to do."""
    sensor = sensor_document(pixels=16)
    sensor["bands"] = {
        "type": "list",
        "items": [{"id": "lwir", "center_nm": 10_900, "fwhm_nm": 590}],
    }
    save_document(workspace.path("yard"), "sensor", "main", sensor, base_revision=1)
    server = build_server(workspace, runner)

    async def go() -> tuple[Reply, Reply]:
        async with Client(server) as client:
            checked = await client.call_tool("check_documents", {"project": "yard"})
            started = await client.call_tool("start_run", {"project": "yard", "run": "main"})
            return Reply(checked), Reply(started)

    checked, started = anyio.run(go)
    assert not checked.data["valid"]
    (issue,) = checked.data["runs"][0]["issues"]
    assert issue["code"] == "thermal_not_simulated"
    assert "job_id" not in started.data
    for said in ("'lwir'", "2600 nm", "thermal emission", "remove the band"):
        assert said in issue["message"]
        assert said in str(started.data)


@pytest.mark.usefixtures("yard")
def test_wp218b_a_sun_too_low_is_refused_at_start(workspace: Workspace, runner: JobRunner) -> None:
    root = workspace.path("yard")
    atmosphere = {
        "kind": "atmosphere",
        "schema_version": 0,
        "model": {"type": "standard_profile", "profile": "midlatitude_summer"},
    }
    save_document(root, "atmosphere", "main", atmosphere, base_revision=1)
    run = {
        "kind": "run",
        "schema_version": 0,
        "scene": {"path": "scenes/main.yaml"},
        "sensor": {"path": "sensors/main.yaml"},
        "atmosphere": {"path": "atmospheres/main.yaml"},
        "seed": 1,
        "acquisition": {"solar_zenith_deg": 75, "solar_azimuth_deg": 100},
    }
    save_document(root, "run", "main", run, base_revision=1)
    server = build_server(workspace, runner)

    async def go() -> Reply:
        async with Client(server) as client:
            started = await client.call_tool("start_run", {"project": "yard", "run": "main"})
            return Reply(started)

    started = anyio.run(go)
    assert started.is_error
    assert "at least 20 degrees" in str(started.data)
    assert runner.list_jobs().jobs == ()
