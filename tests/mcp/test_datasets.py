"""WP-2.7 adapters: a dataset written, planned, built and read through a real MCP client."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp_types import CallToolResult
from tests.factory.test_draws import dataset
from tests.scene.recipes.fake_library import make_library

from mcp import Client
from orss.mcp.server import build_server
from orss.services import dataset_jobs
from orss.services.dataset_jobs import DATASET_BUILD_SPEC
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import Workspace

ROOT = Path(__file__).parents[2]


@pytest.fixture(autouse=True)
def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    library = make_library(tmp_path / "lib" / "library")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(library))
    for name in ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR", "ORSS_GAS_TABLE"):
        monkeypatch.delenv(name, raising=False)
    # The plan of a computer with the data; what a plan without them says is tested in
    # tests/api/test_dataset_plan.py. Never what happens to lie in this checkout's data folder.
    monkeypatch.setattr(dataset_jobs, "data_needs", lambda: ())


def session(tmp_path: Path, work: Callable[[Client], Any]) -> None:
    workspace = Workspace(tmp_path / "ws", create=True)
    registry = OperationRegistry()
    registry.register(
        DATASET_BUILD_SPEC.model_copy(update={"function": "tests.factory.fake_job:build"})
    )
    server = build_server(workspace, JobRunner.for_workspace(workspace, registry=registry))

    async def go() -> None:
        with anyio.fail_after(240):
            async with Client(server) as client:
                await work(client)

    anyio.run(go)


def data(reply: CallToolResult) -> dict[str, Any]:
    return json.loads(reply.content[0].text)  # type: ignore[union-attr,no-any-return]


def test_wp27_a_language_model_builds_and_reads_a_dataset(tmp_path: Path) -> None:
    spec = dataset(count=3, sensor={"chip_px": 32}, held_out_assets=("hatchback_supermini",))

    async def work(client: Client) -> None:
        names = [t.name for t in (await client.list_tools()).tools]
        assert {"plan_dataset", "start_dataset", "get_dataset_report"} <= set(names)
        assert "view_dataset_chip" in names
        schema = await client.call_tool("get_schema", {"kind": "dataset"})
        assert not schema.is_error
        await client.call_tool("create_project", {"project": "p", "name": "P"})
        saved = await client.call_tool(
            "write_document",
            {
                "project": "p",
                "kind": "dataset",
                "name": "cars",
                "content": spec.model_dump(mode="json", exclude_unset=True),
            },
        )
        assert data(saved)["saved"], data(saved)
        plan = data(await client.call_tool("plan_dataset", {"project": "p", "dataset": "cars"}))
        assert (plan["chips"], plan["next_step"]) == (3, "start the build")
        started = data(await client.call_tool("start_dataset", {"project": "p", "dataset": "cars"}))
        job = started["job_id"]
        assert started["state"] in ("queued", "starting", "running")  # it did not wait
        while True:
            watched = data(await client.call_tool("watch_job", {"job_id": job, "wait_s": 20}))
            if watched["state"] not in ("queued", "starting", "running"):
                break
        assert watched["state"] == "succeeded", watched
        assert watched["next_step"].startswith("get_dataset_report")
        reply = await client.call_tool("get_dataset_report", {"job_id": job})
        first = reply.content[0].text  # type: ignore[union-attr]
        assert first.startswith('{"complete":true,"for_release":true,"why":')
        assert data(reply)["next_step"].startswith("use it")
        assert reply.content[1].type == "image"
        chip = await client.call_tool("view_dataset_chip", {"job_id": job, "chip": "00000"})
        assert chip.content[1].type == "image"
        wrong = await client.call_tool("view_dataset_chip", {"job_id": job, "chip": "99999"})
        assert wrong.is_error
        assert data(wrong)["error"]["code"] == "product_not_found"

    session(tmp_path, work)


def test_wp27_a_large_build_is_refused_with_its_estimate(tmp_path: Path) -> None:
    splits = {"train": 1, "val": 0, "test": 0, "test_assets": 0}
    spec = dataset(count=100_000, sensor={"chip_px": 32}, held_out_assets=(), splits=splits)
    content = spec.model_dump(mode="json", exclude_unset=True)

    async def work(client: Client) -> None:
        await client.call_tool("create_project", {"project": "p", "name": "P"})
        await client.call_tool(
            "write_document",
            {"project": "p", "kind": "dataset", "name": "huge", "content": content},
        )
        reply = await client.call_tool("start_dataset", {"project": "p", "dataset": "huge"})
        assert reply.is_error
        message = data(reply)["error"]["message"]
        assert "hours of rendering" in message
        assert "confirm_long: true" in message

    session(tmp_path, work)


def test_data_fetched_while_the_server_runs_is_looked_for_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14l AC4: before each tool."""
    looked: list[bool] = []
    monkeypatch.setattr("orss.mcp.server.refresh_data", lambda: looked.append(True))

    async def work(client: Client) -> None:
        await client.call_tool("get_schema", {"kind": "dataset"})

    session(tmp_path, work)
    assert looked == [True]
