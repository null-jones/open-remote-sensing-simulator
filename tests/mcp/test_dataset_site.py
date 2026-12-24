"""WP-2.11k over MCP: a site dataset planned, built and read by a client."""

from pathlib import Path

from tests.factory.site_scene import scene_data, site_data
from tests.mcp.test_datasets import data, session, stand_in  # noqa: F401

from mcp import Client


def test_criterion_8_a_language_model_builds_a_site_dataset(tmp_path: Path) -> None:
    async def work(client: Client) -> None:
        await client.call_tool("create_project", {"project": "p", "name": "P"})
        for kind, name, content in (
            ("scene", "town", scene_data()),
            ("dataset", "chips", site_data(count=3)),
        ):
            saved = await client.call_tool(
                "write_document",
                {"project": "p", "kind": kind, "name": name, "content": content},
            )
            assert data(saved)["saved"], data(saved)
        plan = data(await client.call_tool("plan_dataset", {"project": "p", "dataset": "chips"}))
        assert (plan["recipes"], plan["next_step"]) == ({"site": 3}, "start the build")
        started = data(
            await client.call_tool("start_dataset", {"project": "p", "dataset": "chips"})
        )
        job = started["job_id"]
        while True:
            watched = data(await client.call_tool("watch_job", {"job_id": job, "wait_s": 20}))
            if watched["state"] not in ("queued", "starting", "running"):
                break
        assert watched["state"] == "succeeded", watched
        report = data(await client.call_tool("get_dataset_report", {"job_id": job}))
        assert report["complete"], report

    session(tmp_path, work)
