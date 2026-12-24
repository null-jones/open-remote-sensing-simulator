"""WP-2.11k over HTTP and MCP: a site dataset of a project, built by a job."""

# ruff: noqa: F811 - the fixtures are imported from the other test modules

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from tests.api.test_dataset_builds import (
    api,  # noqa: F401
    output,
    release,  # noqa: F401
    save,
    stand_in,  # noqa: F401
    submit,
    until_listed,
    values,
    wait,
)
from tests.factory.site_scene import scene_data, site_data


def put_scene(api: httpx.Client, scene: dict[str, Any]) -> None:
    url = "/projects/p/documents/scene/town"
    found = api.get(url)
    base = found.json()["revision"]["number"] if found.status_code == 200 else None
    saved = api.put(url, json={"content": scene, "base_revision": base})
    assert saved.status_code in (200, 201), saved.text


def test_criterion_8_and_1_a_site_is_planned_built_stopped_and_resumed_over_http(
    api: httpx.Client, release: Callable[..., Path], tmp_path: Path
) -> None:
    put_scene(api, scene_data())
    save(api, "chips", site_data(count=6))
    plan = api.get("/projects/p/datasets/chips/plan").json()
    assert (plan["chips"], plan["recipes"], plan["next_step"]) == (
        6,
        {"site": 6},
        "start the build",
    )
    assert plan["classes"] == []
    gate = release(3)
    job = submit(api, "chips")
    until_listed(api, job, 3)
    api.post(f"/jobs/{job}/cancel")
    wait(api, job)
    put_scene(api, scene_data(objects={}))  # the build goes on with the scene it started with
    gate.touch()
    resumed = api.post(f"/jobs/{job}/dataset/resume").json()["job_id"]
    status = wait(api, resumed)
    assert status["state"] == "succeeded", status
    report = api.get(f"/jobs/{resumed}/dataset").json()
    assert report["complete"], report
    first = values(output(tmp_path, resumed))
    assert len(first) == 6
    chip = output(tmp_path, resumed) / "chips" / "00000" / "chip.json"
    assert json.loads(chip.read_text())["recipe"] == "site"
    assert {i["kind"] for i in status["inputs"]} == {"dataset", "scene"}
    assert [i["revision_id"] for i in status["inputs"]] == [
        i["revision_id"] for i in wait(api, job)["inputs"]
    ]
    sets = api.get("/projects/p/datasets").json()["datasets"]
    assert [s["kind"] for s in sets] == ["site"]


def test_criterion_6_a_site_too_small_is_said_by_the_plan(api: httpx.Client) -> None:
    put_scene(api, scene_data())
    save(api, "chips", site_data(site={"area_m": [0, 0, 15, 15]}))
    found = api.get("/projects/p/datasets/chips/plan")
    assert found.status_code >= 400
    assert "smaller than one chip" in found.text
