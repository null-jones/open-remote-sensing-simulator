"""WP-2.7 adapters: a dataset built, watched and read over HTTP, with a stand-in renderer."""

import io
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from tests.factory.test_draws import dataset
from tests.scene.recipes.fake_library import make_library

from orss.services.dataset_jobs import DATASET_BUILD_SPEC, register_dataset_operation
from orss.services.jobs.registry import DEFAULT_REGISTRY

ROOT = Path(__file__).parents[2]
WAIT_S = 120.0


def document(count: int = 4, **fields: Any) -> dict[str, Any]:
    spec = dataset(
        count=count, sensor={"chip_px": 32}, held_out_assets=("hatchback_supermini",), **fields
    )
    return spec.model_dump(mode="json", exclude_unset=True)


@pytest.fixture(autouse=True)
def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    library = make_library(tmp_path / "lib" / "library")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(library))
    for name in ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR", "ORSS_GAS_TABLE"):
        monkeypatch.delenv(name, raising=False)
    DEFAULT_REGISTRY.register(
        DATASET_BUILD_SPEC.model_copy(update={"function": "tests.factory.fake_job:build"}),
        replace=True,
    )
    yield
    register_dataset_operation()


@pytest.fixture
def api(start_server: Callable[..., Any]) -> Iterator[httpx.Client]:
    server = start_server()
    with server.client(base_url=server.url + "/api/v1") as client:
        assert client.post("/projects", json={"slug": "p", "name": "P"}).status_code == 201
        yield client


def save(api: httpx.Client, name: str, content: dict[str, Any]) -> httpx.Response:
    return api.put(f"/projects/p/documents/dataset/{name}", json={"content": content})


def submit(api: httpx.Client, name: str, **parameters: Any) -> httpx.Response:
    return api.post(
        "/projects/p/jobs",
        json={"operation": "dataset.build", "parameters": {"dataset": name, **parameters}},
    )


def wait(api: httpx.Client, job_id: str, state: str = "") -> dict[str, Any]:
    deadline = time.monotonic() + WAIT_S
    while True:
        status = api.get(f"/jobs/{job_id}").json()
        done = status["state"] in ("succeeded", "failed", "cancelled")
        if (state and status["state"] == state) or done:
            return status  # type: ignore[no-any-return]
        assert time.monotonic() < deadline, status
        time.sleep(0.1)


def test_wp27_the_dataset_is_a_document_with_history(api: httpx.Client) -> None:
    assert save(api, "cars", document()).status_code == 201
    found = api.get("/projects/p/documents/dataset/cars").json()
    assert found["data"]["count"] == 4
    assert api.get("/schemas/dataset").status_code == 200
    bad = save(api, "cars", {**document(), "count": 0, "base_revision": None})
    assert not bad.json()["valid"] if bad.status_code == 200 else bad.status_code in (409, 422)


def test_wp27_plan_build_report_and_pictures(api: httpx.Client) -> None:
    assert save(api, "cars", document()).status_code == 201
    plan = api.get("/projects/p/datasets/cars/plan").json()
    assert "chips" in plan, plan
    assert any(line.startswith("lawn: 64 samples per pixel, unlikely") for line in plan["noise"])
    assert [w[:14] for w in plan["warnings"]] == ["the sun is a s", "no gas absorpt"]
    assert (plan["chips"], plan["needs_confirm_long"], plan["next_step"]) == (
        4,
        False,
        "start the build",
    )
    accepted = submit(api, "cars")
    assert accepted.status_code == 202, accepted.text
    job = accepted.json()
    assert [(i["kind"], i["name"]) for i in job["inputs"]] == [("dataset", "cars")]
    done = wait(api, job["job_id"])
    assert done["state"] == "succeeded", done
    url = f"/jobs/{job['job_id']}/dataset"
    report = api.get(url).json()
    assert list(report)[:4] == ["complete", "for_release", "why", "next_step"]
    assert (report["complete"], report["for_release"]) == (True, True), report["why"]
    assert (report["chips"], report["wanted"], report["failed"]) == (4, 4, 0)
    assert report["warnings"] == plan["warnings"]
    assert report["output"] == f"outputs/{job['job_id']}/dataset"
    assert report["chip_ids"] == ["00000", "00001", "00002", "00003"]
    assert str(Path.home()) not in api.get(url).text
    assert api.get(f"{url}/chips").json() == {
        "chip_ids": report["chip_ids"],
        "next_cursor": None,
    }
    assert api.get(url, params={"cursor": "2"}).json()["chip_ids"] == ["00002", "00003"]
    assert api.get(url, params={"cursor": "x"}).status_code == 422
    for picture in (f"{url}/contact-sheet.png", f"{url}/chips/00001/overlay.png"):
        response = api.get(picture)
        assert response.status_code == 200, response.text
        Image.open(io.BytesIO(response.content)).verify()
    for missing in ("00099", "..", "nope"):
        assert api.get(f"{url}/chips/{missing}/overlay.png").status_code == 404
    # the chips are in the project's cache: a second build renders nothing
    again = submit(api, "cars").json()
    assert wait(api, again["job_id"])["state"] == "succeeded"
    assert api.get(f"/jobs/{again['job_id']}/result").json()["result"]["reused"] == 4


def test_wp27_a_large_build_needs_the_users_yes(api: httpx.Client) -> None:
    large = document(count=100_000)
    assert save(api, "huge", large).status_code == 201
    plan = api.get("/projects/p/datasets/huge/plan").json()
    assert plan["needs_confirm_long"]
    refused = submit(api, "huge")
    assert refused.status_code == 422, refused.text
    body = refused.json()
    assert body["code"] == "invalid_parameters"
    assert "hours of rendering" in body["message"]
    assert "confirm_long" in body["message"]
    assert api.get("/jobs").json()["jobs"] == []
    confirmed = submit(api, "huge", confirm_long=True)
    assert confirmed.status_code == 202, confirmed.text
    job = confirmed.json()["job_id"]
    api.post(f"/jobs/{job}/cancel")
    wait(api, job)


def test_wp27_half_the_free_disk_needs_the_users_yes(
    api: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orss.services import dataset_jobs

    assert save(api, "cars", document()).status_code == 201
    monkeypatch.setattr(
        dataset_jobs.shutil, "disk_usage", lambda _: dataset_jobs.shutil._ntuple_diskusage(1, 0, 1)
    )
    refused = submit(api, "cars")
    assert refused.status_code == 422, refused.text
    assert "over half" in refused.json()["message"]


def test_wp27_cancel_and_resubmit_renders_only_the_rest(
    api: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_FAKE_CHIP_S", "1.5")
    assert save(api, "cars", document()).status_code == 201
    job = submit(api, "cars").json()["job_id"]
    deadline = time.monotonic() + WAIT_S
    while api.get(f"/jobs/{job}").json()["progress"]["fraction"] < 0.25:
        assert time.monotonic() < deadline
        time.sleep(0.1)
    running = api.get(f"/jobs/{job}/dataset").json()
    assert not running["complete"]
    assert running["next_step"].startswith("wait")
    api.post(f"/jobs/{job}/cancel")
    assert wait(api, job)["state"] == "cancelled"
    report = api.get(f"/jobs/{job}/dataset").json()
    assert report["why"].startswith("the build cancelled")
    assert report["next_step"] == "start the build again; finished chips are kept"
    assert api.get(f"/jobs/{job}/dataset/contact-sheet.png").status_code == 404
    monkeypatch.setenv("ORSS_FAKE_CHIP_S", "0")
    again = submit(api, "cars").json()["job_id"]
    assert wait(api, again)["state"] == "succeeded"
    result = api.get(f"/jobs/{again}/result").json()["result"]
    assert result["reused"] >= 1
    assert result["chips"] == 4


def test_wp27_the_generic_route_refuses_what_cannot_be_built(api: httpx.Client) -> None:
    assert submit(api, "absent").status_code in (400, 422)
    other = api.post("/projects/p/jobs", json={"operation": "dataset.build", "parameters": {}})
    assert other.status_code == 422
