"""WP-2.4g3: a plan that says what it knows: time measured here, the objects to expect, too few
of them, and what is missing."""

# ruff: noqa: F811 - the fixtures are imported from the other test modules

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.api.test_data import catalogue, files, root, source  # noqa: F401
from tests.api.test_dataset_builds import (
    api,  # noqa: F401
    document,
    listed,
    release,  # noqa: F401
    save,
    stand_in,  # noqa: F401
    submit,
    until_listed,
    wait,
)

from orss.services import data_jobs, dataset_data
from orss.services.data_setup import data_listing
from orss.services.dataset_forecast import model_needs
from orss.services.dataset_jobs import _cost
from orss.services.datasets import load_dataset
from orss.services.jobs.models import OperationSpec
from orss.services.jobs.registry import DEFAULT_REGISTRY
from orss.services.models import NeededModel


def plan(api: httpx.Client, name: str = "cars") -> dict[str, Any]:
    found = api.get(f"/projects/p/datasets/{name}/plan")
    assert found.status_code == 200, found.text
    return found.json()  # type: ignore[no-any-return]


def forecast(api: httpx.Client, name: str = "cars") -> dict[str, dict[str, Any]]:
    found = api.get(f"/projects/p/datasets/{name}/objects")
    assert found.status_code == 200, found.text
    return {c["id"]: c for c in found.json()["classes"]}


def test_wp24g3_1_after_four_images_the_time_is_measured_here_and_holds_the_next_eight(
    api: httpx.Client,
    release: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ORSS_FAKE_CHIP_S", "2")
    gate = release(4)
    save(api, "cars", document(12))
    before = plan(api)
    assert (before["made"], before["time"]["measured_here"]) == (0, False)
    assert 0 < before["time"]["low_s"] < before["time"]["high_s"]
    job = submit(api)
    until_listed(api, job, 4)
    api.post(f"/jobs/{job}/cancel")
    wait(api, job)
    found = plan(api)
    assert (found["made"], found["time"]["measured_here"]) == (4, True)
    assert found["time"]["low_s"] < found["time"]["high_s"]
    gate.touch()
    resumed = api.post(f"/jobs/{job}/dataset/resume").json()["job_id"]
    assert wait(api, resumed)["state"] == "succeeded"
    taken = sum(c["seconds"] for c in listed(api, resumed) if c["state"] == "made")
    assert found["time"]["low_s"] <= taken <= found["time"]["high_s"], (found["time"], taken)
    done = plan(api)
    assert (done["made"], done["time"]["high_s"]) == (12, 0)
    # another document: nothing of it is made, the computer's speed is still known
    save(api, "cars", document(12, seed=5))
    other = plan(api)
    assert (other["made"], other["time"]["measured_here"]) == (0, True)


def test_wp24g3_1_a_plan_says_which_build_a_new_one_would_wait_for(
    api: httpx.Client,
    release: Callable[..., Path],
) -> None:
    gate = release(1)
    save(api, "cars", document(3))
    save(api, "vans", document(3, seed=2))
    job = submit(api)
    until_listed(api, job, 1)
    assert plan(api, "vans")["waits_for"] == {
        "project": "p",
        "dataset": "cars",
        "job_id": job,
        "left_s": None,
    }
    assert plan(api)["waits_for"] is None
    gate.touch()
    wait(api, job)
    assert plan(api, "vans")["waits_for"] is None


def wide(count: int) -> dict[str, Any]:
    """Images large enough for vehicles to be in most of them."""
    return {**document(count), "sensor": {"chip_px": 128}}


def test_wp24g3_3_twenty_images_are_marked_few_and_the_number_proposed_is_not(
    api: httpx.Client,
) -> None:
    save(api, "cars", wide(20))
    vehicle = forecast(api)["vehicle"]
    assert vehicle["few"] == "test"
    assert vehicle["objects"]["test"] < 100
    needed = vehicle["images_needed"]
    assert needed > 20
    assert needed % 20 == 0
    save(api, "cars", wide(needed))
    again = forecast(api)["vehicle"]
    assert (again["few"], again["images_needed"]) == (None, None)
    assert again["objects"]["test"] >= 100
    # and no smaller multiple of 20 passes
    save(api, "cars", wide(needed - 20))
    assert forecast(api)["vehicle"]["few"] is not None
    buildings = forecast(api)
    assert set(buildings) >= {"ground", "vegetation", "vehicle"}
    assert buildings["ground"]["objects"] is None
    assert sum(buildings["ground"]["images"].values()) == needed - 20


def test_wp24g3_4_without_spectra_needs_names_them_and_one_request_gets_them(
    root: Path,
    start_server: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # held until the other requests have been refused (review of WP-2.4g3, M5)
    gate = tmp_path / "get"
    monkeypatch.setenv("ORSS_TEST_HOLD", str(gate))
    monkeypatch.setattr(
        dataset_data,
        "_SPEC",
        OperationSpec(
            name="dataset.get_data",
            function="tests.services.dataset_data_job:get_data",
            parameters="orss.services.dataset_data:GetDataParameters",
            result="orss.services.dataset_data:GetDataResult",
            description="test",
            one_at_a_time=True,
        ),
    )
    DEFAULT_REGISTRY._operations.pop("dataset.get_data", None)
    server = start_server()
    with server.client(base_url=server.url + "/api/v1") as api:
        assert api.post("/projects", json={"slug": "p", "name": "P"}).status_code == 201
        save(api, "cars", document(4))
        needs = plan(api)["needs"]
        assert [(n["title"], n["required"]) for n in needs] == [
            ("openspeclib", True),
            ("solar", False),
        ]
        assert all(n["what"] == "data" and n["bytes"] > 0 and n["licence"] for n in needs)
        assert plan(api)["next_step"].startswith("fetch the missing data")
        with ThreadPoolExecutor(6) as pool:
            asked = list(
                pool.map(lambda _: api.post("/projects/p/datasets/cars/get-data"), range(6))
            )
        assert sorted(r.status_code for r in asked) == [202, *[409] * 5], [r.text for r in asked]
        accepted = next(r for r in asked if r.status_code == 202)
        assert api.get("/data").json()["job"]["job_id"] == accepted.json()["job_id"]
        other = api.post("/data/fetch", json={"names": ["solar"]})
        assert (other.status_code, other.json()["code"]) == (409, "data_busy"), other.text
        gate.touch()
        done = wait(api, accepted.json()["job_id"])
        assert done["state"] == "succeeded", done
        assert plan(api)["needs"] == []
        again = api.post("/projects/p/datasets/cars/get-data")
        assert (again.status_code, again.json()["code"]) == (422, "invalid_request"), again.text
    assert {s.state for s in data_listing() if s.name != "gas-table"} == {"installed"}


def test_wp24g3_4_models_are_one_need_with_their_size() -> None:
    assert model_needs(()) is None
    car = NeededModel("a", "A car", "vehicle", False, 10, "x", "CC0-1.0", "https://x.invalid")
    need = model_needs([car, replace(car, id="b", download_bytes=5, licence="CC-BY-4.0")])
    assert need is not None
    assert (need.what, need.title, need.bytes) == ("models", "2 3D models", 15)
    assert need.licence == "CC-BY-4.0, CC0-1.0"


def test_wp24g3_4_the_job_gets_data_and_then_models(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    def data(parameters: data_jobs.FetchParameters, context: object) -> data_jobs.FetchResult:
        asked.append(tuple(parameters.names))
        return data_jobs.FetchResult(items=(), complete=False)

    class Got:
        def __init__(self, ids: list[str]) -> None:
            self.fetched = tuple(ids)

    def models(parameters: Any, context: object) -> Got:
        asked.append((tuple(parameters.models), parameters.fine))
        return Got(parameters.models)

    monkeypatch.setattr(dataset_data, "fetch_job", data)
    monkeypatch.setattr(dataset_data, "model_fetch_job", models)
    result = dataset_data.get_data_job(
        dataset_data.GetDataParameters(data=["solar"], models=["a", "b"], fine=["b"]),
        None,  # type: ignore[arg-type]
    )
    assert asked == [("solar",), (("b",), True), (("a",), False)]
    assert (result.models, result.complete) == (("b", "a"), False)


def test_wp24g3_m1_images_of_other_data_are_not_counted_as_made(
    api: httpx.Client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_FAKE_CHIP_S", "1")
    save(api, "cars", document(2))
    job = submit(api)
    assert wait(api, job)["state"] == "succeeded"
    assert plan(api)["made"] == 2
    # a file of the asset library is part of what an image is made of
    for path in sorted((tmp_path / "lib").rglob("ATTRIBUTION.md")):
        path.write_text(path.read_text("utf-8") + "\nchanged\n", "utf-8")
    found = plan(api)
    assert found["made"] == 0
    assert "the data changed, 2 images will be made again" in found["warnings"]
    assert found["time"]["high_s"] > 0
    assert found["estimated_time_s"] > 0


def test_wp24g3_l6_the_disk_asked_for_is_less_by_the_images_made(
    api: httpx.Client, tmp_path: Path
) -> None:
    save(api, "cars", document(3))
    spec = load_dataset(json.dumps(document(3)).encode())
    root = str(tmp_path / "workspace" / "p")
    before = _cost(root, spec)[1]
    assert wait(api, submit(api))["state"] == "succeeded"
    time, disk, made = _cost(root, spec)
    assert (len(made), time.central_s) == (3, 0)
    assert 0 < disk == pytest.approx(before / 2, abs=2)
