"""WP-2.4g2: a build one can see into, resume, finish early, one at a time; over HTTP, with a
stand-in renderer in real worker processes."""

import io
import json
import os
import signal
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from tests.factory.test_draws import dataset
from tests.scene.recipes.fake_library import make_library

from orss.services import dataset_view
from orss.services.dataset_jobs import DATASET_BUILD_SPEC, register_dataset_operation
from orss.services.datasets import check_dataset
from orss.services.jobs import JobRunner
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.projects import Workspace, save_document

ROOT = Path(__file__).parents[2]
WAIT_S = 240.0
STAND_IN = DATASET_BUILD_SPEC.model_copy(update={"function": "tests.factory.fake_job:build"})


def document(count: int = 6, **fields: Any) -> dict[str, Any]:
    spec = dataset(
        count=count, sensor={"chip_px": 32}, held_out_assets=("hatchback_supermini",), **fields
    )
    return spec.model_dump(mode="json", exclude_unset=True)


@pytest.fixture(autouse=True)
def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    library = make_library(tmp_path / "lib" / "library")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(library))
    monkeypatch.setenv("ORSS_FAKE_RENDERS", str(tmp_path / "renders.log"))
    monkeypatch.setenv("ORSS_TIMINGS", str(tmp_path / "timings.jsonl"))
    for name in ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR", "ORSS_GAS_TABLE"):
        monkeypatch.delenv(name, raising=False)
    DEFAULT_REGISTRY.register(STAND_IN, replace=True)
    yield
    register_dataset_operation()


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Path]]:
    """``release(n)`` makes the renders after the ``n``-th of a job wait until the returned
    file is written. Every held job is let go at the end."""
    gate = tmp_path / "go"

    def hold(after: int) -> Path:
        monkeypatch.setenv("ORSS_FAKE_HOLD", f"{after}:{gate}")
        return gate

    yield hold
    gate.touch()


def client(server: Any) -> httpx.Client:
    return server.client(base_url=server.url + "/api/v1")  # type: ignore[no-any-return]


@pytest.fixture
def api(start_server: Callable[..., Any]) -> Iterator[httpx.Client]:
    with client(start_server()) as found:
        assert found.post("/projects", json={"slug": "p", "name": "P"}).status_code == 201
        yield found


def save(api: httpx.Client, name: str, content: dict[str, Any]) -> None:
    body = {"content": content, "base_revision": None}
    found = api.get(f"/projects/p/documents/dataset/{name}")
    if found.status_code == 200:
        body["base_revision"] = found.json()["revision"]["number"]
    saved = api.put(f"/projects/p/documents/dataset/{name}", json=body)
    assert saved.status_code in (200, 201), saved.text


def submit(api: httpx.Client, name: str = "cars") -> str:
    accepted = api.post(
        "/projects/p/jobs",
        json={"operation": "dataset.build", "parameters": {"dataset": name}},
    )
    assert accepted.status_code == 202, accepted.text
    return str(accepted.json()["job_id"])


def wait(api: httpx.Client, job_id: str, state: str = "") -> dict[str, Any]:
    deadline = time.monotonic() + WAIT_S
    while True:
        status = api.get(f"/jobs/{job_id}").json()
        if status["state"] in ((state,) if state else ("succeeded", "failed", "cancelled")):
            return status  # type: ignore[no-any-return]
        assert time.monotonic() < deadline, status
        time.sleep(0.1)


def listed(api: httpx.Client, job_id: str, **params: Any) -> list[dict[str, Any]]:
    found = api.get(f"/jobs/{job_id}/dataset/chips", params=params)
    assert found.status_code == 200, found.text
    return found.json()["chips"]  # type: ignore[no-any-return]


def until_listed(api: httpx.Client, job_id: str, count: int) -> list[dict[str, Any]]:
    deadline = time.monotonic() + WAIT_S
    while True:
        chips = listed(api, job_id)
        if len(chips) >= count:
            return chips
        assert time.monotonic() < deadline, api.get(f"/jobs/{job_id}").json()
        time.sleep(0.1)


def renders(tmp_path: Path) -> list[str]:
    log = tmp_path / "renders.log"
    return log.read_text().split() if log.exists() else []


def output(tmp_path: Path, job_id: str) -> Path:
    return tmp_path / "workspace" / "p" / "outputs" / job_id / "dataset"


def values(folder: Path) -> dict[str, Any]:
    """The hashes of the values of every image of a finished set."""
    return {
        chip.name: json.loads((chip / "chip.json").read_text())["sha256_of_values"]
        for chip in sorted((folder / "chips").iterdir())
    }


def summary(api: httpx.Client, name: str = "cars") -> dict[str, Any]:
    found = api.get("/projects/p/datasets").json()["datasets"]
    return next(s for s in found if s["name"] == name)


def test_wp24g2_1_while_it_runs_the_third_image_opens_with_its_boxes(
    api: httpx.Client, release: Callable[..., Path]
) -> None:
    gate = release(3)
    save(api, "cars", document(6, seed=2, lawn={"share": 0.0}))
    job = submit(api)
    chips = until_listed(api, job, 3)
    assert api.get(f"/jobs/{job}").json()["state"] == "running"
    assert [c["id"] for c in chips] == ["00000", "00001", "00002"]
    assert {c["state"] for c in chips} == {"made"}
    third = chips[2]
    assert third["objects"].get("vehicle"), third
    url = f"/jobs/{job}/dataset/chips/00002"
    detail = api.get(url).json()
    assert len(detail["objects_list"]) == third["objects"]["vehicle"]
    x, y, width, height = detail["objects_list"][0]["bbox_px"]
    assert 0 <= x < x + width <= 32
    assert 0 <= y < y + height <= 32
    assert detail["objects_list"][0]["class"] == "vehicle"
    assert {f["name"] for f in detail["files"]} >= {"rgb.png", "image.tif", "annotations.json"}
    assert [d["title"] for d in detail["draw"]][:1] == ["Bays"]
    pictures = {}
    for layer in ("none", "objects", "classes", "materials", "shadow"):
        found = api.get(f"{url}/picture.png", params={"layer": layer, "size": 64})
        assert found.status_code == 200, found.text
        with Image.open(io.BytesIO(found.content)) as picture:
            assert picture.size == (64, 64)
        pictures[layer] = found.content
        again = api.get(
            f"{url}/picture.png",
            params={"layer": layer, "size": 64},
            headers={"If-None-Match": found.headers["etag"]},
        )
        assert (again.status_code, again.content) == (304, b""), layer
    assert pictures["objects"] != pictures["none"]  # the boxes are drawn
    assert api.get(f"{url}/overlay.png").status_code == 200
    assert api.get(f"{url}/picture.png", params={"layer": "x"}).status_code == 422
    assert api.get(f"{url}/picture.png", params={"size": 4096}).status_code == 422
    assert api.get(f"/jobs/{job}/dataset/chips/00003").status_code == 404
    report = api.get(f"/jobs/{job}/dataset").json()
    assert (report["made"], report["wanted"], report["finishable"]) == (3, 6, 3)
    assert report["left_s"] is not None
    assert report["left_s"] >= 0
    vehicle = next(c for c in report["classes"] if c["id"] == "vehicle")
    assert sum(vehicle["objects"].values()) == sum(c["objects"].get("vehicle", 0) for c in chips)
    found = summary(api)
    assert (found["state"], found["made"], found["count"]) == ("running", 3, 6)
    assert found["cover"] == ["00000", "00001", "00002"]
    assert api.delete("/projects/p/datasets/cars").json()["code"] == "project_busy"
    assert [c["id"] for c in listed(api, job, after="00001")] == ["00002"]
    assert [c["id"] for c in listed(api, job, split=third["split"])].count("00002") == 1
    assert all("vehicle" in c["objects"] for c in listed(api, job, **{"class": "vehicle"}))
    assert listed(api, job, state="failed") == []
    for bad in ({"split": "x"}, {"class": "x"}, {"state": "x"}, {"after": "1"}, {"limit": 0}):
        assert api.get(f"/jobs/{job}/dataset/chips", params=bad).status_code == 422, bad
    gate.touch()
    assert wait(api, job)["state"] == "succeeded"
    assert summary(api)["state"] == "ready"


def test_wp24g2_2_the_images_stay_listed_after_a_server_restart_and_a_cancel(
    api: httpx.Client,
    start_server: Callable[..., Any],
    release: Callable[..., Path],
) -> None:
    release(3)
    save(api, "cars", document())
    job = submit(api)
    until_listed(api, job, 3)
    # the server stops and starts while the build goes on
    with client(start_server()) as again:
        assert [c["id"] for c in listed(again, job)] == ["00000", "00001", "00002"]
        assert again.post(f"/jobs/{job}/cancel").status_code == 200
        assert wait(again, job)["state"] == "cancelled"
        assert len(listed(again, job)) == 3
        report = again.get(f"/jobs/{job}/dataset").json()
        assert (report["chips"], report["made"], report["wanted"]) == (3, 3, 6)
        assert report["chip_ids"] == ["00000", "00001", "00002"]
        assert (summary(again)["state"], summary(again)["made"]) == ("paused", 3)
        assert again.get(f"/jobs/{job}/dataset/chips/00002/picture.png").status_code == 200


def test_wp24g2_2_the_images_stay_listed_after_a_killed_worker_and_a_full_disk(
    api: httpx.Client,
    monkeypatch: pytest.MonkeyPatch,
    release: Callable[..., Path],
    tmp_path: Path,
) -> None:
    release(3)
    save(api, "cars", document())
    job = submit(api)
    until_listed(api, job, 3)
    runner = JobRunner.for_workspace(Workspace(tmp_path / "workspace"))
    pid = runner.inspect(job).worker_pid
    assert pid is not None
    os.kill(pid, signal.SIGKILL)
    assert wait(api, job)["state"] == "failed"
    assert [c["id"] for c in listed(api, job)] == ["00000", "00001", "00002"]
    assert api.get(f"/jobs/{job}/dataset").json()["made"] == 3
    assert summary(api)["state"] == "paused"  # nothing to remove: resume it

    monkeypatch.delenv("ORSS_FAKE_HOLD")
    monkeypatch.setenv("ORSS_FAKE_DISK_FULL_AFTER", "1")
    resumed = api.post(f"/jobs/{job}/dataset/resume").json()["job_id"]
    done = wait(api, resumed)
    assert (done["state"], done["error"]["code"]) == ("failed", "disk_full"), done
    assert [c["id"] for c in listed(api, resumed)] == ["00000", "00001", "00002", "00003"]
    assert summary(api)["state"] == "failed"
    # a half-written image is never listed, nor a half-written line read
    cache = next((tmp_path / "workspace" / "p" / "cache" / "datasets").glob("[0-9a-f]*"))
    (cache / "00004").mkdir()
    (cache / "00004" / "rgb.png").write_bytes(b"half")
    (cache / ".work-1-x").mkdir()
    journal = tmp_path / "workspace" / "p" / "outputs" / resumed / "chips.jsonl"
    with journal.open("ab") as out:
        out.write(b'{"chip": {"id": "00005", "state": "ma')
    assert len(listed(api, resumed)) == 4


def test_wp24g2_3_resume_renders_none_again_also_when_the_document_has_changed(
    api: httpx.Client,
    monkeypatch: pytest.MonkeyPatch,
    release: Callable[..., Path],
    tmp_path: Path,
) -> None:
    release(3)
    save(api, "cars", document())
    job = submit(api)
    until_listed(api, job, 3)
    assert api.post(f"/jobs/{job}/dataset/resume").json()["code"] == "job_not_finished"
    api.post(f"/jobs/{job}/cancel")
    wait(api, job)
    assert len(renders(tmp_path)) == 3
    save(api, "cars", document(6, seed=999))
    assert summary(api)["changed"] is True
    monkeypatch.delenv("ORSS_FAKE_HOLD")
    accepted = api.post(f"/jobs/{job}/dataset/resume")
    assert accepted.status_code == 202, accepted.text
    again = accepted.json()
    assert again["inputs"] == api.get(f"/jobs/{job}").json()["inputs"]  # that revision
    assert wait(api, again["job_id"])["state"] == "succeeded"
    assert (len(renders(tmp_path)), len(set(renders(tmp_path)))) == (6, 6)
    states = [c["state"] for c in listed(api, again["job_id"])]
    assert states == ["reused"] * 3 + ["made"] * 3
    assert all(c["seconds"] is not None for c in listed(api, again["job_id"]))
    assert check_dataset(output(tmp_path, again["job_id"]))["fails"] == []


def test_wp24g2_3_the_same_document_gives_the_same_images_however_it_was_built(
    api: httpx.Client,
    monkeypatch: pytest.MonkeyPatch,
    release: Callable[..., Path],
    tmp_path: Path,
) -> None:
    save(api, "cars", document())
    through = submit(api)
    assert wait(api, through)["state"] == "succeeded"
    wanted = values(output(tmp_path, through))
    # another order: two images are lost from the cache and made again after the others
    cache = next((tmp_path / "workspace" / "p" / "cache" / "datasets").glob("[0-9a-f]*"))
    for gone in ("00004", "00001"):
        for path in (cache / gone).iterdir():
            path.unlink()
        (cache / gone).rmdir()
    reordered = submit(api)
    assert wait(api, reordered)["state"] == "succeeded"
    assert values(output(tmp_path, reordered)) == wanted
    # paused and resumed, from an empty cache
    assert api.delete("/projects/p/datasets/cars").status_code == 200
    gate = release(2)
    save(api, "cars", document())
    paused = submit(api)
    until_listed(api, paused, 2)
    api.post(f"/jobs/{paused}/cancel")
    wait(api, paused)
    gate.touch()
    monkeypatch.delenv("ORSS_FAKE_HOLD")
    resumed = api.post(f"/jobs/{paused}/dataset/resume").json()["job_id"]
    assert wait(api, resumed)["state"] == "succeeded"
    assert values(output(tmp_path, resumed)) == wanted


def test_wp24g2_4_finishing_early_gives_a_set_that_passes_the_check(
    api: httpx.Client,
    monkeypatch: pytest.MonkeyPatch,
    release: Callable[..., Path],
    tmp_path: Path,
) -> None:
    release(0)
    save(api, "cars", document(8))
    none = submit(api)
    wait(api, none, "running")
    api.post(f"/jobs/{none}/cancel")
    wait(api, none)
    refused = api.post(f"/jobs/{none}/dataset/resume", json={"made_only": True})
    assert (refused.status_code, refused.json()["code"]) == (409, "nothing_made")

    release(5)
    job = api.post(f"/jobs/{none}/dataset/resume").json()["job_id"]
    until_listed(api, job, 5)
    api.post(f"/jobs/{job}/cancel")
    wait(api, job)
    rendered = len(renders(tmp_path))
    accepted = api.post(f"/jobs/{job}/dataset/resume", json={"made_only": True})
    assert accepted.status_code == 202, accepted.text
    finished = accepted.json()["job_id"]
    done = wait(api, finished)
    assert done["state"] == "succeeded", done
    assert len(renders(tmp_path)) == rendered  # nothing was rendered
    report = api.get(f"/jobs/{finished}/dataset").json()
    assert (report["complete"], report["chips"], report["wanted"]) == (True, 5, 5), report
    checked = check_dataset(output(tmp_path, finished))
    assert (checked["complete"], checked["fails"]) == (True, [])
    assert "count: 5" in (output(tmp_path, finished) / "dataset.yaml").read_text()
    assert (summary(api)["state"], summary(api)["count"], summary(api)["made"]) == ("ready", 5, 5)
    assert api.delete("/projects/p/datasets/cars").json()["freed_bytes"] > 0
    assert list((tmp_path / "workspace" / "p" / "outputs").iterdir()) == []


def test_wp24g2_a_finished_set_from_before_the_journal_still_opens(
    api: httpx.Client, tmp_path: Path
) -> None:
    save(api, "cars", document(4))
    job = submit(api)
    assert wait(api, job)["state"] == "succeeded"
    (tmp_path / "workspace" / "p" / "outputs" / job / "chips.jsonl").unlink()
    assert [c["id"] for c in listed(api, job)] == ["00000", "00001", "00002", "00003"]
    assert api.get(f"/jobs/{job}/dataset").json()["complete"] is True
    assert api.get(f"/jobs/{job}/dataset/chips/00000").status_code == 200
    assert api.get(f"/jobs/{job}/dataset/chips/00000/overlay.png").status_code == 200
    assert (summary(api)["state"], summary(api)["made"]) == ("ready", 4)


def test_wp24g2_1_an_image_that_failed_is_listed_as_failed(
    api: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_FAKE_FAIL", "2")
    save(api, "cars", document(4))
    job = submit(api)
    wait(api, job)
    (failed,) = listed(api, job, state="failed")
    assert failed["id"] == "00001"
    assert "stand-in renderer fails" in failed["error"]
    # one of four is more than a tenth, so the build stops there
    assert [c["id"] for c in listed(api, job)] == ["00000", "00001"]
    assert api.get(f"/jobs/{job}/dataset").json()["finishable"] == 1


def test_wp24g2_a_broken_set_is_named_and_a_set_without_a_journal_is_removed(
    api: httpx.Client, tmp_path: Path
) -> None:
    save(api, "cars", document(4))
    job = submit(api)
    assert wait(api, job)["state"] == "succeeded"
    (tmp_path / "workspace" / "p" / "outputs" / job / "chips.jsonl").unlink()
    broken = tmp_path / "workspace" / "p" / "documents" / "datasets" / "broken.yaml"
    broken.write_text("count: [", "utf-8")
    found = api.get("/projects/p/datasets")
    assert found.status_code == 200, found.text
    assert [s["name"] for s in found.json()["datasets"]] == ["cars"]
    assert api.delete("/projects/p/datasets/cars").json()["freed_bytes"] > 0
    cache = tmp_path / "workspace" / "p" / "cache" / "datasets"
    assert [p for p in cache.iterdir() if p.is_dir()] == []


def test_wp24g2_5_a_second_build_waits_and_a_simulation_does_not(
    tmp_path: Path, release: Callable[..., Path]
) -> None:
    gate = release(1)
    registry = OperationRegistry.with_builtins()
    registry.register(STAND_IN)
    workspace = Workspace(tmp_path / "ws", create=True)
    workspace.create("p", "P")
    root = workspace.path("p")
    runner = JobRunner.for_workspace(workspace, registry=registry, max_concurrent=3)
    for name in ("one", "two"):
        save_document(root, "dataset", name, document(3))
    # asked for at once
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(
            lambda n: runner.submit("dataset.build", {"dataset": n}, project="p"), ("one", "two")
        )
    states = sorted(runner.status(j.job_id).state for j in (first, second))
    assert states[0] == "queued"
    assert states[1] in ("running", "starting")
    simulation = runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0.01})
    assert runner.wait(simulation.job_id, 60).status.state == "succeeded"
    assert sorted(runner.status(j.job_id).state for j in (first, second))[0] == "queued"
    gate.touch()
    for job in (first, second):
        deadline = time.monotonic() + WAIT_S
        while not runner.wait(job.job_id, 30).status.is_terminal:
            assert time.monotonic() < deadline
        assert runner.status(job.job_id).state == "succeeded"


def test_wp24g2_the_computer_is_kept_awake_while_a_build_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orss import _os

    started: list[list[str]] = []

    class Helper:
        def __init__(self, command: list[str], **_: Any) -> None:
            started.append(command)

        def terminate(self) -> None:
            started.append(["terminate"])

        def wait(self) -> None:
            pass

    monkeypatch.setattr(_os.sys, "platform", "darwin")
    monkeypatch.setattr(_os.subprocess, "Popen", Helper)
    with _os.stay_awake():
        assert started == [["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]]
    assert started[-1] == ["terminate"]


def test_wp24g2_a_journal_that_is_not_there_or_unfinished_reads_as_empty(tmp_path: Path) -> None:
    assert dataset_view.read_journal(tmp_path / "none").start == {}
    (tmp_path / "j").write_bytes(b'{"start": {"key": "nothex"}}\nrubbish\n{"chip": {"id": "x"}}\n')
    found = dataset_view.read_journal(tmp_path / "j")
    assert (found.key, found.lines) == (None, {})
