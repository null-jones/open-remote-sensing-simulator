"""WP-2.18a: export over HTTP: what there is, writing now or as a job, downloading, showing."""

import io
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pytest
import tifffile
from apihelpers import Server, cube_layer, mask_layer, write_product

import orss.services.export as export_service

CUBE = np.random.default_rng(1).uniform(0.0, 1.0, (24, 32, 6)).astype(np.float32)
URL = "/projects/survey/products/job-1~cube.zarr/export"


@pytest.fixture(autouse=True)
def outputs(server: Server, project: str) -> Path:
    directory = server.workspace / "survey" / "outputs"
    mask = np.zeros(CUBE.shape[:2], dtype=np.int16)
    write_product(directory / "job-1", "cube.zarr", cube_layer(CUBE), mask_layer(mask))
    return directory


def downloaded(client: httpx.Client, export_id: str) -> tuple[str, bytes]:
    answer = client.get(f"/projects/survey/exports/{export_id}/download")
    assert answer.status_code == 200, answer.text
    return answer.headers["content-disposition"], answer.content


def test_options_say_the_size_and_a_small_export_is_written_at_once_and_downloaded(
    client: httpx.Client,
) -> None:
    offered = client.get(URL).json()
    assert offered["cubes"][0]["bytes"] == CUBE.nbytes
    assert offered["label_layers"] == ["class_mask"]
    assert offered["georeferenced"] is False
    assert offered["can_show"] is True

    made = client.post(URL, json={"format": "geotiff"}).json()
    assert made["job_id"] is None
    disposition, content = downloaded(client, made["result"]["export_id"])
    assert disposition.startswith("attachment")
    assert ".tif" in disposition
    np.testing.assert_array_equal(tifffile.imread(io.BytesIO(content)), CUBE)

    made = client.post(URL, json={"format": "envi", "labels": True}).json()["result"]
    disposition, content = downloaded(client, made["export_id"])
    assert ".zip" in disposition
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        raw = np.frombuffer(archive.read(f"{made['export_id']}/radiance.img"), "<f4")
    np.testing.assert_array_equal(raw.reshape(24, 6, 32).transpose(0, 2, 1), CUBE)


def test_a_large_export_is_a_job_with_the_same_result(
    client: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export_service, "JOB_BYTES", 100)
    started = client.post(URL, json={"format": "envi"}).json()
    assert started["result"] is None
    for _ in range(600):
        status = client.get(f"/jobs/{started['job_id']}").json()
        if status["state"] not in ("queued", "starting", "running"):
            break
        time.sleep(0.05)
    assert status["state"] == "succeeded", status
    assert status["progress"]["fraction"] == 1
    result = client.get(f"/jobs/{started['job_id']}/result").json()["result"]
    assert "radiance.img" in [f["name"] for f in result["files"]]
    _, content = downloaded(client, result["export_id"])
    assert content[:2] == b"PK"


def test_refusals(client: httpx.Client) -> None:
    for body in ({"format": "tiff"}, {"layer": "nothing"}, {"layer": None}, {"path": "elsewhere"}):
        assert client.post(URL, json=body).status_code in (400, 422), body
    for name in ("..%2F..", "never", "A"):
        answer = client.get(f"/projects/survey/exports/{name}/download")
        assert answer.status_code in (400, 404, 422), (name, answer.status_code)
    assert client.post("/projects/survey/exports/never/show").status_code == 404


def test_a_server_that_asks_for_a_token_shows_no_folders(
    start_server: Callable[..., Server], tmp_path: Path
) -> None:
    other = start_server(token="t" * 32, workspace=tmp_path / "other")
    headers = {"Authorization": "Bearer " + "t" * 32}
    with other.client(base_url=other.url + "/api/v1", headers=headers) as client:
        assert client.post("/projects", json={"slug": "far", "name": "Far"}).status_code == 201
        assert client.post("/projects/far/exports/any/show").status_code == 403


def test_a_server_that_asks_for_a_token_offers_no_show(
    start_server: Callable[..., Server], tmp_path: Path
) -> None:
    other = start_server(token="t" * 32, workspace=tmp_path / "far")
    headers = {"Authorization": "Bearer " + "t" * 32}
    with other.client(base_url=other.url + "/api/v1", headers=headers) as client:
        assert client.post("/projects", json={"slug": "survey", "name": "S"}).status_code == 201
        job = tmp_path / "far" / "survey" / "outputs" / "job-1"
        write_product(job, "cube.zarr", cube_layer(CUBE))
        assert client.get(URL).json()["can_show"] is False
