"""WP-2.4g4: a preview of a set: its first images at few samples, in a folder of its own."""

# ruff: noqa: F811 - the fixtures are imported from the other test modules

import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from tests.api.test_dataset_builds import (
    api,  # noqa: F401
    document,
    listed,
    release,  # noqa: F401
    renders,
    save,
    stand_in,  # noqa: F401
    summary,
    until_listed,
    wait,
)

from orss.factory.draws import draw_scene
from orss.services.dataset_jobs import DATASET_PREVIEW_SPEC, _preview_spec
from orss.services.datasets import load_dataset
from orss.services.jobs.registry import DEFAULT_REGISTRY


@pytest.fixture(autouse=True)
def stand_in_preview() -> Iterator[None]:
    DEFAULT_REGISTRY.register(
        DATASET_PREVIEW_SPEC.model_copy(update={"function": "tests.factory.fake_job:preview"}),
        replace=True,
    )
    yield
    DEFAULT_REGISTRY.register(DATASET_PREVIEW_SPEC, replace=True)


def preview(api: httpx.Client, images: int | None = None, name: str = "cars") -> str:
    parameters: dict[str, object] = {"dataset": name}
    if images is not None:
        parameters["images"] = images
    accepted = api.post(
        "/projects/p/jobs", json={"operation": "dataset.preview", "parameters": parameters}
    )
    assert accepted.status_code == 202, accepted.text
    return str(accepted.json()["job_id"])


def test_wp24g4_1_the_first_picture_opens_before_the_second_is_made(
    api: httpx.Client, release: Callable[..., Path], tmp_path: Path
) -> None:
    gate = release(1)
    save(api, "cars", document(20))
    job = preview(api)
    (first,) = until_listed(api, job, 1)
    assert api.get(f"/jobs/{job}").json()["state"] == "running"
    assert first["id"] == "00000"
    url = f"/jobs/{job}/dataset/chips/00000"
    assert api.get(f"{url}/picture.png", params={"layer": "objects"}).status_code == 200
    assert api.get(url).status_code == 200
    assert api.get(f"/jobs/{job}/dataset/chips/00001").status_code == 404
    assert summary(api)["preview_job_id"] == job
    assert summary(api)["state"] == "draft"  # a preview is no build
    assert api.delete("/projects/p/datasets/cars").json()["code"] == "project_busy"
    assert api.post(f"/jobs/{job}/dataset/resume").json()["code"] == "invalid_request"
    gate.touch()
    assert wait(api, job)["state"] == "succeeded"
    assert len(listed(api, job)) == 4  # four unless asked otherwise
    report = api.get(f"/jobs/{job}/dataset")
    assert (report.status_code, report.json()["chips"]) == (200, 4), report.text
    # the images are the preview's own: the build renders them again
    assert list((tmp_path / "workspace" / "p" / "outputs" / job / "cache").iterdir())
    built = api.post(
        "/projects/p/jobs",
        json={"operation": "dataset.build", "parameters": {"dataset": "cars"}},
    ).json()["job_id"]
    api.post(f"/jobs/{built}/cancel")


def test_wp24g4_2_a_preview_draws_the_sets_own_first_scenes() -> None:
    spec = load_dataset(json.dumps(document(20)).encode())
    few = _preview_spec(spec, 4)
    assert (few.count, few.samples_per_pixel.car_park, few.samples_per_pixel.lawn) == (4, 16, 16)
    for number in range(4):
        full, mine = draw_scene(spec, number), draw_scene(few, number)
        assert mine == replace(full, samples_per_pixel=16)
    assert _preview_spec(spec.model_copy(update={"count": 2}), 4).count == 2


def test_wp24g4_3_a_new_preview_removes_the_last_ones_files(
    api: httpx.Client, tmp_path: Path
) -> None:
    save(api, "cars", document(20))
    save(api, "vans", document(20, seed=2))
    other = preview(api, 2, "vans")
    first = preview(api, 2)
    for job in (other, first):
        assert wait(api, job)["state"] == "succeeded"
    second = preview(api, 2)
    assert wait(api, second)["state"] == "succeeded"
    outputs = tmp_path / "workspace" / "p" / "outputs"
    assert sorted(p.name for p in outputs.iterdir()) == sorted([other, second])
    assert listed(api, first) == []
    assert api.get(f"/jobs/{first}/dataset/chips/00000/picture.png").status_code == 404
    assert len(listed(api, second)) == 2
    assert summary(api)["preview_job_id"] == second
    assert len(renders(tmp_path)) == 6
    assert api.delete("/projects/p/datasets/cars").status_code == 200
    assert [p.name for p in outputs.iterdir()] == [other]
