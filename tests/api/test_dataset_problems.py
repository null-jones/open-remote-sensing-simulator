"""WP-2.4g6: why a set's build ended early, and how many images finishing it would keep; with a
stand-in renderer in real worker processes."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.api.test_dataset_builds import (
    ROOT,
    api,
    document,
    release,
    renders,
    save,
    stand_in,
    submit,
    wait,
)

__all__ = ["api", "release", "stand_in"]  # fixtures


def one(api: httpx.Client, name: str = "cars") -> dict[str, Any]:
    found = api.get("/projects/p/datasets").json()["datasets"]
    return next(s for s in found if s["name"] == name)  # type: ignore[no-any-return]


def fillable_disk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """In the server and its workers no disk is free while the returned file is there."""
    (tmp_path / "hook").mkdir()
    (tmp_path / "hook" / "sitecustomize.py").write_text(
        "import os, shutil\n"
        "_usage = shutil.disk_usage\n"
        "def usage(path):\n"
        "    found = _usage(path)\n"
        "    full = os.path.exists(os.environ['FULL'])\n"
        "    return found._replace(free=1000) if full else found\n"
        "shutil.disk_usage = usage\n"
    )
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path / 'hook'}{os.pathsep}{ROOT}")
    monkeypatch.setenv("FULL", str(tmp_path / "full"))
    return tmp_path / "full"


def test_wp24g6_a_full_disk_is_named_and_what_was_made_can_be_finished(
    api: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_FAKE_DISK_FULL_AFTER", "3")
    save(api, "cars", document(6))
    wait(api, submit(api))
    found = one(api)
    assert (found["state"], found["made"], found["finishable"]) == ("failed", 3, 3)
    assert found["problem"]["cause"] == "disk_full"


def test_wp24g6_the_most_frequent_error_of_failed_images_is_the_cause(
    api: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_FAKE_FAIL", "2")
    save(api, "cars", document(20))
    wait(api, submit(api))
    found = one(api)
    assert (found["state"], found["made"], found["finishable"]) == ("failed", 19, 1)
    assert found["problem"] == {
        "cause": "images_failed",
        "detail": "the stand-in renderer fails here",
        "failed": 1,
    }


def test_wp24g6_an_image_that_fails_on_a_full_disk_is_not_the_images_fault(
    api: httpx.Client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # free space runs out while an image is made, and what met it gives no errno
    fillable_disk(monkeypatch, tmp_path)
    monkeypatch.setenv("ORSS_FAKE_FILL", str(tmp_path / "full"))
    save(api, "cars", document(6))
    wait(api, submit(api))
    found = one(api)
    assert (found["state"], found["problem"]["cause"], found["problem"]["failed"]) == (
        "failed",
        "disk_full",
        0,
    )


def test_wp24g6_a_finished_set_has_no_problem(api: httpx.Client) -> None:
    save(api, "cars", document(3))
    wait(api, submit(api))
    found = one(api)
    assert (found["state"], found["problem"], found["finishable"]) == ("ready", None, 3)


def test_wp24g6_resume_on_a_still_full_disk_says_disk_full_and_keeps_the_images(
    api: httpx.Client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    full = fillable_disk(monkeypatch, tmp_path)
    monkeypatch.setenv("ORSS_FAKE_DISK_FULL_AFTER", "3")
    save(api, "cars", document(6))
    first = submit(api)
    wait(api, first)
    full.touch()
    again = api.post(f"/jobs/{first}/dataset/resume").json()["job_id"]
    assert wait(api, again)["error"]["code"] == "disk_full"
    found = one(api)
    assert (found["problem"]["cause"], found["made"]) == ("disk_full", 3), found


def test_wp24g6_a_set_finished_early_has_changed_and_can_be_made_whole(
    api: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_FAKE_DISK_FULL_AFTER", "3")
    save(api, "cars", document(6))
    first = submit(api)
    wait(api, first)
    finished = api.post(f"/jobs/{first}/dataset/resume", json={"made_only": True})
    wait(api, finished.json()["job_id"])
    found = one(api)
    assert (found["state"], found["count"], found["changed"]) == ("ready", 3, True), found


def test_wp24g6_removing_a_set_keeps_the_images_another_set_uses(
    api: httpx.Client, tmp_path: Path
) -> None:
    for name in ("cars", "same"):
        save(api, name, document(4))
        wait(api, submit(api, name))
    assert len(renders(tmp_path)) == 4  # the second set took the first one's images
    assert api.delete("/projects/p/datasets/cars").status_code == 200
    wait(api, submit(api, "same"))
    assert len(renders(tmp_path)) == 4, "the kept images were removed with the other set"


def test_wp24g6_a_set_waits_for_a_set_of_the_same_name_in_another_project(
    api: httpx.Client, release: Callable[..., Path]
) -> None:
    release(0)
    assert api.post("/projects", json={"slug": "q", "name": "Q"}).status_code == 201
    body = {"content": document(4), "base_revision": None}
    assert api.put("/projects/q/documents/dataset/cars", json=body).status_code in (200, 201)
    save(api, "cars", document(4))
    other = api.post(
        "/projects/q/jobs", json={"operation": "dataset.build", "parameters": {"dataset": "cars"}}
    ).json()["job_id"]
    wait(api, other, "running")
    waits = api.get("/projects/p/datasets/cars/plan").json()["waits_for"]
    assert waits
    assert (waits["project"], waits["dataset"], waits["job_id"]) == ("q", "cars", other)
    api.post(f"/jobs/{other}/cancel")
    wait(api, other)
