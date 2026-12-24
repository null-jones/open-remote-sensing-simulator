"""WP-2.4g6: why a set's build ended early, and how many images finishing it would keep; with a
stand-in renderer in real worker processes."""

import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.api.test_dataset_builds import ROOT, api, document, save, stand_in, submit, wait

__all__ = ["api", "stand_in"]  # fixtures


def one(api: httpx.Client) -> dict[str, Any]:
    found = api.get("/projects/p/datasets").json()["datasets"]
    return found[0]  # type: ignore[no-any-return]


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
    (tmp_path / "hook").mkdir()
    (tmp_path / "hook" / "sitecustomize.py").write_text(
        "import shutil\n"
        "_usage = shutil.disk_usage\n"
        "def usage(path):\n"
        "    found = _usage(path)\n"
        "    full = __import__('os').path.exists(__import__('os').environ['FULL'])\n"
        "    return found._replace(free=1000) if full else found\n"
        "shutil.disk_usage = usage\n"
    )
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path / 'hook'}{os.pathsep}{ROOT}")
    monkeypatch.setenv("FULL", str(tmp_path / "full"))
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
