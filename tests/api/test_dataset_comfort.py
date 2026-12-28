"""WP-2.4g7: quality, the folder of a finished set, the time a preview has left and boxes that
stay sharp; with a stand-in renderer in real worker processes."""

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from tests.api.test_dataset_builds import api, document, release, save, stand_in, submit, wait
from tests.api.test_dataset_preview import preview, stand_in_preview
from tests.api.test_dataset_problems import one

from orss.services.dataset_view import _draw

__all__ = ["api", "release", "stand_in", "stand_in_preview"]  # fixtures


def _samples(api: httpx.Client, name: str) -> dict[str, int]:
    at = f"/projects/p/documents/dataset/{name}"
    return api.get(at).json()["data"]["samples_per_pixel"]  # type: ignore[no-any-return]


def test_wp24g7_a_set_can_be_made_of_full_or_quick_quality_and_says_which(
    api: httpx.Client,
) -> None:
    kinds = api.get("/dataset-kinds").json()
    quality = kinds[0]["quality"]
    assert all(k["quality"] == quality for k in kinds)
    assert quality["full"]["car_park"] == 192
    assert all(quality["quick"][r] < n for r, n in quality["full"].items())
    for name, asked in (("full", "full"), ("quick", "quick"), ("plain", None)):
        body = {"kind": "car-parks", "name": name} | ({"quality": asked} if asked else {})
        found = api.post("/projects/p/datasets", json=body).json()
        assert found["quality"] == asked
    assert _samples(api, "full") == quality["full"]
    assert _samples(api, "quick") == quality["quick"]
    # a document's own default is as it was, and is neither choice
    assert _samples(api, "plain") == {"car_park": 96, "lawn": 32, "terminal": 32}
    bad = {"kind": "car-parks", "quality": "best"}
    assert api.post("/projects/p/datasets", json=bad).status_code == 422


def test_wp24g7_a_finished_set_gives_its_folder_and_the_quality_it_was_built_with(
    api: httpx.Client,
) -> None:
    spec = document(3)
    spec["samples_per_pixel"] = {"car_park": 32, "lawn": 8, "terminal": 8}
    save(api, "cars", spec)
    assert one(api)["folder"] is None
    wait(api, submit(api))
    found = one(api)
    assert (Path(found["folder"]) / "dataset.json").is_file()
    assert found["quality"] == "quick"
    changed = {"samples_per_pixel": {"car_park": 192, "lawn": 32, "terminal": 32}}
    at = "/projects/p/documents/dataset/cars"
    body = {"patch": changed, "patch_format": "merge_patch", "base_revision": None}
    assert api.patch(at, json=body).status_code == 200
    # what is shown is what was built
    assert (one(api)["quality"], one(api)["changed"]) == ("quick", True)


def test_wp24g7_a_preview_at_work_says_about_how_long_it_still_needs(
    api: httpx.Client, release: Callable[..., Path]
) -> None:
    gate = release(1)
    save(api, "cars", document(6))
    job = preview(api)
    while not (found := one(api))["preview_job_id"]:
        pass
    assert found["preview_left_s"] is not None
    assert found["preview_left_s"] >= 0
    gate.write_text("go")
    wait(api, job)
    assert one(api)["preview_left_s"] is None


def test_wp24g7_a_picture_shown_large_is_smooth_and_its_boxes_are_wider(tmp_path: Path) -> None:
    ground = np.zeros((4, 4, 3), np.uint8)
    ground[::2] = 200
    Image.fromarray(ground).save(tmp_path / "rgb.png")
    Image.fromarray(np.zeros((4, 4), np.uint16)).save(tmp_path / "mask_instance.png")
    box = {"instance_id": 7, "bbox": [1, 1, 2, 2], "iscrowd": 0, "truncated": True}
    (tmp_path / "annotations.json").write_text(json.dumps({"annotations": [box]}))
    plain = np.array(_draw(tmp_path, "none", 512).convert("RGB"))
    # between two rows of the ground there is something between them, not two blocks
    assert len(np.unique(plain[:, 0, 0])) > 2
    boxed = np.array(_draw(tmp_path, "objects", 512).convert("RGB"))
    red = (boxed == (255, 60, 60)).all(axis=2)
    assert red[256, 128:134].tolist() == [True, True, False, False, False, False]


def test_wp218a_a_finished_set_is_checked_from_its_page_and_damage_is_found(
    api: httpx.Client,
) -> None:
    save(api, "cars", document(3))
    job = submit(api)
    wait(api, job)
    found = api.get(f"/jobs/{job}/dataset/check").json()
    assert (found["chips"], found["complete"]) == (3, True)
    folder = Path(one(api)["folder"])
    next(folder.glob("chips/*/rgb.png")).unlink()
    damaged = api.get(f"/jobs/{job}/dataset/check").json()
    assert not damaged["for_release"]
    assert damaged["failed_checks"] > found["failed_checks"]
    assert str(folder) not in json.dumps(damaged)
    assert api.get("/jobs/nojob/dataset/check").status_code == 404
