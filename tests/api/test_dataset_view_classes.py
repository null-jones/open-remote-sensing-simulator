"""The build view's classes (WP-2.4g4 with WP-2.13k's new ones): every class has a colour of its
own, names come from the document's categories, and car parks list trucks."""

# ruff: noqa: F811 - the fixtures are imported from the other test modules

import itertools
import json
import math
from pathlib import Path

import httpx
from tests.api.test_dataset_builds import (
    api,  # noqa: F401
    document,
    save,
    stand_in,  # noqa: F401
    submit,
    wait,
)

from orss.factory.labels import CLASSES, INSTANCE_CLASSES, SURFACES
from orss.services.dataset_view import _COLOURS

# apart in RGB: the two closest of the first ten, which were chosen by eye, are 70 apart
_APART = 60.0


def test_every_class_and_surface_has_a_colour_of_its_own() -> None:
    assert len(_COLOURS) >= max(len(CLASSES), len(SURFACES))
    background = (0, 0, 0)
    for one, other in itertools.combinations((*_COLOURS, background), 2):
        assert math.dist(one, other) >= _APART, (one, other)


def test_objects_are_named_by_the_categories_of_their_image(
    api: httpx.Client, tmp_path: Path
) -> None:
    save(api, "cars", document(2))
    job = submit(api)
    assert wait(api, job)["state"] == "succeeded"
    names = ("vehicle", "truck", "container")
    categories = [{"id": i, "name": n} for i, n in enumerate(INSTANCE_CLASSES, 1)]
    for path in tmp_path.glob("**/00000/annotations.json"):
        found = json.loads(path.read_text("utf-8"))
        box = {"bbox": [1, 2, 3, 4], "inside_fraction": 1.0, "iscrowd": 0, "truncated": False}
        found["annotations"] = [
            {**box, "instance_id": i, "category_id": INSTANCE_CLASSES.index(n) + 1}
            for i, n in enumerate(names, 1)
        ]
        found["categories"] = categories
        path.write_text(json.dumps(found), "utf-8")
    url = f"/jobs/{job}/dataset/chips"
    detail = api.get(f"{url}/00000").json()
    assert [o["class"] for o in detail["objects_list"]] == list(names)
    assert detail["objects"] == dict.fromkeys(names, 1)
    trucks = api.get(url, params={"class": "truck"}).json()
    assert trucks["chip_ids"] == ["00000"]
    counts = {c["id"]: c for c in api.get(f"/jobs/{job}/dataset").json()["classes"]}
    for name in names:
        assert sum(counts[name]["objects"].values()) >= 1, name
    assert sum(counts["truck"]["objects"].values()) == 1


def test_car_parks_list_trucks_with_boxes(api: httpx.Client) -> None:
    found = api.get("/dataset-kinds")
    assert found.status_code == 200, found.text
    (cars,) = [k for k in found.json() if k["id"] == "car-parks"]
    assert {c["id"] for c in cars["classes"] if c["boxes"]} == {"vehicle", "truck"}
