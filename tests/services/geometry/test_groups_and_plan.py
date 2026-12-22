"""Groups of objects, the overlap advice, and a plan whose labels hide nothing."""

import io
import itertools
import re
from typing import Any

import pytest
from helpers import at, box, check, codes, message, scene, sensor
from PIL import Image
from pydantic import ValidationError

from orss.errors import InvalidSurfaceParameterError
from orss.scene.layered import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.services.geometry import GeometryReport, check_geometry
from orss.services.geometry.camera import Camera
from orss.services.geometry.instances import instances_of
from orss.services.geometry.plan import SMALL_PX, Box, PlanLayout, _compose, draw_plan
from orss.services.specs.acquisition import effective_acquisition

Objects = dict[str, tuple[dict[str, Any], dict[str, Any], str]]

HULL = (box(10, 3, 2), at(0, 0, 1), "boat")
BOW = (box(3, 3, 2), at(5.5, 0, 1), "boat")


def grouped(objects: Objects, groups: dict[str, str]) -> dict[str, Any]:
    """The raw scene of ``objects`` with some of them grouped."""
    data = scene(objects).model_dump(mode="json")
    firsts: dict[str, int] = {}
    for name, group in groups.items():
        obj = data["objects"][name]
        obj["group"] = group
        obj["instance_id"] = firsts.setdefault(group, obj["instance_id"])
    return data


def report_of(data: dict[str, Any]) -> GeometryReport:
    return check_geometry(SceneSpec.model_validate(data), sensor=sensor())


def test_parts_of_a_group_may_overlap_and_are_one_thing() -> None:
    objects = {"bow": BOW, "hull": HULL}
    assert codes(check(objects)) == ["objects_overlap"]
    report = report_of(grouped(objects, {"bow": "boat_1", "hull": "boat_1"}))
    assert codes(report) == []
    assert report.counts.total == 1
    assert report.counts.in_view == 1


def test_a_group_is_named_once_and_a_part_within_it() -> None:
    objects = {"bow": BOW, "hull": HULL, "crate": (box(2, 2, 2), at(-4, 0, 1), "crate")}
    report = report_of(grouped(objects, {"bow": "boat_1", "hull": "boat_1"}))
    (problem,) = report.problems
    assert problem.count == 1
    assert set(problem.objects) == {"boat_1", "crate"}
    assert "boat_1 (part hull)" in problem.message
    assert "move crate" in problem.message  # the smaller of the two


def test_the_advised_move_parts_the_pair() -> None:
    car = box(4.5, 1.8, 1.5)
    objects = {"a": (car, at(0, 0, 0.75), "vehicle"), "b": (car, at(0.5, 0.4, 0.75), "vehicle")}
    text = message(check(objects), "objects_overlap")
    found = re.search(
        r"move (\w) ([\d.]+) m (\w+) \(translation_m (x|y) ([-\d.]+) to ([-\d.]+)", text
    )
    assert found is not None
    name, distance, word, axis, before, after = found.groups()
    assert abs(float(after) - float(before)) == pytest.approx(float(distance))
    assert word in ("north", "south", "east", "west")
    geometry, transform, label = objects[name]
    moved = list(transform["translation_m"])
    moved["xy".index(axis)] = float(after)
    objects[name] = (geometry, {**transform, "translation_m": moved}, label)
    assert codes(check(objects)) == []


@pytest.mark.parametrize(
    ("change", "path"),
    [
        ({"instance_id": 9}, "instance_id"),
        ({"semantic_class": "car"}, "semantic_class"),
    ],
)
def test_a_group_has_one_label_and_one_class(change: dict[str, Any], path: str) -> None:
    data = grouped({"bow": BOW, "hull": HULL}, {"bow": "g", "hull": "g"})
    data["objects"]["hull"].update(change)
    with pytest.raises(ValidationError, match=f"/objects/hull/{path}|one thing"):
        SceneSpec.model_validate(data)


def test_instance_ids_are_shared_only_within_a_group() -> None:
    data = grouped({"bow": BOW, "hull": HULL}, {})
    data["objects"]["hull"]["instance_id"] = data["objects"]["bow"]["instance_id"]
    with pytest.raises(ValidationError, match="same group"):
        SceneSpec.model_validate(data)


def test_a_group_cannot_take_the_name_of_an_object_outside_it() -> None:
    data = grouped({"bow": BOW, "hull": HULL}, {"bow": "hull"})
    with pytest.raises(ValidationError, match="outside the group"):
        SceneSpec.model_validate(data)


def test_objects_partly_in_view_are_named_and_the_rest_counted() -> None:
    # The image is 100 m square, so its east edge is at x = 50.
    built = scene(
        {f"slab_{k}": (box(6, 6, 1), at(50, -40 + 12 * k, 0.5), "slab") for k in range(7)}
    )
    counts = check_geometry(built, sensor=sensor()).counts
    assert counts.partly_in_view == 7
    assert counts.partly_in_view_names[:2] == ("slab_0", "slab_1")


def test_members_of_a_group_keep_their_own_surfaces() -> None:
    data = grouped({"bow": BOW, "hull": HULL}, {"bow": "g", "hull": "g"})
    data["materials"] = {
        "worn": {
            "type": "layered",
            "base": {"material": "m"},
            "layers": [
                {"type": "noise", "name": "grit", "material": "g", "coverage": 0.2,
                 "scales_m": [1]}
            ],
        },
        "m": {"reflectance": 0.2},
        "g": {"reflectance": 0.3},
    }  # fmt: skip
    data["objects"]["hull"]["material"] = "worn"
    built = SceneSpec.model_validate(data)
    compiled = compile_scene(built)
    instance = built.objects["hull"].instance_id
    hull = compiled.surface(instance, object_id="hull")
    bow = compiled.surface(instance, object_id="bow")
    assert len(hull.indices) == 2
    assert len(bow.indices) == 1
    with pytest.raises(InvalidSurfaceParameterError, match="group"):
        compiled.surface(instance)
    _, layout, report = layout_of(built)
    assert list(layout.things) == ["g"]
    assert codes(report) == []


# ------------------------------------------------------------------------------ the plan


def layout_of(built: SceneSpec) -> tuple[Image.Image, PlanLayout, GeometryReport]:
    camera_spec = sensor()
    report = check_geometry(built, sensor=camera_spec)
    camera = Camera.of(camera_spec, effective_acquisition(None, built, camera_spec))
    canvas, layout = _compose(instances_of(built, {}), camera, (40.0, 90.0), report, "water")
    return canvas, layout, report


def overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def dense() -> SceneSpec:
    """48 small crates, 48 buried ones between them, and pairs of overlapping towers."""
    objects: Objects = {}
    for i, j in itertools.product(range(8), range(6)):
        objects[f"crate_{i}_{j}"] = (box(1, 1, 1), at(-30 + 3 * i, -20 + 3 * j, 0.5), "crate")
        objects[f"sunk_{i}_{j}"] = (
            box(1.2, 1.2, 1.2),
            at(-28.5 + 3 * i, -18.5 + 3 * j, -0.3),
            "vehicle",
        )
    for k in range(6):
        objects[f"tower_{k}"] = (box(4, 4, 6 + k), at(8 + 7 * k, 15, (6 + k) / 2), "building")
        objects[f"block_{k}"] = (box(4, 4, 2), at(9 + 7 * k, 16, 1), "building")
    return scene(objects)


def test_dense_labels_never_overlap_each_other_or_cover_small_objects() -> None:
    _, layout, report = layout_of(dense())
    assert len(report.flagged) >= 40
    assert len(layout.markers) == len(report.flagged) >= 40
    assert layout.unplaced == ()
    assert len(layout.small) >= 90
    labels = [*layout.markers.items(), *layout.heights.items()]
    for (_, a), (_, b) in itertools.combinations(labels, 2):
        assert not overlap(a, b)
    for owner, label in labels:
        assert not [n for n, b in layout.small.items() if n != owner and overlap(label, b)]
        assert 0 <= label[0] < label[2] <= 800
        assert 0 <= label[1] < label[3] <= 800
    # A problem number never sits on the object it numbers either, when that one is small.
    for name, label in layout.markers.items():
        if name in layout.small:
            assert not overlap(label, layout.small[name])
    assert all(max(b[2] - b[0], b[3] - b[1]) < SMALL_PX for b in layout.small.values())


def test_the_ground_has_its_colour_and_tall_and_stacked_things_their_heights() -> None:
    built = scene(
        {
            "tower": (box(12, 12, 20), at(20, 20, 10), "building"),
            "base": (box(12, 5, 2.6), at(-20, 0, 1.3), "container"),
            "top": (box(12, 5, 2.6), at(-20, 0, 3.9), "container"),
            "low": (box(8, 4, 1.5), at(20, -20, 0.75), "vehicle"),
        }
    )
    canvas, layout, _ = layout_of(built)
    assert canvas.getpixel((150, 650)) == (190, 219, 240)  # water inside the footprint
    assert set(layout.heights) == {"tower", "top"}  # not the low one, nor the covered base


def test_alike_neighbours_share_one_height_label() -> None:
    built = scene(
        {
            f"can_{i}_{j}": (box(6, 2.5, 4), at(-10 + 7 * i, 4 * j, 2), "container")
            for i in range(4)
            for j in range(3)
        }
    )
    _, layout, _ = layout_of(built)
    assert len(layout.heights) == 1
    (label,) = layout.heights.values()
    assert not [b for b in layout.things.values() if overlap(label, b)]


def test_a_group_is_drawn_as_one_shape() -> None:
    data = grouped({"bow": BOW, "hull": HULL}, {"bow": "g", "hull": "g"})
    canvas, layout, _ = layout_of(SceneSpec.model_validate(data))
    assert list(layout.things) == ["g"]
    left, top, right, bottom = layout.things["g"]
    # Where the hull ends inside the bow there is no outline: one colour runs through.
    scale = (right - left) / 12  # the group spans 12 m east to west
    seam = (int(left + 10 * scale), int((top + bottom) / 2))
    assert {canvas.getpixel((seam[0] + d, seam[1])) for d in (-2, -1, 0, 1, 2)} == {(0, 114, 178)}


def test_the_plan_of_the_dense_scene_stays_small() -> None:
    built = dense()
    camera_spec = sensor()
    camera = Camera.of(camera_spec, effective_acquisition(None, built, camera_spec))
    report = check_geometry(built, sensor=camera_spec)
    data = draw_plan(instances_of(built, {}), camera, None, report, "sand")
    assert len(data) <= 200_000
    assert Image.open(io.BytesIO(data)).size == (1140, 800)
