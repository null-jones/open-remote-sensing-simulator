"""Hand-worked depths, shapes and limits."""

import math
from pathlib import Path

import numpy as np
import pytest
from helpers import at, box, check, codes, cylinder, message, scene, sensor, sphere

from orss.scene.scatter import expand_scatter
from orss.services.geometry import check_geometry, pairs
from orss.services.geometry.instances import instances_of


def depth(a: tuple[object, ...], b: tuple[object, ...]) -> float:
    items = instances_of(scene({"a": a, "b": b}), {})  # type: ignore[dict-item]
    i, j, _ = pairs.near_pairs(items, 1.0)
    assert len(i) == 1
    return float(pairs.depths(items, i, j, 1.0)[0])


def test_axis_aligned_boxes() -> None:
    a = (box(4, 4, 4), at(0, 0, 2), "x")
    assert depth(a, (box(4, 4, 4), at(3, 0, 2), "x")) == pytest.approx(1.0)
    assert depth(a, (box(4, 4, 4), at(4, 0, 2), "x")) == pytest.approx(0.0, abs=1e-12)
    # A 1 m box in the middle must travel 2.5 m to get out of the 4 m one.
    assert depth(a, (box(1, 1, 1), at(0, 0, 2), "x")) == pytest.approx(2.5)


def test_a_box_turned_45_degrees_beside_another() -> None:
    a = (box(2, 2, 2), at(0, 0, 1), "x")
    half_diagonal = math.sqrt(2)
    for gap, want in ((0.3, -0.3), (-0.3, 0.3)):
        other = (box(2, 2, 2), at(1 + half_diagonal + gap, 0, 1, rz=45), "x")
        assert depth(a, other) == pytest.approx(want, abs=1e-9)


def test_spheres_and_upright_cylinders_are_round() -> None:
    d = 2.0 / math.sqrt(2)
    a, b = (sphere(1), at(0, 0, 1), "x"), (sphere(1), at(d, d, 1), "x")
    assert depth(a, b) == pytest.approx(0.0, abs=1e-12)  # the boxes overlap, the balls touch
    c, e = (cylinder(1, 2), at(0, 0, 1), "x"), (cylinder(1, 2), at(1.5, 0, 1), "x")
    assert depth(c, e) == pytest.approx(0.5)


def test_cylinder_extent_lying_down_and_tilted() -> None:
    items = instances_of(
        scene(
            {
                "lying": (cylinder(2, 6), at(0, 0, 2, rx=90), "x"),
                "tilted": (cylinder(1, 4), at(10, 0, 5, rx=45), "x"),
            }
        ),
        {},
    )
    np.testing.assert_allclose(items.extent[0], [2, 3, 2], atol=1e-12)
    s = math.sqrt(0.5)
    np.testing.assert_allclose(items.extent[1], [1, 2 * s + s, 2 * s + s], atol=1e-12)


def test_scale_applies_along_the_objects_own_axes() -> None:
    built = scene({"a": (box(2, 4, 6), at(0, 0, 3, rz=90), "x")})
    scaled = built.model_dump(mode="json", exclude_none=True)
    scaled["objects"]["a"]["transform"]["scale"] = [3, 1, 1]
    items = instances_of(type(built).model_validate(scaled), {})
    np.testing.assert_allclose(items.extent[0], [2, 3, 3], atol=1e-12)


def test_meshes_use_their_bounds_and_say_so(tmp_path: Path) -> None:
    built = scene(
        {"m": ({"type": "mesh", "path": "a.obj"}, at(0, 0, 0), "x")},
    )
    report = check_geometry(built, mesh_bounds={"a.obj": ((-1, -1, -0.5), (1, 1, 1))})
    assert codes(report) == ["partly_below_ground"]
    assert any("bounding box" in n for n in report.notes)
    unknown = check_geometry(built, sensor=sensor())
    assert unknown.counts.total == 0
    assert any("unknown size" in n for n in unknown.notes)


def test_a_pile_of_objects_is_checked_in_part(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pairs, "MAX_CANDIDATES", 1000)
    pile = {f"o{k:04d}": (box(2, 2, 2), at(0, 0, 1), "x") for k in range(2000)}
    report = check(pile)
    assert "objects_overlap" in codes(report)
    assert any("first" in n and "of 2000" in n for n in report.notes)


def scattered(spill_m: float) -> object:
    built = scene({}).model_dump(mode="json", exclude_none=True)
    built["scatter"] = {
        "rocks": {
            "count": 60,
            "region": {"type": "rectangle", "size_m": [spill_m, 40]},
            "choices": [{"geometry": box(2, 2, 2), "material": "m", "semantic_class": "rock"}],
        }
    }
    return type(scene({})).model_validate(built)


def test_scatter_spilling_a_little_is_context_but_mostly_outside_is_a_mistake() -> None:
    little, much = scattered(130.0), scattered(900.0)
    report = check_geometry(little, sensor=sensor())  # type: ignore[arg-type]
    assert report.counts.out_of_view > 0
    assert codes(report) == []
    report = check_geometry(much, sensor=sensor())  # type: ignore[arg-type]
    assert "out_of_view" in codes(report)
    assert "rocks-" in message(report, "out_of_view")
    expanded = expand_scatter(much)  # type: ignore[arg-type]
    again = check_geometry(expanded, sensor=sensor(), scatter_ids=("rocks",))
    assert again.counts == report.counts
    assert codes(again) == codes(report)
