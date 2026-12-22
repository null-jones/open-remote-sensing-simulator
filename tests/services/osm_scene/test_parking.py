"""WP-2.10b: car parks of a hand-made map."""

import math
from typing import Any

import pytest
from tests.services.osm_scene.test_builder import Map, valid

from orss.scene.recipes.parking.geometry import overlaps, segment_box
from orss.services.osm_scene import BuilderOptions, BuiltScene


def lot(**tags: str) -> Map:
    made = Map()
    made.box(-25, -10, 25, 10, amenity="parking", **tags)
    made.way([(-40, 0), (40, 0)], highway="service", service="parking_aisle")
    return made


def cars(built: BuiltScene) -> dict[str, Any]:
    return {k: v for k, v in built.document["objects"].items() if k.startswith("park_")}


def strokes(built: BuiltScene) -> list[dict[str, Any]]:
    layers = built.document["materials"]["ground_surface"]["layers"]
    return [
        s for layer in layers if layer["name"].startswith("bay_lines") for s in layer["strokes"]
    ]


def footprint(entry: dict[str, Any]) -> tuple[tuple[float, float], ...]:
    length, width, _ = entry["geometry"]["size_m"]
    x, y, _ = entry["transform"]["translation_m"]
    turn = math.radians(entry["transform"]["rotation_deg"][2])
    ahead = (math.cos(turn) * length / 2, math.sin(turn) * length / 2)
    return segment_box((x - ahead[0], y - ahead[1]), (x + ahead[0], y + ahead[1]), width)


def test_bays_lie_along_the_mapped_aisle_inside_the_outline() -> None:
    built = lot().build()
    valid(built)
    # 50 m of aisle, 2.5 m bays on both sides: at most 40, one pair widened for wheelchairs
    found = cars(built)
    assert 15 <= len(found) <= 40 * 0.5 + 1
    for entry in found.values():
        x, y, _ = entry["transform"]["translation_m"]
        assert abs(x) < 25
        assert 2.9 < abs(y) < 10  # off the 6 m aisle, inside the lot
    boxes = [footprint(entry) for entry in found.values()]
    assert not any(overlaps(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    for stroke in strokes(built):
        for x, y in (stroke["start_m"], stroke["end_m"]):
            assert abs(x) <= 25.01
            assert abs(y) <= 10.01
    assert any("invented, not mapped" in line for line in built.report)
    assert "invented" in built.document["metadata"]["description"]
    provenance = built.document["provenance"]["objects"]
    assert "cars" in provenance[next(iter(found))]["assumed"]


def test_occupancy_capacity_and_switch() -> None:
    all_full = lot().build(options=BuilderOptions(occupancy=1.0))
    empty = lot().build(options=BuilderOptions(occupancy=0.0))
    assert not cars(empty)
    assert strokes(empty)
    limited = lot(capacity="10").build(options=BuilderOptions(occupancy=1.0))
    assert len(cars(limited)) == 10
    assert len(cars(all_full)) > 20
    off = lot().build(options=BuilderOptions(car_parks=False))
    assert not cars(off)
    assert not strokes(off)


def test_without_a_mapped_aisle_rows_follow_the_longest_side() -> None:
    made = Map()
    made.box(-25, -10, 25, 10, amenity="parking")
    built = made.build()
    valid(built)
    assert cars(built)
    assert any("along assumed aisles" in line for line in built.report)


def test_a_building_and_a_hole_keep_bays_clear() -> None:
    made = lot()
    made.box(-25, 3, 0, 10, building="yes")
    built = made.build(options=BuilderOptions(occupancy=1.0))
    for entry in cars(built).values():
        x, y, _ = entry["transform"]["translation_m"]
        assert not (x < -1 and y > 4)


def test_the_same_seed_parks_the_same_cars() -> None:
    assert lot().build(seed=3).document == lot().build(seed=3).document
    assert cars(lot().build(seed=3)) != cars(lot().build(seed=4))


def test_multi_storey_parking_has_no_bays() -> None:
    made = lot(parking="multi-storey")
    built = made.build()
    assert not cars(built)
    assert not strokes(built)


@pytest.mark.parametrize("orientation", ["diagonal", "parallel"])
def test_the_orientation_tag_turns_the_bays(orientation: str) -> None:
    made = lot(orientation=orientation)
    built = made.build(options=BuilderOptions(occupancy=1.0))
    valid(built)
    # the angle to the aisle, which runs east to west
    angles = [
        abs((e["transform"]["rotation_deg"][2] + 90) % 180 - 90) for e in cars(built).values()
    ]
    if orientation == "parallel":
        assert max(angles) <= 4.5  # the recipe turns a car by at most 4 degrees
    else:
        assert any(30 <= a <= 75 for a in angles)
