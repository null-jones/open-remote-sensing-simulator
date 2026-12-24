"""Contact and layouts that are meant must give no warnings: false alarms teach people to
ignore the check."""

import math
from pathlib import Path
from typing import Any

import pytest
from helpers import at, box, check, codes, cylinder, plane, sphere
from tests.example_models import needs_models

from orss.services.geometry import check_run_file

EXAMPLES = sorted(
    p
    for p in (Path(__file__).parents[3] / "examples").glob("*.run.yaml")
    if not needs_models(p.name)
)


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_every_example_run_has_no_geometry_problems(path: Path) -> None:
    result = check_run_file(path)
    assert result.geometry.problems == ()
    assert result.geometry.counts.out_of_view == 0


def test_a_dense_container_yard_touching_stacked_and_jittered() -> None:
    size = box(6.06, 2.44, 2.59)
    objects: dict[str, Any] = {}
    for i in range(12):
        for j in range(16):
            for level in range((i + j) % 4 + 1):
                jitter = 0.01 * ((i * 7 + j) % 3 - 1)
                objects[f"c{i:02d}_{j:02d}_{level}"] = (
                    size,
                    at(
                        i * 6.06 - 33,
                        j * 2.44 - 18 + jitter,
                        1.295 + level * 2.59,
                        rz=180.0 * (level % 2),
                    ),
                    "container",
                )
    report = check(objects, gsd_m=0.25, swath_m=100)
    assert codes(report) == []
    assert report.counts.total == len(objects) > 400


def test_a_street_of_houses_with_pitched_roofs_cars_trees_and_markings() -> None:
    pitch = 35.0
    slope = 4.0 / math.cos(math.radians(pitch))  # half of an 8 m span
    rise = 4.0 * math.tan(math.radians(pitch))
    objects: dict[str, Any] = {
        "road": (plane(90, 7), at(0, 0, 0.01), "road"),
        "line": (plane(90, 0.15), at(0, 0, 0.02), "marking"),
    }
    for k in range(6):
        for side in (-1, 1):
            name = f"h{k}{'n' if side > 0 else 's'}"
            x, y = k * 12 - 30, side * 11.0
            objects[name] = (box(8, 8, 5), at(x, y, 2.5), "building")
            for half in (-1, 1):
                objects[f"{name}_roof{'n' if half > 0 else 's'}"] = (
                    plane(8, slope),
                    at(x, y + half * 2.0, 5 + rise / 2, rx=-half * pitch),
                    "building",
                )
            objects[f"{name}_chimney"] = (box(0.6, 0.6, 1.5), at(x + 2, y, 7.2), "building")
            objects[f"{name}_trunk"] = (cylinder(0.3, 2.4), at(x + 5.9, y, 1.2), "tree")
            objects[f"{name}_crown"] = (sphere(1.6), at(x + 5.9, y, 3.6), "tree")
        objects[f"car{k}"] = (box(4.5, 1.8, 1.5), at(k * 12 - 30, 1.8, 0.76), "vehicle")
    report = check(objects, gsd_m=0.2, swath_m=90)
    assert codes(report) == []


def test_a_bridge_on_a_hull_touching_or_seated_is_not_an_overlap() -> None:
    hull = (box(60, 12, 6), at(0, 0, 3), "ship")
    for z in (9.0, 8.5):  # on the deck, and sunk half a metre into it
        report = check({"hull": hull, "bridge": (box(10, 8, 6), at(20, 0, z), "ship")})
        assert codes(report) == [], z
    sunk = check({"hull": hull, "bridge": (box(10, 8, 6), at(20, 0, 5), "ship")})
    assert codes(sunk) == ["objects_overlap"]


def test_canopies_and_aircraft_may_be_in_the_air_and_canopies_may_interlock() -> None:
    report = check(
        {
            "t1": (sphere(1.5), at(0, 0, 2.5), "tree"),
            "t2": (sphere(1.5), at(1.0, 0, 2.5), "tree_canopy"),
            "plane_1": (box(12, 3, 2), at(10, 10, 40), "aircraft"),
        }
    )
    assert codes(report) == []
    high = check({"t": (sphere(1), at(0, 0, 30), "tree")})
    assert codes(high) == ["floating"]


def test_solar_panels_on_unmodelled_posts() -> None:
    panels = {
        f"p{k}": (plane(4, 2), at(k * 5.0, 0, 1.5, rx=30), "solar_panel") for k in range(-4, 5)
    }
    assert codes(check(panels)) == []


def test_parts_resting_on_parts_are_supported_through_the_chain() -> None:
    report = check(
        {
            "pier": (box(2, 2, 6), at(0, 0, 3), "bridge"),
            "deck": (box(30, 6, 1), at(12, 0, 6.5), "bridge"),
            "lorry": (box(8, 2.5, 3), at(20, 0, 8.5), "vehicle"),
        }
    )
    assert codes(report) == []
