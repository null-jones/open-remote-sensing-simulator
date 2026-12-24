"""WP-2.11c criteria 1 and 2: obstacles are found through a spatial index.

The oracle of criterion 1 is the search of the whole list, which is what the code did before:
``LINEAR_UP_TO`` above the number of obstacles gives exactly it.
"""

import json
import math
import random
from pathlib import Path
from typing import Any, ClassVar

import pytest
from tests.example_models import needs_models

from orss.scene import obstacle_index, scatter
from orss.scene.obstacle_index import ObstacleIndex
from orss.scene.recipes import car_park, container_terminal, lawn
from orss.scene.scatter import expand_scatter
from orss.scene.spec.common import MAX_EXTENT_M
from orss.scene.spec.models import SceneSpec
from orss.services.specs.crosscheck import expand_scene
from orss.services.specs.documents import load_file

REPO = Path(__file__).resolve().parents[2]
EVERY_OBSTACLE = 10**9
BOUNDS = {"m.obj": ((-1.2, -0.7, 0.0), (1.5, 0.9, 2.0))}


def document(objects: dict[str, Any], entries: dict[str, Any]) -> SceneSpec:
    return SceneSpec.model_validate_json(
        json.dumps(
            {
                "kind": "scene",
                "schema_version": 0,
                "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 100},
                "ground": {"material": "m"},
                "materials": {"m": {"reflectance": 0.2}},
                "objects": objects,
                "scatter": entries,
            }
        )
    )


def solid(geometry: dict[str, Any], x: float, y: float, number: int, **place: Any) -> Any:
    return {
        "geometry": geometry,
        "transform": {"translation_m": [x, y, 1], **place},
        "material": "m",
        "semantic_class": "building",
        "instance_id": number,
    }


def random_scene(seed: int) -> SceneSpec:
    r = random.Random(seed)  # noqa: S311 - test layouts, not secrets
    off = r.choice([0.0, 0.0, 1e5, -3e4])
    side = r.choice([40.0, 100.0, 300.0])

    def anywhere() -> float:
        return off + r.uniform(-side / 2, side / 2)

    objects = {}
    for i in range(r.choice([3, 20, 60, 200])):
        kind = r.choice(["box", "sphere", "cylinder", "extruded_polygon", "mesh"])
        turn = [20.0 if r.random() < 0.05 else 0.0, 0.0, r.uniform(0, 360)]
        scale = r.choice([1.0, 1.0, 2.0, 0.05, 25.0 if i == 0 else 1.0])
        geometry: dict[str, Any]
        if kind == "box":
            geometry = {"type": "box", "size_m": [r.uniform(0.2, 12), r.uniform(0.2, 8), 3]}
        elif kind == "sphere":
            geometry = {"type": "sphere", "radius_m": r.uniform(0.1, 3)}
        elif kind == "cylinder":
            geometry = {"type": "cylinder", "radius_m": r.uniform(0.1, 3), "height_m": 2}
        elif kind == "mesh":
            geometry = {"type": "mesh", "path": "m.obj"}
        else:
            w, h = r.uniform(3, 15), r.uniform(3, 15)
            geometry = {
                "type": "extruded_polygon",
                "outer_m": [[-w, -h], [w, -h], [w, h], [0, h], [0, 0], [-w, 0]],
                "base_m": 0,
                "top_m": 4,
            }
        objects[f"o{i}"] = solid(
            geometry, anywhere(), anywhere(), i + 1, rotation_deg=turn, scale=[scale, scale, 1]
        )
    entries = {}
    for e in range(r.randint(1, 3)):
        geometry = r.choice(
            [
                {"type": "sphere", "radius_m": r.uniform(0.3, 3)},
                {"type": "box", "size_m": [r.uniform(0.5, 5), r.uniform(0.5, 3), 1]},
                {"type": "mesh", "path": "m.obj"},
            ]
        )
        entry: dict[str, Any] = {
            "choices": [{"geometry": geometry, "material": "m", "semantic_class": "t"}],
            "region": {
                "type": "rectangle",
                "center_m": [off, off],
                "size_m": [side * r.uniform(0.3, 1), side * r.uniform(0.3, 1)],
                "rotation_deg": r.uniform(0, 90),
            },
            "seed": r.randint(0, 999),
        }
        if r.random() < 0.4:
            entry["layout"] = {
                "type": "rows",
                "spacing_along_m": r.uniform(3, 8),
                "spacing_between_m": r.uniform(3, 8),
                "jitter_m": 0.3,
            }
        else:
            entry["count"] = r.randint(1, 100)
            if geometry["type"] == "mesh":
                entry["min_spacing_m"] = 3.0
        entries[f"e{e}"] = entry
    return document(objects, entries)


def outcome(spec: SceneSpec) -> str:
    try:
        return expand_scatter(spec, BOUNDS).model_dump_json()
    except scatter.SpecValidationError as exc:
        return str(exc)


@pytest.mark.parametrize("seed", range(60))
def test_wp_2_11c_1_the_index_expands_random_scenes_to_the_same_bytes(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = random_scene(seed)
    indexed = outcome(spec)
    monkeypatch.setattr(obstacle_index, "LINEAR_UP_TO", EVERY_OBSTACLE)
    assert outcome(spec) == indexed


RECIPES = {
    "lawn": lambda: lawn(),
    "car_park": lambda: car_park(seed=3, condition=0.9),
    "container_terminal": lambda: container_terminal(),
}


# the examples that need no fetched models, and the car park of boxes kept for tests
SCENES = {
    p.name: p
    for p in sorted((REPO / "examples" / "scenes").glob("*.yaml"))
    if not needs_models(p.stem)
}
SCENES["boxes/car_park.yaml"] = (
    REPO / "tests" / "fixtures" / "car_park" / "scenes" / "car_park.yaml"
)


@pytest.mark.parametrize("name", [*SCENES, *RECIPES])
def test_wp_2_11c_1_every_example_and_recipe_output_expands_to_the_same_bytes(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def expanded() -> str:
        if name in RECIPES:
            spec = SceneSpec.model_validate_json(json.dumps(RECIPES[name]()))
            return expand_scatter(spec).model_dump_json()
        path = SCENES[name]
        return expand_scene(load_file(path), path.parent).model_dump_json()

    indexed = expanded()
    monkeypatch.setattr(obstacle_index, "LINEAR_UP_TO", EVERY_OBSTACLE)
    assert expanded() == indexed


PLACER = scatter._Placer


class Counting(PLACER):
    made: ClassVar[list["Counting"]] = []

    def __post_init__(self) -> None:
        PLACER.__post_init__(self)
        Counting.made.append(self)


def comparisons(spec: SceneSpec, monkeypatch: pytest.MonkeyPatch) -> tuple[int, str]:
    """Distance comparisons one expansion made, and its bytes."""
    Counting.made = []
    monkeypatch.setattr(scatter, "_Placer", Counting)
    bytes_ = expand_scatter(spec, BOUNDS).model_dump_json()
    return scatter.MAX_CHECKS - Counting.made[-1].checks, bytes_


def town(houses: int = 2900, trees: int = 2000) -> SceneSpec:
    """Houses every 15 m in a square block, and trees all over it."""
    side = math.ceil(math.sqrt(houses))
    objects = {}
    for i in range(houses):
        x, y = (i % side - side / 2) * 15.0, (i // side - side / 2) * 15.0
        geometry = {
            "type": "extruded_polygon",
            "outer_m": [[-4, -3], [4, -3], [4, 3], [-4, 3]],
            "base_m": 0,
            "top_m": 5,
        }
        objects[f"house_{i:04d}"] = solid(geometry, x, y, i + 1)
    entry = {
        "count": trees,
        "region": {
            "type": "rectangle",
            "center_m": [0, 0],
            "size_m": [side * 15.0, side * 15.0],
        },
        "choices": [
            {"geometry": {"type": "sphere", "radius_m": 2}, "material": "m", "semantic_class": "t"}
        ],
    }
    return document(objects, {"trees": entry})


def test_wp_2_11c_2_a_town_needs_a_tenth_of_the_comparisons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = town()
    indexed, bytes_indexed = comparisons(spec, monkeypatch)
    monkeypatch.setattr(obstacle_index, "LINEAR_UP_TO", EVERY_OBSTACLE)
    linear, bytes_linear = comparisons(spec, monkeypatch)
    assert bytes_indexed == bytes_linear
    assert linear > 1_000_000  # the case is as heavy as the measurement that asked for this
    assert indexed * 10 <= linear


def stacked(count: int, size: float, at: float) -> dict[str, Any]:
    box = {"type": "box", "size_m": [size, size, 1]}
    return {f"b{i}": solid(box, at, at, i + 1) for i in range(count)}


def small_entry(at: float, side: float, count: int) -> dict[str, Any]:
    return {
        "e": {
            "count": count,
            "region": {"type": "rectangle", "center_m": [at, at], "size_m": [side, side]},
            "choices": [
                {
                    "geometry": {"type": "sphere", "radius_m": 0.1},
                    "material": "m",
                    "semantic_class": "t",
                }
            ],
        }
    }


FAR = MAX_EXTENT_M - 1000.0
WORST = {
    "all in one place": lambda: document(stacked(3000, 1.0, 0.0), small_entry(0, 100, 500)),
    "one huge obstacle": lambda: document(
        {
            **stacked(20, 1.0, 30.0),
            "huge": solid({"type": "box", "size_m": [MAX_EXTENT_M, 1, 1]}, 0, 40, 100),
        },
        small_entry(0, 60, 200),
    ),
    "thousands of tiny ones": lambda: document(
        {
            f"b{i}": solid(
                {"type": "cylinder", "radius_m": 0.01, "height_m": 1},
                (i % 70) * 0.5 - 17,
                (i // 70) * 0.5 - 17,
                i + 1,
            )
            for i in range(4900)
        },
        small_entry(0, 60, 300),
    ),
    "extreme coordinates": lambda: document(
        {**stacked(30, 2.0, FAR), "other": solid({"type": "sphere", "radius_m": 3}, -FAR, FAR, 99)},
        small_entry(FAR, 100, 200),
    ),
}


@pytest.mark.parametrize("case", WORST)
def test_wp_2_11c_2_worst_cases_are_bounded(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = WORST[case]()
    used, indexed = comparisons(spec, monkeypatch)
    # the limit is checked before each attempt, so one query may pass it
    assert used <= scatter.MAX_CHECKS + 3 * len(spec.objects)
    index = Counting.made[-1].index
    entries = sum(len(n) for _, cells in index._levels.values() for n in cells.values())
    assert entries <= 9 * len(Counting.made[-1].obstacles)  # memory is linear
    monkeypatch.setattr(obstacle_index, "LINEAR_UP_TO", EVERY_OBSTACLE)
    assert comparisons(spec, monkeypatch)[1] == indexed


@pytest.mark.parametrize("seed", range(20))
def test_wp_2_11c_2_the_index_gives_a_superset_in_order(seed: int) -> None:
    r = random.Random(seed)  # noqa: S311 - test layouts, not secrets
    spread = r.choice([10.0, 1e3, 1e6])
    boxes = [
        (r.uniform(-spread, spread), r.uniform(-spread, spread), 10 ** r.uniform(-3, 6))
        for _ in range(100)
    ]
    index = ObstacleIndex(boxes, r.choice([0.001, 1.0, 30.0]))
    for _ in range(50):
        x, y = r.uniform(-spread, spread), r.uniform(-spread, spread)
        reach = 10 ** r.uniform(-3, 6)
        found = list(index.near(x, y, reach))
        assert found == sorted(set(found))
        assert {
            i
            for i, (bx, by, br) in enumerate(boxes)
            if abs(bx - x) <= br + reach and abs(by - y) <= br + reach
        } <= set(found)
