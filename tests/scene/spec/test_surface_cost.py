"""WP-1.13q: what layered ground is charged, and what is refused. No test depends on the
speed of the machine: the constants are fitted with ``scripts/ground_cost.py``."""

import math
from typing import Any, get_args

import pytest

from orss.scene.layered import CompiledSurface
from orss.scene.spec import surface_cost
from orss.scene.spec.surface_checks import (
    MAX_SECONDS_PER_MILLION,
    estimate_seconds_per_million,
)
from orss.scene.spec.surface_cost import ADVICE, LAYER_WORK, PER_LAYER, charge
from orss.scene.spec.surfaces import Layer, LayeredMaterial
from orss.scene.surface import InsideAreas
from orss.services.specs.documents import check_data

FULL = [8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.12, 0.06]


def square(x: float, y: float, side: float = 10.0) -> list[list[float]]:
    return [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]


def layer(kind: str, **values: Any) -> dict[str, Any]:
    return {"type": kind, "material": "m", **values}


def noise(**values: Any) -> dict[str, Any]:
    return layer("noise", **{"coverage": 0.1, **values})


def inside(x: float, y: float, **values: Any) -> dict[str, Any]:
    return {"type": "inside_areas", "areas": [{"outer_m": square(x, y)}], **values}


def surface(*layers: dict[str, Any], base: dict[str, Any] | None = None) -> LayeredMaterial:
    found = {"type": "layered", "base": base or {"material": "m"}, "layers": list(layers)}
    return LayeredMaterial.model_validate(found)


def seconds(*layers: dict[str, Any], base: dict[str, Any] | None = None) -> float:
    return charge(surface(*layers, base=base)).seconds


def scene(*layers: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "ground": {"material": "ground"},
        "materials": {
            "m": {"reflectance": 0.2},
            "ground": {"type": "layered", "base": {"material": "m"}, "layers": list(layers)},
        },
    }


def errors(data: dict[str, Any]) -> list[tuple[str, str]]:
    return [(i.path, i.message) for i in check_data(data).issues if i.severity == "error"]


def test_wp113q_every_kind_of_layer_has_a_charge_and_advice() -> None:
    kinds = set(get_args(get_args(Layer)[0]))
    assert set(LAYER_WORK) == kinds
    assert set(ADVICE) == kinds


def test_wp113q_the_charge_is_the_five_lines() -> None:
    one = seconds(noise(scales_m=[1.0, 0.5]))
    assert one == pytest.approx(PER_LAYER + 2 * 0.13)
    assert seconds(noise(scales_m=[1.0, 0.5]), noise(scales_m=[1.0, 0.5])) == pytest.approx(2 * one)


@pytest.mark.parametrize(
    ("cheap", "dear"),
    [
        (noise(scales_m=[1.0]), noise(scales_m=FULL)),
        (noise(), noise(warp={"amplitude_m": 1, "scale_m": 2})),
        (noise(), noise(brightness={"cv": 0.1})),
        (layer("patches", coverage=0.1), layer("patches", coverage=0.9)),
        (layer("patches", coverage=0.5), layer("patches", coverage=0.5, seam={"material": "m"})),
        (layer("cracks", spacing_m=8.0), layer("cracks", spacing_m=0.5)),
        (
            layer("spots", density_per_m2=0.1),
            layer("spots", density_per_m2=3.0, droplets=8),
        ),
        (
            layer("paths", polylines_m=[[[0, 0], [1, 1]]]),
            layer("paths", polylines_m=[[[0, 0], [1, 1]]] * 100),
        ),
        (
            layer("markings", strokes=[{"type": "segment", "start_m": [0, 0], "end_m": [1, 0]}]),
            layer("markings", strokes=[{"type": "bays", "start_m": [0, 0], "count": 50}], wear=0.5),
        ),
        (noise(masks=[inside(0, 0)]), noise(masks=[{"type": "near_objects",
                                                   "semantic_classes": ["a"]}, inside(0, 0)])),
    ],
)  # fmt: skip
def test_wp113q_more_work_is_charged_more(cheap: dict[str, Any], dear: dict[str, Any]) -> None:
    assert seconds(dear) > seconds(cheap) + 0.05


def test_wp113q_layers_in_separate_places_are_not_added_up() -> None:
    one = seconds(noise(scales_m=FULL, masks=[inside(0, 0)]))
    apart = seconds(*(noise(scales_m=FULL, masks=[inside(30.0 * n, 0)]) for n in range(10)))
    together = seconds(*(noise(scales_m=FULL, masks=[inside(0, 0)]) for _ in range(10)))
    assert together == pytest.approx(10 * one)
    assert apart == pytest.approx(one + 9 * PER_LAYER)


@pytest.mark.parametrize(
    "mask",
    [
        {"type": "inside_polygon", "polygon_m": square(0, 0)},
        {"type": "near_edge", "polygon_m": square(0, 0), "distance_m": 1},
        {"type": "near_polyline", "polylines_m": [[[0, 0], [5, 5]]], "distance_m": 1},
        {"type": "near_footprints", "footprints": [{"center_m": [0, 0], "size_m": [2, 1]}]},
        {"type": "inside_areas", "lines": [{"points_m": [[0, 0], [5, 5]], "width_m": 1}]},
    ],
)
def test_wp113q_each_outline_mask_places_its_layer_unless_inverted(mask: dict[str, Any]) -> None:
    far = noise(scales_m=FULL, masks=[inside(500, 500)])
    here = noise(scales_m=FULL, masks=[mask])
    anywhere = noise(scales_m=FULL, masks=[{**mask, "invert": True}])
    assert seconds(far, here) < seconds(far, anywhere) - 0.5


def test_wp113q_of_layer_is_placed_with_the_layer_it_names() -> None:
    first = noise(name="a", masks=[inside(0, 0)])
    far = noise(scales_m=FULL, masks=[inside(500, 500)])
    named = noise(scales_m=FULL, masks=[{"type": "of_layer", "layer": "a"}])
    turned = noise(scales_m=FULL, masks=[{"type": "of_layer", "layer": "a", "invert": True}])
    assert seconds(first, far, named) < seconds(first, far, turned) - 0.5


@pytest.mark.parametrize("kind", ["paths", "markings", "spots"])
def test_wp113q_listed_shapes_place_their_layer(kind: str) -> None:
    def drawn(x: float) -> dict[str, Any]:
        if kind == "paths":
            return layer("paths", polylines_m=[[[x, 0], [x + 5, 0]]])
        if kind == "spots":
            return layer("spots", centers_m=[[x, 0]])
        return layer(
            "markings", strokes=[{"type": "segment", "start_m": [x, 0], "end_m": [x + 5, 0]}]
        )

    assert seconds(drawn(0), drawn(500)) < seconds(drawn(0), drawn(0)) - 0.02


def test_wp113q_the_corners_of_a_polygon_are_charged_everywhere() -> None:
    def ring(n: int) -> dict[str, Any]:
        corners = [[float(i % 7), float(i % 11) + i / n] for i in range(n)]
        return noise(masks=[{"type": "inside_polygon", "polygon_m": corners}])

    far = noise(scales_m=FULL, masks=[inside(500, 500)])
    more = seconds(far, ring(90)) - seconds(far, ring(10))
    assert more == pytest.approx(80 * 0.005)


def test_wp113q_what_the_flat_sum_accepts_stays_accepted() -> None:
    dense = layer("cracks", spacing_m=0.5)
    found = surface(*([dense] * 3))
    assert estimate_seconds_per_million(found) <= MAX_SECONDS_PER_MILLION < charge(found).seconds
    assert errors(scene(*([dense] * 3))) == []


def test_wp113q_ground_refused_only_by_the_flat_sum_is_now_accepted() -> None:
    fields = [
        noise(scales_m=FULL, warp={"amplitude_m": 1, "scale_m": 2}, masks=[inside(20.0 * n, 0)])
        for n in range(30)
    ]
    assert estimate_seconds_per_million(surface(*fields)) > MAX_SECONDS_PER_MILLION
    assert errors(scene(*fields)) == []


def test_wp113q_over_the_budget_of_boxes_a_layer_counts_as_everywhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    far = [noise(scales_m=FULL, masks=[inside(20.0 * n, 0)]) for n in range(5)]
    placed = seconds(*far)
    monkeypatch.setattr(surface_cost, "MOST_BOXES", 1)
    assert seconds(*far) > 3 * placed


def _lines(count: int, points: int) -> list[list[list[float]]]:
    return [[[float(i), float(n % 3)] for i in range(points)] for n in range(count)]


HOSTILE = {
    # line cracks as dense as they may be, on every layer
    "cracks": [layer("cracks", spacing_m=0.5)] * 64,
    # forty thousand line points
    "paths": [layer("paths", polylines_m=_lines(40, 16), width_m=5.0)] * 64,
    # 640 000 painted lines from a few numbers
    "bays": [
        layer(
            "markings",
            wear=0.5,
            strokes=[{"type": "bays", "start_m": [0, 0], "count": 500}] * 20,
        )
    ]
    * 64,
}


@pytest.mark.parametrize("name", HOSTILE)
def test_wp113q_hostile_ground_is_refused_without_evaluating_it(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def evaluated(*args: object, **kwargs: object) -> None:
        raise AssertionError("the surface was evaluated")

    monkeypatch.setattr(CompiledSurface, "weights", evaluated)
    monkeypatch.setattr(InsideAreas, "evaluate", evaluated)
    found = errors(scene(*HOSTILE[name]))
    assert any(
        path == "/materials/ground/layers" and "s per million points" in message
        for path, message in found
    ), found


def test_wp113q_the_message_says_what_costs_most_and_what_to_change() -> None:
    layers = [layer("cracks", spacing_m=0.5)] * 20 + [noise()] * 3
    ((path, message),) = errors(scene(*layers))
    assert path == "/materials/ground/layers"
    assert "20 'cracks' layer(s)" in message
    assert "spacing_m" in message
    assert "masks" in message
    assert message.count(". ") <= 1


def test_wp210o_areas_side_by_side_cost_what_their_edges_do_stacked_ones_more() -> None:
    def ramp(offset_m: float) -> dict[str, Any]:
        areas = [
            {
                "outer_m": [
                    [offset_m * i + 4 * math.cos(k * math.pi / 8), 4 * math.sin(k * math.pi / 8)]
                    for k in range(16)
                ],
                "from": 0,
                "to": 1,
            }
            for i in range(30)
        ]
        stops = [{"material": "m", "share": 0.5}] * 2
        return {"type": "ramp", "stops": stops, "areas": areas}

    apart, stacked = seconds(ramp(20.0)), seconds(ramp(0.0))
    # 30 outlines on one spot: some hundreds of edge tests a point, 0.067 s each above the first 24;
    # side by side a point meets one or two of them and is charged 0.01 s a test
    assert stacked > 15.0
    assert apart < 5.0
