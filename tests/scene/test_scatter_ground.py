"""WP-2.11c criterion 3: ``on`` and ``not_on`` name layers of the ground.

The oracle is geometry written out here: the lawn and the path are rectangles, so where a
round foot of radius r stands wholly on allowed ground is the lawn eroded by r less the path
grown by r.
"""

import json
import math
from typing import Any

import numpy as np
import pytest

from orss.errors import SpecValidationError
from orss.scene.scatter import expand_scatter, scatter_problems
from orss.scene.scatter_ground import footprint_points
from orss.scene.spec.models import SceneSpec
from orss.services.specs.documents import check_text

R = 1.0
LAWN = (-30.0, -20.0, 30.0, 20.0)  # west, south, east, north
PATH_HALF = 2.0
REGION = (-50.0, -30.0, 50.0, 30.0)
TOLERANCE_M = 0.01  # the footprint is sampled: a circle's edge between two samples, under 1 cm


def rectangle(west: float, south: float, east: float, north: float) -> list[list[float]]:
    return [[west, south], [east, south], [east, north], [west, north]]


def blend(name: str, material: str, mask: dict[str, Any] | None, **more: Any) -> dict[str, Any]:
    layer: dict[str, Any] = {
        "type": "blend",
        "name": name,
        "blend": [{"material": material, "share": 0.5}, {"material": material, "share": 0.5}],
        **more,
    }
    if mask:
        layer["masks"] = [mask]
    return layer


LAYERS = [
    blend("lawn", "grass", {"type": "inside_polygon", "polygon_m": rectangle(*LAWN)}),
    blend(
        "path",
        "gravel",
        {
            "type": "inside_polygon",
            "polygon_m": rectangle(-50.0, -PATH_HALF, 50.0, PATH_HALF),
        },
    ),
]


def scene(
    entry: dict[str, Any], layers: list[dict[str, Any]] | None = None, seed: int = 0, **extra: Any
) -> dict[str, Any]:
    tree = {
        "geometry": {"type": "cylinder", "radius_m": R, "height_m": 2.0},
        "material": "grass",
        "semantic_class": "tree",
    }
    x0, y0, x1, y1 = REGION
    full = {
        "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [x1 - x0, y1 - y0]},
        "choices": [tree],
        "seed": seed,
        **entry,
    }
    if "layout" in entry and entry["layout"]["type"] == "table":
        del full["region"]
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 100},
        "ground": {"material": "yard"},
        "materials": {
            "grass": {"reflectance": 0.3},
            "gravel": {"reflectance": 0.25},
            "soil": {"reflectance": 0.1},
            "yard": {
                "type": "layered",
                "base": {"material": "soil"},
                "layers": LAYERS if layers is None else layers,
            },
        },
        "scatter": {"trees": full},
        **extra,
    }


def spec(document: dict[str, Any]) -> SceneSpec:
    return SceneSpec.model_validate_json(json.dumps(document))


def centres(document: dict[str, Any]) -> np.ndarray:
    expanded = expand_scatter(spec(document))
    return np.array([o.transform.translation_m[:2] for o in expanded.objects.values()]).reshape(
        -1, 2
    )


def on_lawn_not_path(points: np.ndarray, radius: float, slack: float) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    west, south, east, north = LAWN
    inside = (
        (x >= west + radius - slack)
        & (x <= east - radius + slack)
        & (y >= south + radius - slack)
        & (y <= north - radius + slack)
    )
    return inside & (np.abs(y) >= PATH_HALF + radius - slack)


# the lawn eroded by R less the path grown by R
FIT_M2 = (60 - 2 * R) * (40 - 2 * R - 2 * (PATH_HALF + R))
REGION_M2 = (REGION[2] - REGION[0]) * (REGION[3] - REGION[1])


def independent_seeds(count: int) -> list[int]:
    """Seeds of independent runs, recorded: entropy 2011, spawned in order."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(2011).spawn(count)]


@pytest.mark.parametrize(
    "entry",
    [
        {"density_per_ha": 100.0},
        {"count": 60},
        {"layout": {"type": "rows", "spacing_along_m": 5.0, "spacing_between_m": 5.0}},
    ],
    ids=["density", "count", "rows"],
)
def test_wp_2_11c_3_no_copy_stands_on_an_excluded_layer(entry: dict[str, Any]) -> None:
    for seed in independent_seeds(5):
        found = centres(scene({**entry, "on": ["lawn"], "not_on": ["path"]}, seed=seed))
        assert len(found) > 8
        assert on_lawn_not_path(found, R, TOLERANCE_M).all()


def test_wp_2_11c_3_the_density_on_the_layer_is_as_asked() -> None:
    """Density 300 per ha over 100 m x 60 m: 180 places; each is kept with probability
    FIT_M2 / REGION_M2, so the expected number is 300 per ha of the ground that fits."""
    entry = {"density_per_ha": 300.0, "on": ["lawn"], "not_on": ["path"]}
    counts = np.array([len(centres(scene(entry, seed=s))) for s in independent_seeds(40)])
    expected = 300.0 * FIT_M2 / 10_000
    error = counts.std(ddof=1) / math.sqrt(len(counts))
    assert abs(counts.mean() - expected) / error < 5
    # and it is the density that was asked for, not merely some count: 3 % is over 3 errors here
    assert counts.mean() * 10_000 / FIT_M2 == pytest.approx(300.0, rel=0.05, abs=0)


def test_wp_2_11c_3_spacing_moves_copies_about_the_ground_without_thinning_more() -> None:
    """Crowded copies (the spacing blocks much of the lawn) are still 'as asked'."""
    entry = {"density_per_ha": 300.0, "min_spacing_m": 3.5, "on": ["lawn"], "not_on": ["path"]}
    counts = np.array([len(centres(scene(entry, seed=s))) for s in independent_seeds(40)])
    error = counts.std(ddof=1) / math.sqrt(len(counts))
    assert abs(counts.mean() - 300.0 * FIT_M2 / 10_000) / error < 5


def test_wp_2_11c_3_count_is_met_on_the_layer() -> None:
    assert len(centres(scene({"count": 70, "on": ["lawn"]}))) == 70


def test_wp_2_11c_3_copies_are_kept_when_the_density_grows_and_repeat_exactly() -> None:
    few = centres(scene({"density_per_ha": 100.0, "on": ["lawn"]}))
    many = centres(scene({"density_per_ha": 200.0, "on": ["lawn"]}))
    np.testing.assert_array_equal(many[: len(few)], few)
    np.testing.assert_array_equal(centres(scene({"density_per_ha": 100.0, "on": ["lawn"]})), few)


def test_wp_2_11c_3_the_footprint_not_the_origin_is_judged() -> None:
    """A long box near the path: its origin may be on the lawn, no corner may reach the path."""
    box = {
        "geometry": {"type": "box", "size_m": [8.0, 0.6, 1.0]},
        "material": "grass",
        "semantic_class": "tree",
    }
    document = scene({"count": 15, "on": ["lawn"], "not_on": ["path"], "choices": [box]})
    for obj in expand_scatter(spec(document)).objects.values():
        x, y = obj.transform.translation_m[:2]
        angle = math.radians(obj.transform.rotation_deg[2])
        corners = np.array(
            [
                (
                    x + a * 4.0 * math.cos(angle) - b * 0.3 * math.sin(angle),
                    y + a * 4.0 * math.sin(angle) + b * 0.3 * math.cos(angle),
                )
                for a in (-1, 1)
                for b in (-1, 1)
            ]
        )
        assert on_lawn_not_path(corners, 0.0, 1e-6).all()


def test_wp_2_11c_3_an_area_layer_above_hides_the_one_below_but_paint_and_stains_do_not() -> None:
    hedge = blend(
        "bed", "soil", {"type": "inside_polygon", "polygon_m": rectangle(-30, -20, 0, 20)}
    )
    lines = {
        "type": "markings",
        "name": "lines",
        "material": "gravel",
        "strokes": [{"type": "segment", "start_m": [5, -20], "end_m": [5, 20], "width_m": 0.5}],
    }
    stains = {
        "type": "spots",
        "name": "stains",
        "material": "soil",
        "density_per_m2": 0.2,
        "diameter_m": [0.5, 2.0],
    }
    found = centres(scene({"count": 80, "on": ["lawn"]}, [LAYERS[0], hedge, lines, stains]))
    assert (found[:, 0] >= R - TOLERANCE_M).all()  # not under the bed
    assert (np.abs(found[:, 0] - 5) < 0.25 + R).any()  # across the painted line


HARD = {
    "noise": {"type": "noise", "material": "soil", "coverage": 0.3, "softness": 0.0},
    "noise, everywhere": {
        "type": "noise",
        "material": "soil",
        "coverage": 1.0,
        "masks": [{"type": "inside_polygon", "polygon_m": rectangle(-30, 5, 30, 20)}],
    },
    "patches": {"type": "patches", "material": "soil", "coverage": 0.2},
    "cracks": {"type": "cracks", "material": "soil", "spacing_m": 3.0},
    "markings": {
        "type": "markings",
        "material": "soil",
        "strokes": [{"type": "segment", "start_m": [0, 0], "end_m": [5, 0], "width_m": 3.0}],
    },
    "paths": {
        "type": "paths",
        "material": "soil",
        "polylines_m": [[[-20, 10], [20, 10]]],
        "width_m": 3.0,
        "softness_m": 0.0,
        "strength": 1.0,
        "patchiness": 0.0,
    },
    "spots": {
        "type": "spots",
        "material": "soil",
        "density_per_m2": 0.02,
        "softness": 0.0,
        "strength": [1.0, 1.0],
        "core": 0.0,
    },
    "near_polyline": {
        "type": "blend",
        "blend": [{"material": "soil", "share": 0.5}, {"material": "soil", "share": 0.5}],
        "masks": [
            {
                "type": "near_polyline",
                "polylines_m": [[[-20, 10], [20, 10]]],
                "distance_m": 2.0,
                "fade_m": 0.0,
            }
        ],
    },
    "of_layer": {
        "type": "blend",
        "blend": [{"material": "soil", "share": 0.5}, {"material": "soil", "share": 0.5}],
        "masks": [{"type": "of_layer", "layer": "path"}],
    },
}


@pytest.mark.parametrize("kind", HARD)
def test_wp_2_11c_3_every_hard_kind_of_layer_can_be_named(kind: str) -> None:
    layers = [*LAYERS, {**HARD[kind], "name": "named"}]
    result = expand_scatter(spec(scene({"count": 3, "not_on": ["named"]}, layers)))
    assert len(result.objects) == 3


SOFT = {
    "noise": {"type": "noise", "material": "soil", "coverage": 0.3},
    "noise spread": {"type": "noise", "material": "soil", "coverage": 0.3, "spread": 1.0},
    "blend": {
        **blend(
            "x",
            "soil",
            {"type": "inside_polygon", "polygon_m": [[0, 0], [5, 0], [5, 5]]},
        ),
        "coverage": 0.5,
    },
    "patches": {"type": "patches", "material": "soil", "coverage": 0.2, "edge_m": 0.1},
    "markings": {**HARD["markings"], "wear": 0.6},
    "paths": {**HARD["paths"], "softness_m": 0.3, "strength": 0.5},
    "spots": {**HARD["spots"], "core": 0.3, "softness": 0.6},
    "fading mask": blend(
        "x",
        "soil",
        {"type": "near_polyline", "polylines_m": [[[-20, 10], [20, 10]]], "distance_m": 2.0},
    ),
}


@pytest.mark.parametrize("kind", SOFT)
def test_wp_2_11c_3_soft_layers_can_be_named(kind: str) -> None:
    layers = [*LAYERS, {**SOFT[kind], "name": "named"}]
    result = expand_scatter(spec(scene({"count": 3, "not_on": ["named"]}, layers)))
    assert len(result.objects) == 3


NEVER = {
    "noise strength": (
        {"type": "noise", "material": "soil", "coverage": 0.3, "strength": 0.4},
        "layers.2.strength",
    ),
    "noise spread": (
        {"type": "noise", "material": "soil", "coverage": 0.01, "spread": 10.0},
        "layers.2.spread",
    ),
    "noise empty": ({"type": "noise", "material": "soil", "coverage": 0.0}, "layers.2.coverage"),
    "blend": ({**blend("x", "soil", None), "coverage": 0.45}, "layers.2.coverage"),
    "paths": ({**HARD["paths"], "strength": 0.45}, "layers.2.strength"),
    "spots": ({**HARD["spots"], "strength": [0.1, 0.4]}, "layers.2.strength"),
    "patches": (
        {"type": "patches", "material": "soil", "coverage": 0.2, "strength": [0.3, 0.45]},
        "layers.2.strength",
    ),
    "its own copies": (
        blend("x", "soil", {"type": "near_objects", "semantic_classes": ["tree"]}),
        "layers.2.masks.0",
    ),
}


def problems_of(document: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [
        (".".join(map(str, p.path)), p.code.value, p.message)
        for p in scatter_problems(spec(document))
    ]


@pytest.mark.parametrize("kind", NEVER)
def test_wp_2_11c_3_layers_that_cannot_hold_copies_are_refused_with_field_and_reason(
    kind: str,
) -> None:
    layer, field = NEVER[kind]
    document = scene({"count": 3, "not_on": ["named"]}, [*LAYERS, {**layer, "name": "named"}])
    [(path, code, message)] = problems_of(document)
    assert (path, code) == ("scatter.trees.not_on.0", "invalid_value")
    assert f"materials.yard.{field}" in message
    with pytest.raises(SpecValidationError):
        expand_scatter(spec(document))


def test_wp_2_11c_3_unknown_layers_list_the_valid_ones() -> None:
    [(path, code, message)] = problems_of(scene({"count": 3, "on": ["lawn", "grass"]}))
    assert (path, code) == ("scatter.trees.on.1", "unknown_reference")
    assert "['lawn', 'path']" in message


def test_wp_2_11c_3_a_ground_without_named_layers_says_so() -> None:
    document = scene({"count": 3, "on": ["lawn"]})
    document["ground"]["material"] = "soil"
    [(_, code, message)] = problems_of(document)
    assert code == "unknown_reference"
    assert "no named layers" in message


@pytest.mark.parametrize(
    ("entry", "path"),
    [
        ({"count": 1, "on": ["lawn"], "not_on": ["lawn"]}, "/scatter/trees/not_on/0"),
        ({"count": 1, "on": []}, "/scatter/trees/on"),
        (
            {
                "on": ["lawn"],
                "layout": {"type": "table", "path": "a.csv", "sha256": "0" * 64},
                "choices": [
                    {
                        "name": "t",
                        "geometry": {"type": "sphere", "radius_m": 1},
                        "material": "grass",
                        "semantic_class": "tree",
                    }
                ],
            },
            "/scatter/trees/on",
        ),
    ],
    ids=["in both", "empty", "table"],
)
def test_wp_2_11c_3_contradictions_are_refused(entry: dict[str, Any], path: str) -> None:
    result = check_text(json.dumps(scene(entry)))
    assert not result.ok
    assert path in [i.path for i in result.issues]


def test_wp_2_11c_3_ground_that_allows_nothing_is_a_warning_or_an_error() -> None:
    nowhere = blend(
        "island", "soil", {"type": "inside_polygon", "polygon_m": rectangle(0, 0, 1, 1)}
    )
    layers = [*LAYERS, nowhere]
    [(path, code, _)] = problems_of(scene({"density_per_ha": 20.0, "on": ["island"]}, layers))
    assert (path, code) == ("scatter.trees.on", "out_of_range")  # a warning: thinning
    [(path, code, message)] = problems_of(scene({"count": 5, "on": ["island"]}, layers))
    assert (path, code) == ("scatter.trees", "too_many")
    assert "allowed ground" in message
    rows = {"type": "rows", "spacing_along_m": 5.0, "spacing_between_m": 5.0}
    [(_, code, message)] = problems_of(scene({"layout": rows, "on": ["island"]}, layers))
    assert code == "too_many"
    assert "no allowed ground found" in message


@pytest.mark.parametrize(
    "shape",
    [(3.0, 1.0, 0.0), (0.0, 0.0, 2.5), (0.0, 0.0, 0.0), (500.0, 500.0, 0.0), (5000.0, 0.01, 0.0)],
    ids=["box", "disc", "point", "huge", "needle"],
)
def test_wp_2_11c_3_footprint_samples_are_dense_and_bounded(
    shape: tuple[float, float, float],
) -> None:
    half_x, half_y, radius = shape
    points = footprint_points(2.0, -1.0, half_x, half_y, radius, 0.6, 0.8)
    assert len(points) <= 20_000
    back = (points - (2.0, -1.0)) @ np.array([[0.6, -0.8], [0.8, 0.6]])
    assert np.abs(back[:, 0]).max() == pytest.approx(half_x + radius, abs=1e-6)
    assert np.abs(back[:, 1]).max() == pytest.approx(half_y + radius, abs=1e-6)
