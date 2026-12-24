"""WP-2.11c: ``on`` and ``not_on`` judge what of a copy stands on the ground, and soft
layers show where they cover at least half."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.errors import SpecValidationError
from orss.scene import scatter
from orss.scene.contact import Contact
from orss.scene.layered import layer_field
from orss.scene.recipes import lawn
from orss.scene.scatter import expand_scatter, scatter_problems
from orss.scene.scatter_ground import SHOWS_AT
from orss.scene.spec.models import SceneSpec
from orss.services.specs.crosscheck import expand_scene
from orss.specs.codes import Severity

PATH_HALF = 1.5


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, first: int) -> str:
    """OBJ text of a box whose first vertex is number ``first + 1``."""
    corners = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    faces = ["1 3 4 2", "5 6 8 7", "1 2 6 5", "2 4 8 6", "4 3 7 8", "3 1 5 7"]
    return "".join(f"v {x} {y} {z}\n" for x, y, z in corners) + "".join(
        "f " + " ".join(str(first + int(k)) for k in face.split()) + "\n" for face in faces
    )


TREE = box(-0.2, 0.2, -0.2, 0.2, 0, 3, 0) + box(-3, 3, -3, 3, 2.5, 6, 8)
CAR = box(-2.2, 2.2, -0.9, 0.9, 0.3, 1.4, 0) + box(-2.0, -1.4, -0.85, 0.85, 0, 0.6, 8)


def rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def area(name: str, x0: float, y0: float, x1: float, y1: float) -> dict[str, Any]:
    return {
        "type": "blend",
        "name": name,
        "blend": [{"material": "m", "share": 0.5}, {"material": "m", "share": 0.5}],
        "masks": [{"type": "inside_polygon", "polygon_m": rect(x0, y0, x1, y1)}],
    }


def document(entry: dict[str, Any], layers: list[dict[str, Any]], seed: int = 0) -> SceneSpec:
    return SceneSpec.model_validate_json(
        json.dumps(
            {
                "kind": "scene",
                "schema_version": 0,
                "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 100},
                "ground": {"material": "yard"},
                "materials": {
                    "m": {"reflectance": 0.2},
                    "yard": {"type": "layered", "base": {"material": "m"}, "layers": layers},
                },
                "scatter": {
                    "e": {
                        "region": {
                            "type": "rectangle",
                            "center_m": [0, 0],
                            "size_m": [60, 40],
                        },
                        "seed": seed,
                        **entry,
                    }
                },
            }
        )
    )


LAYERS = [area("lawn", -30, -20, 30, 20), area("path", -40, -PATH_HALF, 40, PATH_HALF)]


def placed(mesh: str, tmp_path: Path, **entry: Any) -> list[tuple[float, float, float]]:
    """``(x, y, heading_rad)`` of the copies of a mesh on the lawn and off the path."""
    (tmp_path / "thing.obj").write_text(mesh, "utf-8")
    spec = document(
        {
            "count": 40,
            "min_spacing_m": 5.0,
            "on": ["lawn"],
            "not_on": ["path"],
            "choices": [
                {
                    "geometry": {"type": "mesh", "path": "thing.obj"},
                    "material": "m",
                    "semantic_class": "t",
                }
            ],
            **entry,
        },
        LAYERS,
    )
    return [
        (*o.transform.translation_m[:2], math.radians(o.transform.rotation_deg[2]))
        for o in expand_scene(spec, tmp_path).objects.values()
    ]


def test_wp_2_11c_3_a_wide_crown_may_reach_over_the_path_but_not_the_trunk(
    tmp_path: Path,
) -> None:
    found = placed(TREE, tmp_path, count=60)
    half = 0.2
    over = 0
    for x, y, turn in found:
        reach = half * (abs(math.cos(turn)) + abs(math.sin(turn)))
        assert abs(y) >= PATH_HALF + reach - 1e-6
        assert abs(x) <= 30 - reach + 1e-6
        assert abs(y) <= 20 - reach + 1e-6
        over += abs(y) - 3.0 < PATH_HALF  # the crown's half width is 3 m
    assert over >= 3  # some crowns do reach over


def test_wp_2_11c_3_a_car_does_not_hang_over_the_path(tmp_path: Path) -> None:
    for x, y, turn in placed(CAR, tmp_path):
        cos, sin = math.cos(turn), math.sin(turn)
        for a in (-2.2, 2.2):
            for b in (-0.9, 0.9):
                corner_x, corner_y = x + a * cos - b * sin, y + a * sin + b * cos
                assert abs(corner_y) >= PATH_HALF - 1e-6
                assert abs(corner_y) <= 20 + 1e-6
                assert abs(corner_x) <= 30 + 1e-6


def test_wp_2_11c_3_contact_follows_the_scale() -> None:
    """Vertices below 0.5 m after scaling: a shelf 2 m wide at 0.4 m and one 6 m wide at 1.2 m
    over a 0.2 m foot."""
    points = [
        (x * w, y * w, z)
        for w, z in ((0.1, 0), (1, 0.4), (3, 1.2))
        for x in (-1, 1)
        for y in (-1, 1)
    ]
    contact = Contact(np.array(points, dtype=np.float64))
    assert contact.box(1.0) == ((-1.0, -1.0), (1.0, 1.0))
    assert contact.box(2.0) == ((-0.1, -0.1), (0.1, 0.1))  # 0.8 m up now: above
    assert contact.box(0.3) == ((-3.0, -3.0), (3.0, 3.0))  # 0.36 m up: below
    assert contact.box(1e-9) == ((-3.0, -3.0), (3.0, 3.0))


def test_wp_2_11c_3_a_sphere_touches_with_its_cross_section_below_half_a_metre() -> None:
    ball = {"geometry": {"type": "sphere", "radius_m": 2}, "material": "m", "semantic_class": "t"}
    spec = document({"count": 60, "not_on": ["path"], "choices": [ball]}, LAYERS)
    foot = math.sqrt(0.5 * (2 * 2 - 0.5))
    away = [
        abs(o.transform.translation_m[1]) - PATH_HALF for o in expand_scatter(spec).objects.values()
    ]
    assert min(away) >= foot - 0.01
    assert min(away) < 2.0  # closer than its radius


def test_wp_2_11c_3_check_judges_a_mesh_at_its_origin() -> None:
    """``orss check`` opens no mesh: a narrow island holds origins, not the car."""
    car = {
        "geometry": {"type": "mesh", "path": "car.obj"},
        "material": "m",
        "semantic_class": "t",
    }
    entry = {"count": 2, "min_spacing_m": 1.0, "on": ["island"], "choices": [car]}
    assert scatter_problems(document(entry, [area("island", 0, 0, 3, 3)])) == []


def test_wp_2_11c_3_a_mesh_that_cannot_be_read_for_its_outline_is_named(tmp_path: Path) -> None:
    with pytest.raises(SpecValidationError, match="no faces"):
        placed("v 0 0 0\nv 1 0 0\nv 0 1 1\n", tmp_path)


def lawn_with(entry: dict[str, Any], **params: Any) -> SceneSpec:
    made = lawn(**params)
    cylinder = {
        "geometry": {"type": "cylinder", "radius_m": 0.05, "height_m": 0.3},
        "material": next(iter(made["materials"])),
        "semantic_class": "tuft",
    }
    size = made["materials"][made["ground"]["material"]]["area"]["size_m"]
    made["scatter"] = {
        "tufts": {
            "region": {"type": "rectangle", "center_m": [0, 0], "size_m": size},
            "choices": [cylinder],
            **entry,
        }
    }
    return SceneSpec.model_validate_json(json.dumps(made))


def lawn_layers() -> list[str]:
    made = lawn()
    return [x["name"] for x in made["materials"][made["ground"]["material"]]["layers"]]


@pytest.mark.parametrize("name", lawn_layers())
def test_wp_2_11c_3_the_lawn_recipes_layers_can_be_named_or_say_why(name: str) -> None:
    spec = lawn_with({"count": 1, "not_on": [name]})
    problems = scatter_problems(spec)
    # At the default condition these are too faint ever to cover half a point: mowing and
    # desire_margin by their strength, the others by so little coverage spread so wide.
    faint = {"mowing": "strength", "desire_margin": "strength"}
    faint |= dict.fromkeys(("dry_areas", "bare_straw", "bare_patches"), "spread")
    if name in faint:
        [problem] = problems
        assert f"layers.{lawn_layers().index(name)}.{faint[name]} is" in problem.message
    else:
        assert problems == []


@pytest.mark.parametrize(
    ("name", "params"),
    [(n, {"condition": 1.0}) for n in ("trampled", "bare_patches", "dry_areas", "desire_lines")],
)
def test_wp_2_11c_3_a_soft_layer_holds_its_copies_where_it_covers_half(
    name: str, params: dict[str, Any]
) -> None:
    spec = lawn_with({"count": 20, "min_spacing_m": 0.1, "on": [name]}, **params)
    surface = spec.materials[spec.ground.material]
    index = [x.name for x in surface.layers].index(name)  # type: ignore[union-attr]
    field = layer_field(spec, spec.ground.material, surface, index)  # type: ignore[arg-type]
    feet = np.array(
        [
            o.transform.translation_m[:2]
            for k, o in expand_scatter(spec).objects.items()
            if k.startswith("tufts")
        ]
    )
    assert len(feet) == 20
    assert (field.evaluate(feet) >= SHOWS_AT).all()
    around = feet + np.random.default_rng(1).uniform(-5, 5, feet.shape)
    assert (field.evaluate(around) < SHOWS_AT).any()  # not everywhere: the claim says something


def test_wp_2_11c_3_the_density_off_a_soft_layer_is_as_asked() -> None:
    """The oracle: the share of the region where the layer's own field is below a half, on a
    fine grid. Copies 0.1 m across, so their foot is nearly a point."""
    blotches = {
        "type": "noise",
        "name": "blotches",
        "material": "m",
        "coverage": 0.4,
        "scales_m": [6.0, 2.0],
        "softness": 0.8,
    }
    entry = {
        "density_per_ha": 1000.0,
        "min_spacing_m": 0.1,
        "not_on": ["blotches"],
        "choices": [
            {
                "geometry": {"type": "cylinder", "radius_m": 0.001, "height_m": 1},
                "material": "m",
                "semantic_class": "t",
            }
        ],
    }
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(2012).spawn(30)]
    counts, expected = [], []
    xs, ys = np.meshgrid(np.arange(-29.975, 30, 0.05), np.arange(-19.975, 20, 0.05))
    grid = np.column_stack([xs.ravel(), ys.ravel()])
    spec = document(entry, [blotches])
    surface = spec.materials["yard"]
    for seed in seeds:
        spec = document(entry, [blotches], seed)
        counts.append(len(expand_scatter(spec).objects))
    field = layer_field(spec, "yard", surface, 0)  # type: ignore[arg-type]
    expected = 1000.0 * 0.24 * float((field.evaluate(grid) < SHOWS_AT).mean())
    error = np.std(counts, ddof=1) / math.sqrt(len(counts))
    assert abs(np.mean(counts) - expected) / error < 5


def test_wp_2_11c_3_looking_at_the_ground_has_a_budget_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ball = {"geometry": {"type": "sphere", "radius_m": 1}, "material": "m", "semantic_class": "t"}
    spec = document({"count": 20, "not_on": ["path"], "choices": [ball]}, LAYERS)
    monkeypatch.setattr("orss.scene.scatter.MAX_CHECKS", 10_000)  # ground does not use these
    assert len(expand_scatter(spec).objects) == 20
    monkeypatch.setattr("orss.scene.scatter.MAX_GROUND_CHECKS", 1000)
    with pytest.raises(SpecValidationError, match="looking at the ground"):
        expand_scatter(spec)


def mixed_scene(layout: str) -> SceneSpec:
    """Two entries with soft ground, objects, turned and scaled copies and a polygon region."""
    blotches = {
        "type": "noise",
        "name": "blotches",
        "material": "m",
        "coverage": 0.45,
        "scales_m": [7.0, 2.0],
        "softness": 0.8,
    }
    choices = [
        {
            "geometry": {"type": "box", "size_m": [3, 1.5, 1]},
            "material": "m",
            "semantic_class": "a",
        },
        {"geometry": {"type": "sphere", "radius_m": 1.2}, "material": "m", "semantic_class": "b"},
    ]
    entry: dict[str, Any] = {"not_on": ["blotches"], "scale": [0.6, 1.4], "choices": choices}
    if layout == "count":
        entry |= {"count": 35, "min_spacing_m": 4.0}
    elif layout == "density":
        entry |= {"density_per_ha": 350.0, "min_spacing_m": 3.5}
    elif layout == "rows":
        entry |= {"layout": {"type": "rows", "spacing_along_m": 5, "spacing_between_m": 5}}
    if layout == "polygon":
        region = {"type": "polygon", "vertices_m": [[-30, -20], [30, -20], [0, 20]]}
        entry |= {"count": 14, "min_spacing_m": 3.5, "region": region}
    spec = document(entry, [blotches], seed=4)
    house = {
        "geometry": {"type": "box", "size_m": [10, 8, 6]},
        "transform": {"translation_m": [5, 5, 3]},  # in the way of both entries
        "material": "m",
        "semantic_class": "building",
        "instance_id": 1,
    }
    data = spec.model_dump(mode="json", by_alias=True, exclude_unset=True)
    data["objects"] = {"house": house}
    second = {**data["scatter"]["e"], "seed": 9}
    if "center_m" in second["region"]:
        second["region"] = {**second["region"], "center_m": [70, 0]}
    else:
        second["region"] = {"type": "polygon", "vertices_m": [[40, -20], [100, -20], [70, 20]]}
    data["scatter"]["f"] = second
    return SceneSpec.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("layout", ["count", "density", "rows", "polygon"])
def test_wp_2_11c_3_results_do_not_depend_on_how_many_places_are_looked_at_together(
    layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = mixed_scene(layout)
    found = []
    for block, rounds, viable in ((1024, 32, 2), (1, 32, 2), (7, 3, 1), (64, 1, 5)):
        monkeypatch.setattr("orss.scene.scatter.GROUND_BLOCK", block)
        monkeypatch.setattr("orss.scene.scatter._ROUNDS", rounds)
        monkeypatch.setattr("orss.scene.scatter._VIABLE", viable)
        monkeypatch.setattr("orss.scene.scatter._PLACEMENTS_KEPT", 0)
        found.append(expand_scatter(spec).model_dump_json())
    assert len(json.loads(found[0])["objects"]) > 10
    assert found[1:] == found[:1] * 3


def test_wp_2_11c_3_checking_and_then_expanding_places_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    real = scatter._placement
    monkeypatch.setattr("orss.scene.scatter._placement", lambda *a: calls.append(1) or real(*a))
    spec = mixed_scene("count")
    scatter._PLACEMENTS.clear()
    assert all(p.severity is Severity.WARNING for p in scatter_problems(spec))
    first = expand_scatter(spec)
    sun = {"type": "angles", "solar_zenith_deg": 50, "solar_azimuth_deg": 10}
    data = {**spec.model_dump(mode="json", by_alias=True, exclude_unset=True), "sun": sun}
    moved = expand_scatter(SceneSpec.model_validate_json(json.dumps(data)))
    assert len(calls) == 1  # the sun places nothing
    assert moved.objects == first.objects
    other = data | {"seed": 5}
    expand_scatter(SceneSpec.model_validate_json(json.dumps(other)))
    assert len(calls) == 2


def test_wp_2_11c_3_a_changed_mesh_is_placed_again(tmp_path: Path) -> None:
    narrow = placed(TREE, tmp_path)
    wide = placed(TREE.replace("0.2", "1.2"), tmp_path)
    assert narrow != wide
