"""WP-1.13c part 1: layered surfaces in scene documents and their compiled weights."""

import hashlib
import math
import pickle
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import yaml

from orss.errors import InvalidSurfaceParameterError
from orss.scene.catalog import MaterialCatalog
from orss.scene.layered import CompiledScene, CompiledSurface, compile_scene
from orss.scene.scatter import expand_scatter
from orss.scene.spec.models import SceneSpec
from orss.scene.surface import layer_weights
from orss.services.specs.documents import check_data

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = ("car_park_worn", "lawn_worn")


def scene(layers: list[dict[str, Any]] | None = None, **surface: Any) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
        "ground": {"material": "lot", "semantic_class": "road"},
        "materials": {
            "asphalt": {"reflectance": 0.1},
            "paint": {"reflectance": 0.6},
            "soil": {"reflectance": 0.3},
            "lot": {
                "type": "layered",
                "base": {"material": "asphalt"},
                "layers": layers or [],
                **surface,
            },
        },
    }


def compiled(document: dict[str, Any]) -> CompiledScene:
    return compile_scene(SceneSpec.model_validate(document))


def points(n: int, extent: float = 40.0, seed: int = 1) -> npt.NDArray[np.float64]:
    return np.random.default_rng(seed).uniform(0.0, extent, (n, 2))


def abundances(
    compiled_scene: CompiledScene, surface: CompiledSurface, at: Any
) -> dict[str, float]:
    """Mean area fraction of each material label (brightness copies added together)."""
    out: dict[str, float] = {}
    for index, row in zip(surface.indices, surface.weights(at).mean(axis=1), strict=True):
        name = compiled_scene.materials[index].material_id
        out[name] = out.get(name, 0.0) + float(row)
    return out


def example(name: str) -> dict[str, Any]:
    text = (REPO / "examples" / "scenes" / f"{name}.yaml").read_text("utf-8")
    document: dict[str, Any] = yaml.safe_load(text)
    return document


# --------------------------------------------------------------------------- the interface


def test_plain_material_compiles_to_one_row_of_ones() -> None:
    document = scene()
    document["ground"]["material"] = "asphalt"
    result = compiled(document)
    weights = result.surface(0).weights(points(7))
    assert np.array_equal(weights, np.ones((1, 7)))
    assert [m.material_id for m in result.materials] == ["asphalt"]


@pytest.mark.parametrize("name", EXAMPLES)
def test_weights_sum_to_one_and_materials_are_not_repeated(name: str) -> None:
    result = compiled(example(name))
    keys = [(m.material_id, m.factor) for m in result.materials]
    assert len(keys) == len(set(keys))
    at = points(50_000, 22.0)
    for surface in result.surfaces:
        weights = surface.weights(at)
        assert weights.shape == (len(surface.indices), len(at))
        assert weights.min() >= 0.0
        assert np.abs(weights.sum(axis=0) - 1.0).max() <= 1e-12


@pytest.mark.parametrize("name", EXAMPLES)
def test_compiled_scene_survives_pickling(name: str) -> None:
    result = compiled(example(name))
    at = points(5000, 22.0)
    expected = result.surface(0).weights(at)
    again = pickle.loads(pickle.dumps(result))  # noqa: S301 - our own bytes
    assert np.array_equal(again.surface(0).weights(at), expected)


def test_same_document_gives_same_weights_in_another_process() -> None:
    code = """
import hashlib, sys, numpy as np, yaml
from orss.scene.layered import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.scene.surface import layer_weights
c = compile_scene(SceneSpec.model_validate(yaml.safe_load(open(sys.argv[1]))))
at = np.random.default_rng(1).uniform(0.0, 22.0, (20000, 2))
for i in sorted({a[2] for a in c.assignments}):
    print(hashlib.sha256(np.round(c.surfaces[i].weights(at), 12).tobytes()).hexdigest())
print([(m.material_id, m.factor) for m in c.materials])
"""
    path = REPO / "examples" / "scenes" / "car_park_worn.yaml"
    other = subprocess.run(
        [sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=True
    ).stdout.split("\n")
    result = compiled(example("car_park_worn"))
    at = points(20_000, 22.0)
    here = [
        hashlib.sha256(np.round(result.surfaces[i].weights(at), 12).tobytes()).hexdigest()
        for i in sorted({a[2] for a in result.assignments})
    ]
    assert other[: len(here)] == here
    assert other[len(here)] == str([(m.material_id, m.factor) for m in result.materials])


@pytest.mark.parametrize("name", EXAMPLES)
def test_round_trip_through_yaml(name: str) -> None:
    spec = SceneSpec.model_validate(example(name))
    text = yaml.safe_dump(spec.model_dump(mode="json", by_alias=True, exclude_none=True))
    again = SceneSpec.model_validate(yaml.safe_load(text))
    assert again == spec
    at = points(5000, 22.0)
    assert np.array_equal(
        compile_scene(again).surface(0).weights(at), compile_scene(spec).surface(0).weights(at)
    )


def test_unknown_instance_and_bad_points_are_refused() -> None:
    result = compiled(scene())
    with pytest.raises(InvalidSurfaceParameterError, match="instance_id"):
        result.surface(99)
    with pytest.raises(InvalidSurfaceParameterError, match="points_m"):
        result.surface(0).weights(np.zeros(3))


# --------------------------------------------------------------------------- seeds


BLOTCHES = {"type": "noise", "material": "soil", "coverage": 0.3, "scales_m": [3, 0.5]}
STAINS = {"type": "spots", "material": "paint", "density_per_m2": 0.1}
REPAIRS = {"type": "patches", "material": "soil", "coverage": 0.1}


@pytest.mark.parametrize("named", [False, True], ids=["unnamed", "named"])
def test_inserting_a_layer_leaves_the_others_unchanged(named: bool) -> None:
    layers = [dict(BLOTCHES), dict(STAINS), dict(BLOTCHES)]
    if named:
        for number, layer in enumerate(layers):
            layer["name"] = f"layer_{number}"
    at = points(20_000)
    before = compiled(scene(layers)).surface(0).coverages(at)
    for position in range(4):
        with_new = [*layers[:position], dict(REPAIRS), *layers[position:]]
        after = compiled(scene(with_new)).surface(0).coverages(at)
        assert np.array_equal(np.delete(after, position, axis=0), before)
    # Two identical layers do not share a pattern.
    assert not np.array_equal(before[0], before[2])


def test_named_layer_keeps_its_pattern_when_edited_and_seeds_are_used() -> None:
    at = points(20_000)

    def cover(document: dict[str, Any]) -> npt.NDArray[np.float64]:
        return compiled(document).surface(0).coverages(at)

    first = cover(scene([{**BLOTCHES, "name": "dirt"}]))
    edited = cover(scene([{**BLOTCHES, "name": "dirt", "coverage": 0.5}]))
    assert np.all(edited >= first - 1e-12)  # the same blotches, larger
    other = scene([{**BLOTCHES, "name": "dirt"}])
    other["seed"] = 1
    assert not np.array_equal(cover(other), first)
    fixed = cover(scene([{**BLOTCHES, "seed": 5}]))
    moved = scene([{**BLOTCHES, "seed": 5}])
    moved["seed"] = 1
    assert np.array_equal(cover(moved), fixed)


# --------------------------------------------------------------------------- amounts


def _stationary(document: dict[str, Any]) -> dict[str, Any]:
    """The document with only the layers that act everywhere alike (no geometry, no masks)."""
    document = deepcopy(document)
    for material in document["materials"].values():
        if "layers" in material:
            material["layers"] = [
                layer
                for layer in material["layers"]
                if layer["type"] in ("noise", "patches") and "masks" not in layer
            ]
            for layer in material["layers"]:
                layer.pop("seam", None)
    return document


def _documented(name: str) -> dict[str, float]:
    text = (REPO / "examples" / "scenes" / f"{name}.yaml").read_text("utf-8")
    found = [line.split() for line in text.splitlines() if line.startswith("# abundance:")]
    return {words[2]: float(words[3]) for words in found}


@pytest.mark.parametrize("name", EXAMPLES)
def test_mean_abundance_matches_the_numbers_in_the_document(name: str) -> None:
    """Over 30 scene seeds the mean abundance of each material matches the closed form the
    document states (``w_k = c_k prod (1 - c_j)``). The absolute tolerance, 0.004, covers the
    finite area measured (60 m by 60 m) and the noise threshold's calibration (0.002)."""
    document = _stationary(example(name))
    expected = _documented(name)
    assert math.fsum(expected.values()) == pytest.approx(1.0, abs=1e-9)
    at = points(40_000, 60.0, seed=4)
    seeds = np.random.SeedSequence(2026).generate_state(30, np.uint32)
    runs = []
    for seed in seeds:
        document["seed"] = int(seed)
        result = compiled(document)
        runs.append(abundances(result, result.surface(0), at))
    for material, value in expected.items():
        values = np.array([run.get(material, 0.0) for run in runs])
        error = values.std(ddof=1) / math.sqrt(len(values))
        assert abs(values.mean() - value) < 5 * error + 0.001, (material, values.mean(), value)
        assert values.mean() == pytest.approx(value, abs=0.004), material


def test_brightness_keeps_the_mean_and_gives_the_requested_variation() -> None:
    document = scene()
    document["materials"]["lot"]["base"]["brightness"] = {"cv": 0.2, "scales_m": [3, 0.5]}
    result = compiled(document)
    surface = result.surface(0)
    weights = surface.weights(points(200_000, 300.0))
    factors = np.array([result.materials[i].factor for i in surface.indices])
    factor = factors @ weights
    assert factor.mean() == pytest.approx(1.0, abs=0.005)
    assert factor.std() / factor.mean() == pytest.approx(0.2, abs=0.005)
    assert {result.materials[i].material_id for i in surface.indices} == {"asphalt"}


def test_blend_shares_are_the_mean_abundances() -> None:
    base = {"blend": [{"material": "asphalt", "share": 0.7}, {"material": "soil", "share": 0.3}]}
    result = compiled(scene(base=base | {"scales_m": [4, 1]}))
    found = abundances(result, result.surface(0), points(100_000, 300.0))
    assert found["asphalt"] == pytest.approx(0.7, abs=0.02)
    layer = {
        "type": "blend",
        "coverage": 0.5,
        "scales_m": [4, 1],
        "blend": [{"material": "paint", "share": 0.5}, {"material": "soil", "share": 0.5}],
    }
    result = compiled(scene([layer]))
    found = abundances(result, result.surface(0), points(100_000, 300.0))
    assert found["asphalt"] == pytest.approx(0.5, abs=1e-12)
    assert found["paint"] == pytest.approx(0.25, abs=0.02)


@pytest.mark.parametrize("left", [0.98, 0.7, 0.3])
def test_paint_left_is_the_fraction_of_paint_that_stays(left: float) -> None:
    bays = {"type": "bays", "start_m": [0, 0], "count": 60, "width_m": 0.2}
    rng = np.random.default_rng(3)
    # Points on the dividing lines, away from their ends.
    x = 2.4 * rng.integers(0, 61, 100_000) + rng.uniform(-0.07, 0.07, 100_000)
    at = np.stack([x, rng.uniform(0.3, 4.5, 100_000)], axis=1)
    measured = []
    for seed in np.random.SeedSequence(7).generate_state(8, np.uint32):
        layer = {"type": "markings", "material": "paint", "strokes": [bays], "paint_left": left}
        layer["seed"] = int(seed)
        measured.append(compiled(scene([layer])).surface(0).coverages(at).mean())
    assert np.mean(measured) == pytest.approx(left, abs=0.03)


def test_spot_share_is_the_share_of_places_stained() -> None:
    centres = [[x * 3.0, y * 3.0] for x in range(20) for y in range(20)]
    layer = {"type": "spots", "material": "soil", "centers_m": centres, "share": 0.4}
    cover = compiled(scene([layer])).surface(0).coverages(np.array(centres))
    assert (cover > 0).mean() == pytest.approx(0.4, abs=0.12)  # 400 places: 5 standard errors


# --------------------------------------------------------------------------- everything draws


def test_every_stroke_mask_and_layer_type_compiles() -> None:
    square = [[0, 0], [30, 0], [30, 30], [0, 30]]
    strokes = [
        {"type": "segment", "start_m": [1, 1], "end_m": [9, 1]},
        {"type": "polyline", "points_m": [[1, 3], [5, 3], [5, 6]]},
        {"type": "arc", "center_m": [12, 3], "radius_m": 2},
        {"type": "rectangle", "center_m": [18, 3], "size_m": [3, 2], "rotation_deg": 30},
        {"type": "arrow", "tail_m": [22, 3], "rotation_deg": 90},
        {"type": "crossing", "center_m": [26, 8]},
        {"type": "bays", "start_m": [2, 10], "count": 3, "back_line": True},
    ]
    footprint = {"center_m": [10, 20], "size_m": [4, 2]}
    masks = [
        {"type": "inside_polygon", "polygon_m": square},
        {"type": "near_edge", "polygon_m": square, "distance_m": 2},
        {"type": "near_polyline", "polylines_m": [[[0, 15], [30, 15]]], "distance_m": 1},
        {"type": "near_footprints", "footprints": [footprint], "distance_m": 1},
        {"type": "near_footprints", "footprints": [footprint], "invert": True},
    ]
    layers = [
        {"type": "markings", "material": "paint", "strokes": strokes},
        {"type": "cracks", "material": "soil", "pattern": "block", "spacing_m": 0.4,
         "area_fraction": 0.1},
        {"type": "paths", "material": "soil", "polylines_m": [[[0, 0], [30, 30]]]},
        *(
            {"type": "noise", "material": "soil", "coverage": 0.5, "masks": [mask]}
            for mask in masks
        ),
        {"type": "spots", "class": "soil.dry.*", "density_per_m2": 0.1, "masks": [masks[0]]},
        {"type": "patches", "material": "soil", "coverage": 0.2, "masks": [masks[0]],
         "seam": {"class": "roof.bitumen", "width_m": 0.1}},
    ]  # fmt: skip
    result = compiled(scene(layers))
    surface = result.surface(0)
    cover = surface.coverages(points(100_000, 30.0))
    assert surface.layer_names[-2:] == ("patches", "patches.seam")
    assert all(row.max() > 0 for row in cover), cover.max(axis=1)
    labels = {result.materials[i].material_id for i in surface.indices}
    assert {"class:soil.dry.*", "class:roof.bitumen"} <= labels


# --------------------------------------------------------------------------- per object


def yard(**choice: Any) -> dict[str, Any]:
    document = scene()
    document["seed"] = 4
    document["materials"]["red"] = {"reflectance": 0.2}
    document["scatter"] = {
        "cars": {
            "count": 200,
            "region": {"type": "rectangle", "size_m": [200, 200]},
            "seed": 2,
            "choices": [
                {
                    "geometry": {"type": "box", "size_m": [4, 2, 1.5]},
                    "semantic_class": "vehicle",
                    **choice,
                }
            ],
        }
    }
    return document


DRAWN: dict[str, Any] = {
    "materials": [{"material": "paint", "weight": 3}, {"material": "red"}],
    "dirt": {"material": "soil", "amount": [0.05, 0.25]},
}


def test_each_copy_draws_its_material_and_dirt_from_the_seeds_and_its_id() -> None:
    cars = expand_scatter(SceneSpec.model_validate(yard(**DRAWN))).objects
    materials = [c.material for c in cars.values()]
    assert materials.count("paint") / 200 == pytest.approx(0.75, abs=0.16)  # 5 standard errors
    amounts = np.array([c.dirt.amount for c in cars.values() if c.dirt])
    assert len(set(amounts)) == 200
    assert amounts.min() >= 0.05
    assert amounts.max() <= 0.25

    more = yard(**DRAWN)
    more["scatter"]["cars"]["count"] = 100
    fewer = expand_scatter(SceneSpec.model_validate(more)).objects
    for key, car in fewer.items():
        assert (car.material, car.dirt) == (cars[key].material, cars[key].dirt)
    other = yard(**DRAWN)
    other["seed"] = 5
    changed = expand_scatter(SceneSpec.model_validate(other)).objects
    assert [c.material for c in changed.values()] != materials
    assert [c.transform for c in changed.values()] == [c.transform for c in cars.values()]


def test_dirt_is_an_even_mixture_and_the_label_keeps_the_drawn_material() -> None:
    result = compiled(yard(**DRAWN))
    cars = expand_scatter(SceneSpec.model_validate(yard(**DRAWN))).objects
    for car in list(cars.values())[:10]:
        assert car.dirt is not None
        surface = result.surface(car.instance_id)
        names = [result.materials[i].material_id for i in surface.indices]
        assert names == [car.material, "soil"]
        assert surface.weights(np.zeros((1, 2)))[:, 0] == pytest.approx(
            [1 - car.dirt.amount, car.dirt.amount], abs=1e-12
        )


def test_slots_and_the_fallback_material_have_surfaces() -> None:
    document = scene()
    document["objects"] = {
        "shed": {
            "geometry": {"type": "mesh", "path": "shed.obj"},
            "material": "paint",
            "slots": {"roof": "lot"},
            "semantic_class": "building",
            "instance_id": 3,
            "dirt": {"material": "soil", "amount": 0.5},
        }
    }
    result = compile_scene(SceneSpec.model_validate(document), {"shed.obj": ((0, 0, 0), (1, 1, 1))})
    assert len(result.surface(3, "roof").indices) == 2  # the layered asphalt and its dirt
    assert result.surface(3, "wall") is result.surface(3)


# --------------------------------------------------------------------------- invalid documents


CATALOG = MaterialCatalog.of(classes=["soil.wet", "soil.dry.sand"])


def _errors(document: dict[str, Any]) -> list[tuple[str, str]]:
    result = check_data(document, catalog=CATALOG)
    assert not result.ok, "expected errors"
    return [(i.path, i.message) for i in result.issues if i.severity == "error"]


LOT = "/materials/lot"
LAYER = f"{LOT}/layers/0"
PAINT = {"type": "segment", "start_m": [0, 0], "end_m": [1, 0]}
NOISE = {"type": "noise", "material": "soil", "coverage": 0.2}


@pytest.mark.parametrize(
    ("layer", "path", "says"),
    [
        ({**NOISE, "material": "sand"}, "/material", "is not in the materials table"),
        ({**NOISE, "material": "lot"}, "/material", "surfaces cannot be nested"),
        ({**NOISE, "class": "soil.dry"}, "/class", "not both"),
        ({"type": "noise", "coverage": 0.2}, "/material", "is required"),
        ({**NOISE, "coverage": 1.5}, "/coverage", "1"),
        ({**NOISE, "colour": "red"}, "/colour", "valid fields are"),
        ({"type": "wet", "material": "soil"}, "/type", "noise"),
        ({"type": "patches", "material": "soil"}, "/coverage", "density_per_m2"),
        ({**REPAIRS, "density_per_m2": 0.1}, "/density_per_m2", "not both"),
        ({**REPAIRS, "size_m": [3, 1]}, "/size_m", "minimum <= maximum"),
        ({"type": "cracks", "material": "soil", "spacing_m": 0.2}, "/spacing_m", "0.5"),
        ({"type": "cracks", "material": "soil", "spacing_m": 1, "width_m": 0.3}, "/width_m",
         "spacing_m / 4"),
        ({"type": "cracks", "material": "soil", "spacing_m": 1, "area_fraction": 0.2},
         "/area_fraction", "block"),
        ({"type": "cracks", "material": "soil", "spacing_m": 1, "pattern": "block"},
         "/area_fraction", "required"),
        ({"type": "cracks", "material": "soil", "spacing_m": 0.1, "width_m": 0.2,
          "pattern": "block", "area_fraction": 0.1}, "/width_m", "below spacing_m"),
        ({"type": "spots", "material": "soil"}, "/centers_m", "density_per_m2"),
        ({**STAINS, "strength": [0, 0]}, "/strength", "above 0"),
        ({"type": "markings", "material": "paint", "strokes": [PAINT], "wear": 0.5,
          "paint_left": 0.5}, "/paint_left", "not both"),
        ({"type": "markings", "material": "paint", "strokes": [{**PAINT, "end_m": [0, 0]}]},
         "/strokes/0/end_m", "differ"),
        ({"type": "markings", "material": "paint",
          "strokes": [{"type": "arc", "center_m": [0, 0], "radius_m": 0.01}]},
         "/strokes/0/radius_m", "width_m / 2"),
        ({"type": "markings", "material": "paint",
          "strokes": [{"type": "rectangle", "center_m": [0, 0], "size_m": [0.05, 1]}]},
         "/strokes/0/size_m", "width_m"),
        ({"type": "markings", "material": "paint",
          "strokes": [{"type": "arrow", "tail_m": [0, 0], "length_m": 0.5,
                       "head_width_m": 0.1}]}, "/strokes/0/length_m", "head_length_m"),
        ({"type": "markings", "material": "paint",
          "strokes": [{"type": "crossing", "center_m": [0, 0], "span_m": 0.2}]},
         "/strokes/0/span_m", "stripe"),
        ({"type": "markings", "material": "paint",
          "strokes": [{"type": "crossing", "center_m": [0, 0], "span_m": 9000,
                       "stripe_m": 0.1, "gap_m": 0.1}]}, "/strokes/0/span_m", "500"),
        ({**NOISE, "masks": [{"type": "near_polyline", "distance_m": 1, "fade_m": 2,
                              "polylines_m": [[[0, 0], [1, 0]]]}]},
         "/masks/0/fade_m", "at most"),
        ({**NOISE, "masks": [{"type": "near_footprints", "fade_m": 1,
                              "footprints": [{"center_m": [0, 0], "size_m": [1, 1]}]}]},
         "/masks/0/fade_m", "at most"),
        ({**NOISE, "masks": [{"type": "near_objects", "semantic_classes": ["vehicle"]}]},
         "/masks/0/semantic_classes", "no object"),
        ({"type": "spots", "material": "soil", "density_per_m2": 50, "diameter_m": [1, 2]},
         "", "lower the density"),
    ],
)  # fmt: skip
def test_invalid_layer_names_its_path(layer: dict[str, Any], path: str, says: str) -> None:
    errors = _errors(scene([layer]))
    assert any(p == LAYER + path and says in message for p, message in errors), errors


@pytest.mark.parametrize(
    ("surface", "path", "says"),
    [
        ({"base": {}}, "/base/material", "is required"),
        ({"base": {"material": "soil", "blend": [{"material": "soil", "share": 0.5},
                                                 {"material": "paint", "share": 0.5}]}},
         "/base/material", "blend"),
        ({"base": {"blend": [{"material": "soil", "share": 0.5},
                             {"material": "paint", "share": 0.2}]}}, "/base/blend", "add to 1"),
        ({"base": {"blend": [{"material": "sand", "share": 0.5},
                             {"material": "paint", "share": 0.5}]}},
         "/base/blend/0/material", "is not in the materials table"),
        ({"layers": [{"type": "blend", "blend": [{"material": "soil", "share": 0.5},
                                                 {"material": "paint", "share": 0.4}]}]},
         "/layers/0/blend", "add to 1"),
        ({"layers": [{**NOISE, "name": "a"}, {**NOISE, "name": "a"}]},
         "/layers/1/name", "layer name"),
        ({"layers": [NOISE, {**NOISE, "coverage": 1}]}, "/layers/0", "hidden entirely"),
        ({"base": {"material": "paint", "brightness": {"cv": 0.35}},
          "layers": [{**NOISE, "coverage": 0.1}],
          }, "/base/brightness/cv", "cannot exceed 1"),
    ],
)  # fmt: skip
def test_invalid_surface_names_its_path(surface: dict[str, Any], path: str, says: str) -> None:
    document = scene()
    document["materials"]["paint"]["reflectance"] = 0.8
    document["materials"]["lot"].update(surface)
    errors = _errors(document)
    assert any(p == LOT + path and says in message for p, message in errors), errors


def test_marking_outside_the_surface_is_an_error_and_partly_outside_a_warning() -> None:
    area = {"type": "rectangle", "center_m": [5, 5], "size_m": [10, 10]}

    def layer(start: list[float], end: list[float]) -> dict[str, Any]:
        stroke = {"type": "segment", "start_m": start, "end_m": end}
        return {"type": "markings", "material": "paint", "strokes": [stroke]}

    errors = _errors(scene([layer([20, 0], [30, 0])], area=area))
    assert errors[0][0] == f"{LAYER}/strokes/0"
    assert "entirely outside" in errors[0][1]
    partly = check_data(scene([layer([5, 5], [30, 5])], area=area))
    assert partly.ok
    assert [(i.path, "partly" in i.message) for i in partly.issues] == [
        (f"{LAYER}/strokes/0", True)
    ]
    # A polygon area, and a marking on its edge.
    polygon = {"type": "polygon", "vertices_m": [[0, 0], [10, 0], [10, 10], [0, 10]]}
    assert check_data(scene([layer([0, 0], [10, 0])], area=polygon)).issues == ()


def test_marking_off_the_plane_that_uses_the_surface() -> None:
    document = scene([{"type": "markings", "material": "paint", "strokes": [PAINT]}])
    document["ground"]["material"] = "asphalt"
    document["objects"] = {
        "deck": {
            "geometry": {"type": "plane", "size_m": [4, 4]},
            "transform": {"translation_m": [20, 0, 1]},
            "material": "lot",
            "semantic_class": "road",
            "instance_id": 1,
        }
    }
    assert _errors(document)[0][0] == f"{LAYER}/strokes/0"


def test_layered_surface_on_a_steep_shape_is_warned_about() -> None:
    document = scene()
    document["objects"] = {
        "tank": {
            "geometry": {"type": "cylinder", "radius_m": 1, "height_m": 2},
            "material": "lot",
            "semantic_class": "tank",
            "instance_id": 1,
        }
    }
    result = check_data(document)
    assert result.ok
    assert [(i.path, i.code) for i in result.issues] == [("/objects/tank/material", "approximated")]


def test_near_objects_mask_needs_outlines() -> None:
    layer = {**NOISE, "masks": [{"type": "near_objects", "semantic_classes": ["vehicle"]}]}
    document = yard(material="paint")
    document["materials"]["lot"]["layers"] = [layer]
    result = compiled(document)
    assert result.surface(0).coverages(points(20_000, 100.0) - 50).max() > 0
    document["scatter"]["cars"]["choices"][0]["geometry"] = {"type": "mesh", "path": "car.obj"}
    errors = _errors(document)
    assert any("near_footprints" in message for _, message in errors), errors


def test_shape_and_time_limits_are_stated() -> None:
    dense = {"type": "cracks", "material": "soil", "spacing_m": 0.5}
    area = {"type": "rectangle", "size_m": [100_000, 100_000]}
    errors = _errors(scene([dense], area=area))
    assert any("shapes over the surface" in message for _, message in errors), errors
    scales = [8, 4, 2, 1, 0.5, 0.25, 0.12, 0.06]
    slow = [{"type": "noise", "material": "soil", "coverage": 0.1, "scales_m": scales}] * 32
    errors = _errors(scene(slow))
    assert any("s per million points" in message for _, message in errors), errors


def test_drawn_and_dirt_references_are_checked() -> None:
    document = yard(materials=[{"material": "nothing"}], dirt={"material": "lot", "amount": [1, 0]})
    paths = {p for p, _ in _errors(document)}
    base = "/scatter/cars/choices/0"
    assert f"{base}/materials/0/material" in paths
    assert f"{base}/dirt/amount" in paths
    both = yard(material="paint", materials=[{"material": "paint"}])
    assert (f"{base}/materials") in {p for p, _ in _errors(both)}


def test_unknown_classes_inside_surfaces_and_dirt_are_named() -> None:
    layer = {"type": "noise", "class": "soil.wett", "coverage": 0.2}
    paths = {p for p, _ in _errors(scene([layer]))}
    assert f"{LAYER}/class" in paths
    document = yard(material="paint", dirt={"class": "soil.wett", "amount": [0, 1]})
    assert "/scatter/cars/choices/0/dirt/class" in {p for p, _ in _errors(document)}


def test_a_layers_class_does_not_change_its_pattern_and_has_its_own_rows() -> None:
    layer = {"type": "noise", "material": "paint", "coverage": 0.4}
    at = points(500)
    a = compiled(scene([layer])).surface(0)
    b = compiled(scene([layer | {"semantic_class": "road_marking"}])).surface(0)
    np.testing.assert_array_equal(a.coverages(at), b.coverages(at))
    assert set(a.row_classes) == {None}
    assert sorted(set(b.row_classes), key=str) == [None, "road_marking"]
    np.testing.assert_allclose(a.weights(at), b.weights(at), atol=1e-12)


@pytest.mark.parametrize("name", EXAMPLES)
def test_skipping_what_higher_layers_hide_changes_no_weight(name: str) -> None:
    surface = compiled(example(name)).surface(0)
    at = points(20_000, 22.0)
    by_layer = layer_weights(surface.coverages(at))
    plain = np.zeros((len(surface.indices), len(at)))
    for paint, cover in zip(surface._paints, by_layer, strict=True):
        paint._share(at, cover, plain)
    if surface._dirt_row >= 0:
        plain *= 1.0 - surface._dirt
        plain[surface._dirt_row] += surface._dirt
    np.testing.assert_allclose(surface.weights(at), plain, rtol=0, atol=1e-12)


def test_two_surfaces_with_the_same_layers_have_patterns_of_their_own() -> None:
    noise_layer = {"type": "noise", "material": "soil", "coverage": 0.4, "scales_m": [2, 0.5]}
    document = scene([noise_layer])
    document["materials"]["verge"] = deepcopy(document["materials"]["lot"])
    document["objects"] = {
        "slab": {
            "geometry": {"type": "plane", "size_m": [10, 10]},
            "transform": {"translation_m": [0, 0, 1]},
            "material": "verge",
            "semantic_class": "road",
            "instance_id": 1,
        }
    }
    result = compiled(document)
    at = points(4000)
    # where 0.4 of each surface is soil, independent patterns agree on 0.52 of points, not all
    one, two = (result.surface(i).coverages(at)[0] > 0.5 for i in (0, 1))
    assert 0.3 < np.mean(one == two) < 0.7
