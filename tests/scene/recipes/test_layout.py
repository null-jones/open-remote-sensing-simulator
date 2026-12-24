"""Layout, geometry, determinism, overrides, size and time (acceptance criteria)."""

import math
import time
from typing import Any

import numpy as np
import pytest
from tests.scene.recipes.helpers import coverage, layers, spec_of

from orss.errors import InvalidRecipeParameterError
from orss.scene.layered import compile_scene
from orss.scene.recipes import car_park, lawn
from orss.scene.recipes.car_park import CarParkParams, accessible_bays, layout
from orss.scene.spec.surface_checks import estimate_seconds_per_million
from orss.scene.spec.surfaces import LayeredMaterial
from orss.services.geometry import check_geometry
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml
from orss.specs.codes import IssueCode

OUT_OF_BAY_M = 0.2
"""The furthest a car's corner may stick out of its bay."""


def _corners(box: dict[str, Any]) -> np.ndarray[Any, np.dtype[np.float64]]:
    length, width, _ = box["geometry"]["size_m"]
    x, y, _z = box["transform"]["translation_m"]
    angle = math.radians(box["transform"]["rotation_deg"][2])
    c, s = math.cos(angle), math.sin(angle)
    local = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [length / 2, width / 2]
    return np.asarray(local @ np.array([[c, s], [-s, c]]) + [x, y])


def _assert_sound(document: dict[str, Any]) -> None:
    result = check_text(dump_yaml(document), kind="scene")
    # the sets name spectra, which a check without a material pack cannot verify
    issues = [i for i in result.issues if i.code != IssueCode.UNVERIFIED_REFERENCE]
    assert not issues, [f"{i.path}: {i.message}" for i in issues]
    spec = spec_of(document)
    compile_scene(spec)
    report = check_geometry(spec)
    assert not report.problems, [p.message for p in report.problems]


@pytest.mark.parametrize("seed", range(50))
def test_car_parks_validate_and_cars_stand_in_their_bays(seed: int) -> None:
    rng = np.random.default_rng(np.random.SeedSequence([7, seed]))
    bays = int(rng.choice([4, 9, 24, 60, 101]))
    values = {
        "bays": bays,
        "condition": float(rng.choice([0.0, 0.3, 0.7, 1.0])),
        "occupancy": float(rng.choice([0.5, 1.0])),
        "standard": str(rng.choice(["uk", "us"])),
        "seed": seed,
    }
    document = car_park(**values)
    _assert_sound(document)
    plan = layout(CarParkParams(**values))
    cars = [o for o in document["objects"].values() if o["semantic_class"] == "vehicle"]
    assert len(cars) == round(values["occupancy"] * bays)
    taken = set()
    for car in cars:
        corners = _corners(car)
        x, y = corners.mean(axis=0)
        bay = next(
            b
            for b in plan.bays
            if b.x0 < x < b.x1 and min(b.y_open, b.y_back) < y < max(b.y_open, b.y_back)
        )
        assert bay not in taken  # one car a bay, so none overlap
        taken.add(bay)
        assert corners[:, 0].min() >= bay.x0 - OUT_OF_BAY_M
        assert corners[:, 0].max() <= bay.x1 + OUT_OF_BAY_M
        assert corners[:, 1].min() >= min(bay.y_open, bay.y_back) - OUT_OF_BAY_M
        assert corners[:, 1].max() <= max(bay.y_open, bay.y_back) + OUT_OF_BAY_M
    lines = [s for s in layers(document)["bay_lines"]["strokes"] if s["type"] == "segment"]
    upright = {round(s["start_m"][0], 2) for s in lines if s["start_m"][0] == s["end_m"][0]}
    for bay in plan.bays:  # a line on each side of every bay
        assert round(bay.x0, 2) in upright
        assert round(bay.x1, 2) in upright


@pytest.mark.parametrize("seed", range(50))
def test_lawns_validate_over_sizes_and_conditions(seed: int) -> None:
    rng = np.random.default_rng(np.random.SeedSequence([8, seed]))
    _assert_sound(
        lawn(
            width_m=float(rng.choice([12, 25, 40, 90])),
            depth_m=float(rng.choice([12, 30, 60])),
            condition=float(rng.choice([0.0, 0.3, 0.7, 1.0])),
            trees=int(rng.integers(0, 8)),
            seed=seed,
        )
    )


@pytest.mark.parametrize("bays", [24, 40])
def test_bay_count_and_marked_area_match_the_closed_form(bays: int) -> None:
    # One row: the lines are the sides of bays and hatched areas plus one at each end of each
    # of the two sides of the walkway, all of the bay's depth and 0.1 m wide.
    document = car_park(bays=bays, rows=1, paint_left=1.0, occupancy=0.0)
    plan = layout(CarParkParams(bays=bays, rows=1))
    assert len(plan.bays) == bays
    assert sum(b.accessible for b in plan.bays) == accessible_bays(bays)
    lines = bays + len(plan.hatches) + 2
    expected = lines * 4.8 * 0.1
    strokes = layers(document)["bay_lines"]["strokes"]
    assert len(strokes) == lines
    low, high = plan.rows[0][0], plan.rows[0][1]
    xs = [s["start_m"][0] for s in strokes]
    rng = np.random.default_rng(np.random.SeedSequence(9))
    box = (max(xs) - min(xs) + 1.0) * (high - low)
    points = rng.uniform((min(xs) - 0.5, low), (max(xs) + 0.5, high), (400_000, 2))
    share = float(coverage(document, "bay_lines", points).mean())
    error = box * math.sqrt(share * (1 - share) / len(points))
    assert abs(share * box - expected) < 0.005 * expected + 5 * error


def test_same_seed_same_bytes_and_another_seed_changes_only_the_pattern() -> None:
    for recipe in (car_park, lawn):
        a = dump_yaml(recipe(condition=0.6, seed=11))
        assert a == dump_yaml(recipe(condition=0.6, seed=11))
        assert a != dump_yaml(recipe(condition=0.6, seed=12))
    one, two = car_park(seed=11), car_park(seed=12)
    for name, layer in layers(one).items():
        other = layers(two)[name]
        for key in ("coverage", "paint_left", "density_per_m2", "area_fraction", "spacing_m"):
            if name != "patches":  # its coverage is relative to randomly placed zones
                assert layer.get(key) == other.get(key), (name, key)
    assert len(one["objects"]) == len(two["objects"])


@pytest.mark.parametrize(
    ("recipe", "override", "changed"),
    [
        (
            car_park,
            {"paint_left": 0.4},
            {"bay_lines", "accessible_marks", "aisle_marks"},
        ),
        (car_park, {"crack_m_per_m2": 1.5}, {"cracks", "cracks_sealed", "fatigue"}),
        (car_park, {"patch_share": 0.01}, {"patches"}),  # large shares are capped in the zones
        (car_park, {"oil_bay_share": 0.0}, {"oil_drips", "oil_stains"}),
        (car_park, {"tyre_tracks": 0.0}, {"tyre_tracks"}),
        (car_park, {"kerb_dirt": 0.0}, {"kerb_dirt"}),
        (car_park, {"dirt": 0.0}, {"dirt", "drip_line"}),
        (car_park, {"weeds": 0.0}, {"weeds"}),
        (car_park, {"litter_per_100m2": 0.0}, {"litter"}),
        (car_park, {"car_dirt": 0.0}, set()),
        (lawn, {"bare_soil": 0.3}, {"trampled"}),
        (lawn, {"desire_cover": 0.1}, {"desire_lines"}),
        (lawn, {"weeds_per_m2": 0.0}, {"weeds"}),
        (lawn, {"stripes": 0.0}, {"mowing"}),
        (lawn, {"litter_per_100m2": 0.0}, {"litter"}),
        (lawn, {"dry_grass": 0.6}, set()),
    ],
)
def test_an_override_changes_only_its_effect(
    recipe: Any, override: dict[str, float], changed: set[str]
) -> None:
    base = recipe(condition=0.8, seed=2)
    other = recipe(condition=0.8, seed=2, **override)
    before, after = layers(base), layers(other)
    differ = {n for n in before.keys() | after.keys() if before.get(n) != after.get(n)}
    assert differ <= changed
    assert differ or not changed or "dry_grass" in override
    if "car_dirt" not in override:
        assert base["objects"] == other["objects"]
    else:
        for name, thing in base["objects"].items():
            assert {**thing, "dirt": 0} == {**other["objects"][name], "dirt": 0}
    if "dry_grass" in override or "bare_soil" in override:
        name = base["ground"]["material"]
        assert base["materials"][name]["base"] != other["materials"][name]["base"]


@pytest.mark.parametrize(
    "extra", [{}, {"rows": 1}, {"standard": "us"}, {"rows": 1, "standard": "us"}]
)
def test_the_largest_car_park_is_within_the_checkers_limits(extra: dict[str, Any]) -> None:
    document = car_park(bays=400, condition=1.0, **extra)
    assert not check_text(dump_yaml(document), kind="scene").errors
    pavement = LayeredMaterial.model_validate(document["materials"]["pavement"])
    # the checker allows 30: the rest is room for layouts with more aisles (WP-1.13k)
    assert estimate_seconds_per_million(pavement) <= 24.0


def test_a_200_bay_car_park_is_quick_and_within_the_limits() -> None:
    start = time.perf_counter()
    text = dump_yaml(car_park(bays=200, condition=1.0))
    result = check_text(text, kind="scene")
    took = time.perf_counter() - start
    assert result.spec is not None
    assert not [i for i in result.issues if i.code != IssueCode.UNVERIFIED_REFERENCE]
    assert took < 5.0  # about 0.3 s alone; the margin is for a loaded machine
    assert len(text.encode()) < 4 * 1024 * 1024 // 4  # about 180 kB
    for name, material in result.spec.materials.items():  # type: ignore[union-attr]
        if name == "pavement":
            assert estimate_seconds_per_million(material) <= 30.0


@pytest.mark.parametrize("recipe", [car_park, lawn])
def test_a_person_can_edit_a_line_and_it_still_validates(recipe: Any) -> None:
    text = dump_yaml(recipe(seed=3))
    for old, new in (
        ("seed: 3\n", "seed: 4\n"),
        ("solar_zenith_deg: 40.0", "solar_zenith_deg: 55"),
    ):
        assert text.count(old) >= 1
        assert not check_text(text.replace(old, new, 1), kind="scene").errors
    line = next(x for x in text.splitlines() if x.strip().startswith(("coverage:", "density")))
    edited = text.replace(line, line.split(":")[0] + ": 0.02", 1)
    assert edited != text
    assert not check_text(edited, kind="scene").errors


@pytest.mark.parametrize(
    ("values", "parameter", "says"),
    [
        ({"bays": 3}, "bays", "greater than or equal to 4"),
        ({"bays": 500}, "bays", "400"),
        ({"rows": 40}, "rows", "12"),
        ({"bays": 6, "rows": 4}, "rows", "at most 3 rows"),
        ({"condition": 2}, "condition", "1"),
        ({"colour": "red"}, "colour", "bays"),
        ({"classes": {"soil": "soil.dry.loam"}, "spectra": "illustrative"}, "classes", "natural"),
        ({"classes": {"nope": "soil.dry.loam"}}, "classes", "roles are"),
    ],
)
def test_errors_name_the_parameter_and_what_is_valid(
    values: dict[str, Any], parameter: str, says: str
) -> None:
    with pytest.raises(InvalidRecipeParameterError) as caught:
        car_park(**values)
    assert caught.value.details["parameter"] == parameter
    assert says in str(caught.value)


def test_spectra_can_be_chosen_and_illustrative_ones_are_marked() -> None:
    natural = car_park()["materials"]
    # the soil under the grass is that of the ramp's set of spectra, unless the role is bound
    assert natural["soil"]["reflectance"]["type"] == "library"
    bound = car_park(classes={"soil": "soil.dry.loam"})["materials"]["soil"]["reflectance"]
    assert bound == {"type": "class", "class": "soil.dry.loam", "draw": "per_scene"}
    assert "illustrative_oil" in natural
    drawn = car_park(spectra="illustrative")
    assert all(
        m["reflectance"]["type"] == "tabulated"
        for n, m in drawn["materials"].items()
        if n.startswith("illustrative_")
    )
    assert "drawn by hand" in drawn["metadata"]["description"]
    measured = lawn(spectra="measured", classes={"soil": "soil.dry.sandy"})["materials"]
    assert measured["soil"]["reflectance"]["class"] == "soil.dry.sandy"
    spec_of(car_park(spectra="measured"))
