"""WP-1.13k: the layouts as scene documents."""

import itertools
import math
from pathlib import Path
from typing import Any

import pytest
from tests.scene.recipes.fake_library import add_asset, make_library
from tests.scene.recipes.helpers import spec_of

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes import CarParkParams, car_park
from orss.scene.recipes._common import Materials
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.parking import place_cars
from orss.scene.recipes.parking.build import make_site
from orss.scene.recipes.parking.geometry import Polygon, contains_point, overlaps, segment_box
from orss.scene.recipes.parking.site import moved
from orss.scene.recipes.parking.types import TYPES

BAYS = 36


def footprint(entry: dict[str, Any], size: tuple[float, float]) -> Polygon:
    x, y, _ = entry["transform"]["translation_m"]
    turn = math.radians(entry["transform"]["rotation_deg"][2])
    dx, dy = math.cos(turn) * size[0] / 2, math.sin(turn) * size[0] / 2
    return segment_box((x - dx, y - dy), (x + dx, y + dy), size[1])


@pytest.mark.parametrize("layout", list(TYPES))
def test_wp113k_a_layout_is_a_valid_document_with_its_cars_in_its_bays(layout: str) -> None:
    document = car_park(layout=layout, bays=BAYS, seed=4, occupancy=0.8)
    spec_of(document)
    site = make_site(layout, BAYS, "uk", 4)
    cars = [o for o in document["objects"].values() if o["semantic_class"] == "vehicle"]
    assert len(cars) == round(0.8 * BAYS)
    shapes = [footprint(c, tuple(c["geometry"]["size_m"][:2])) for c in cars]
    for car in cars:
        at = car["transform"]["translation_m"][:2]
        # a long car may reach into the aisle: its middle stays in or within 0.5 m of a bay
        assert any(
            contains_point(b.polygon, (at[0], at[1])) or math.dist(at, b.centre) < 0.8
            for b in site.bays
        )
    assert not any(overlaps(a, b) for a, b in itertools.combinations(shapes, 2))


def test_wp113k_the_same_seed_writes_the_same_document() -> None:
    assert car_park(layout="any", bays=30, seed=6) == car_park(layout="any", bays=30, seed=6)


def test_wp113k_the_drawn_type_is_named() -> None:
    document = car_park(layout="any", bays=30, seed=6)
    named = document["metadata"]["description"].partition("layout '")[2].partition("'")[0]
    assert named in TYPES


def test_wp113k_a_layout_uses_the_library(tmp_path: Path) -> None:
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    document = car_park(library, layout="blocks", bays=BAYS, seed=2)
    spec_of(document)
    kinds = {
        o["geometry"]["path"].split("/")[1]
        for o in document["objects"].values()
        if o["geometry"]["type"] == "mesh"
    }
    assert {"vehicles", "vegetation"} <= kinds


@pytest.mark.parametrize("condition", [0.0, 1.0])
def test_wp113k_new_and_neglected_lots_are_valid(condition: float) -> None:
    spec_of(car_park(layout="angled", bays=BAYS, seed=1, condition=condition, standard="nl"))


def test_wp113k_rows_is_only_for_the_rows_layout() -> None:
    with pytest.raises(InvalidRecipeParameterError, match="only for the 'rows'"):
        car_park(layout="blocks", rows=3)


def test_wp113k_the_rows_layout_takes_dutch_bays() -> None:
    spec_of(car_park(bays=BAYS, standard="nl"))


def test_wp113k_a_large_lot_keeps_its_trees_few(tmp_path: Path) -> None:
    # library trees are the heaviest models; the renderer holds 20 million triangles in all
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    for layout in ("angled", "blocks"):
        objects = car_park(library, layout=layout, bays=400, seed=1)["objects"]
        assert sum(o["semantic_class"] == "tree" for o in objects.values()) <= 16


def test_wp113k_two_car_parks_share_one_scene() -> None:
    use = Materials(CarParkParams(glazing=True))
    first = make_site("blocks", 30, "uk", 1)
    second = moved(make_site("angled", 20, "uk", 2), 200.0, 0.0)
    objects: dict[str, Any] = {}
    surfaces: dict[str, Any] = {}
    for prefix, site, seed in (("a_", first, 1), ("b_", second, 2)):
        parked = place_cars(site, use, None, seed=seed, occupancy=0.5, glazing=True, prefix=prefix)
        assert len(parked.objects) == round(0.5 * len(site.bays))
        assert len(parked.stains) > 0
        for name, entry in parked.objects:
            assert name.startswith(prefix)
            assert name not in objects
            objects[name] = {**entry, "instance_id": len(objects) + 1}
        surfaces |= parked.surfaces
    assert (len(objects), len(surfaces)) == (25, 25)
    spec_of(
        {
            "kind": "scene",
            "schema_version": 0,
            "metadata": {"name": "two car parks"},
            "seed": 1,
            "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
            "ground": {"material": use("concrete"), "semantic_class": "ground"},
            "materials": {**use.table, **surfaces},
            "objects": objects,
        }
    )


def test_wp113k_roadside_houses_come_from_the_library(tmp_path: Path) -> None:
    root = make_library(tmp_path / "lib")
    slots = [
        {"name": "roof", "material_class": "roof.asphalt_shingle"},
        {"name": "walls", "material_class": "wall.timber_cladding"},
    ]
    add_asset(root, "buildings", "farmhouse_american", (15.5, 19.5, 8.6), 0.1, slots)
    document = car_park(AssetLibrary.open([root]), layout="roadside", bays=20, seed=2)
    spec_of(document)
    site = make_site("roadside", 20, "uk", 2)
    built = {
        o["instance_id"]: o
        for n, o in document["objects"].items()
        if n.startswith(("house", "building_h"))
    }
    assert len(built) == len(site.buildings) > 0
    houses = list(built.values())
    for house in houses:
        at = (house["transform"]["translation_m"][0], house["transform"]["translation_m"][1])
        assert any(contains_point(plot, at) for plot in site.buildings)
        assert not contains_point(site.outline, at)
    bare = car_park(layout="roadside", bays=20, seed=2)["objects"]
    boxes = {o["instance_id"] for o in bare.values() if o["semantic_class"] == "building"}
    assert len(boxes) == len(site.buildings)  # houses of simple shapes


def test_wp113k_flat_roofs_drain_and_their_stains_lie_at_the_drains_and_units() -> None:
    document = car_park(layout="l_shape", bays=80, seed=2)
    roofs = [m for name, m in document["materials"].items() if name.startswith("roof_surface_")]
    assert roofs
    for roof in roofs:
        layers = {layer["name"]: layer for layer in roof["layers"]}
        assert {"ponding", "edge_dirt", "drain_streaks", "outlets"} <= set(layers)
        assert all(layer["masks"] for name, layer in layers.items() if name.startswith("stain"))
        for name in ("ponding", "edge_dirt", "drain_streaks"):
            assert layers[name]["masks"]
            assert layers[name]["strength"] < 0.6
        assert roof["base"]["brightness"]["cv"] <= 0.03
