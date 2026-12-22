"""WP-2.10b: unmapped ground, planting, parked rows and what may not stand on what."""

import itertools
import math
from pathlib import Path
from typing import Any

import pytest
from tests.scene.recipes.fake_library import make_library
from tests.services.osm_scene.test_builder import FRAME, Map, valid

from orss.errors import SceneTooLargeError
from orss.osm import parse_osm
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.parking.geometry import overlaps, segment_box
from orss.services.osm_scene import (
    BuilderOptions,
    BuiltScene,
    builder,
    buildings,
    geometry,
    planting,
    scene_from_extract,
)

NO_WEAR = BuilderOptions(wear=0.0)


def built(made: Map, options: BuilderOptions = NO_WEAR, seed: int = 1) -> BuiltScene:
    found = made.build(options=options, seed=seed)
    valid(found)
    return found


def layer_at(scene: BuiltScene, x: float, y: float) -> str:
    """The name of the topmost ground layer at a point, ``base`` if none."""
    name = "base"
    for layer in scene.document["materials"]["ground_surface"]["layers"]:
        for mask in layer.get("masks", []):
            inside = any(
                geometry.inside((x, y), a["outer_m"])
                and not any(geometry.inside((x, y), h) for h in a.get("holes_m", []))
                for a in mask.get("areas", [])
            ) or any(
                geometry.distance_to_segment((x, y), a, b) <= line["width_m"] / 2
                for line in mask.get("lines", [])
                for a, b in itertools.pairwise(line["points_m"])
            )
            if inside:
                name = layer["name"]
    return name


def with_nodes(made: Map, *nodes: tuple[float, float, str, str]) -> BuiltScene:
    """The scene of the map with tagged nodes."""
    for x, y, _, _ in nodes:
        made.node(x, y)
    xml = made.extract_xml().decode()
    for x, y, key, value in nodes:
        start = xml.index(f'<node id="{made.node(x, y)}" ')
        end = xml.index("/>", start)
        xml = xml[:end] + f'><tag k="{key}" v="{value}"/></node>' + xml[end + 2 :]
    lat, lon = FRAME.from_local([-100, 100], [-100, 100])
    bbox = (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1]))
    scene = scene_from_extract(parse_osm(xml.encode()), bbox, 1, NO_WEAR)
    valid(scene)
    return scene


def named(scene: BuiltScene, prefix: str) -> dict[str, dict[str, Any]]:
    return {k: v for k, v in scene.document["objects"].items() if k.startswith(prefix)}


def at(entry: dict[str, Any]) -> tuple[float, float]:
    x, y = entry["transform"]["translation_m"][:2]
    return x, y


# --------------------------------------------------------------------------- unmapped ground


def test_a_narrow_gap_between_paving_and_a_building_takes_the_paving() -> None:
    made = Map()
    made.box(-30, -30, 0, 30, amenity="parking", surface="asphalt")
    made.box(8, -20, 20, 20, building="house")
    scene = built(made)
    assert layer_at(scene, 4, 0) == "gap_asphalt"
    assert layer_at(scene, 60, 60) == "base"
    assert any("paving taken from beside it" in line for line in scene.report)
    found = scene.document["provenance"]["layers"]["gap_asphalt"]
    assert found["assumed"] == ["ground cover"]


def test_a_wide_gap_and_the_far_side_of_a_building_are_not_paved() -> None:
    made = Map()
    made.box(-60, -30, -30, 30, amenity="parking")
    made.box(8, -20, 20, 20, building="house")  # 38 m from the parking
    made.box(-30, 40, -10, 50, building="house")  # behind: paving only to its south west
    scene = built(made)
    assert layer_at(scene, -10, 0) != "gap_asphalt"
    assert layer_at(scene, 25, 0) == "garden_ground"
    assert layer_at(scene, 60, -60) == "base"


def test_a_narrow_space_enclosed_by_paving_takes_it() -> None:
    made = Map()
    for box in ((-20, -20, 20, -3), (-20, 3, 20, 20), (-20, -3, -10, 3), (10, -3, 20, 3)):
        made.box(*box, amenity="parking", surface="paving_stones")
    scene = built(made)
    assert layer_at(scene, 0, 0) == "gap_concrete_paver"
    assert layer_at(scene, 0, 30) == "base"


def test_the_yard_of_a_shop_is_not_the_garden_of_a_house() -> None:
    made = Map()
    made.box(-60, -10, -40, 10, building="retail")
    made.box(40, -5, 50, 5, building="house")
    scene = built(made)
    assert layer_at(scene, -30, 0) == "yard_ground"
    assert layer_at(scene, 55, 0) == "garden_ground"
    assert layer_at(scene, 0, 50) == "base"


def test_other_ground_cover_choices_paint_no_surroundings() -> None:
    made = Map()
    made.box(-60, -10, -40, 10, building="retail")
    scene = built(made, BuilderOptions(wear=0, unmapped_ground="soil"))
    assert scene.document["materials"]["ground_surface"]["layers"] == []


def test_water_is_green_brown_not_blue() -> None:
    made = Map()
    made.box(0, 0, 10, 10, natural="water")
    spectrum = built(made).document["materials"]["illustrative_water"]["reflectance"]
    values = dict(zip(spectrum["wavelength_nm"], spectrum["values"], strict=True))
    assert values[550.0] > 1.5 * values[450.0]
    assert values[650.0] > values[450.0]


# --------------------------------------------------------------------------- parked rows


def lot() -> Map:
    made = Map()
    made.box(-40, -30, 40, 30, amenity="parking")
    for y in (-18, 0, 18):
        made.way([(-38, y), (38, y)], highway="service")
    made.box(-5, 34, 25, 50, building="retail")  # the door is to the north
    return made


def test_half_the_bays_are_used_and_rows_near_the_door_are_fuller() -> None:
    scene = built(lot())
    cars = named(scene, "park_")
    full = built(lot(), BuilderOptions(wear=0, occupancy=1.0))
    bays = len(named(full, "park_"))
    assert len(cars) == pytest.approx(0.5 * bays, abs=2)
    north = sum(1 for e in cars.values() if at(e)[1] > 0)
    assert north > 1.2 * (len(cars) - north)
    rows: dict[str, int] = {}
    for name in cars:
        row = name.split("_car_")[0].rsplit("_", 1)[1]
        rows[row] = rows.get(row, 0) + 1
    assert max(rows.values()) >= min(rows.values()) + 3


def test_bays_have_drip_lines_and_thin_bay_lines() -> None:
    layers = built(lot()).document["materials"]["ground_surface"]["layers"]
    drips = next(x for x in layers if x["name"].startswith("drip_lines"))
    lines = next(x for x in layers if x["name"].startswith("bay_lines"))
    assert drips["material"] == "illustrative_oil"
    assert {s["width_m"] for s in lines["strokes"]} == {0.12}


def test_a_planting_strip_between_back_to_back_rows_is_off_unless_asked_for() -> None:
    made = Map()
    made.box(-30, -22, 30, 22, amenity="parking")
    for y in (-8.3, 8.3):  # two rows of bays between the aisles, back to back at y = 0
        made.way([(-28, y), (28, y)], highway="service")
    assert not named(built(made), "planter_")
    scene = built(made, BuilderOptions(wear=0, assume_planting=True, occupancy=1.0))
    strips = named(scene, "planter_")
    assert strips
    assert all(abs(at(e)[1]) < 0.5 for e in strips.values())
    assert scene.document["provenance"]["objects"][next(iter(strips))]["assumed"] == ["planting"]


def test_cars_count_towards_the_object_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    cars = len(named(built(lot()), "park_"))
    monkeypatch.setattr(builder, "MAX_OBJECTS", cars)  # the shop makes one too many
    with pytest.raises(SceneTooLargeError, match=f"1 buildings and {cars} cars"):
        lot().build(options=NO_WEAR)


def test_too_many_buildings_are_refused_before_any_solid_is_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = Map()
    for i in range(8):
        made.box(10 * i - 40, 0, 10 * i - 35, 5, building="house")
        made.box(10 * i - 40, 0, 10 * i - 38, 2, building__part="yes")
    monkeypatch.setattr(buildings, "MAX_OBJECTS", 15)

    def never(*args: Any) -> None:
        raise AssertionError("a solid was made")

    monkeypatch.setattr(buildings, "_solids", never)
    with pytest.raises(SceneTooLargeError, match="at least 16 buildings"):
        made.build()


def test_outlines_covered_by_their_parts_are_not_counted_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = Map()
    for i in range(8):
        made.box(10 * i - 40, 0, 10 * i - 35, 5, building="house")
        made.box(10 * i - 40, 0, 10 * i - 35, 5, building__part="yes")
    monkeypatch.setattr(buildings, "MAX_OBJECTS", 8)
    assert len(named(built(made), "building")) == 8


# --------------------------------------------------------------------------- planting


def test_mapped_trees_lamps_and_hedges_stand_at_their_places() -> None:
    made = Map()
    made.way([(-50, 30), (-10, 30)], barrier="hedge", height="1.5")
    made.way([(0, -40), (42, -40)], natural="tree_row")
    scene = with_nodes(made, (10, 10, "natural", "tree"), (-10, -10, "highway", "street_lamp"))
    (tree,) = named(scene, "tree_n").values()
    (lamp,) = named(scene, "lamp_").values()
    assert at(tree) == pytest.approx((10, 10), abs=0.05)
    assert at(lamp) == pytest.approx((-10, -10), abs=0.05)
    hedge = list(named(scene, "hedge_").values())
    assert len(hedge) == 10  # 40 m in pieces of 4 m
    assert len({e["instance_id"] for e in hedge}) == 1  # one hedge, one thing
    corners = [p for e in hedge for p in e["geometry"]["outer_m"]]
    assert min(x for x, _ in corners) == pytest.approx(-50, abs=0.5)
    assert max(x for x, _ in corners) == pytest.approx(-10, abs=0.5)
    assert all(29.5 < y < 30.5 for _, y in corners)
    assert all(1.3 < e["geometry"]["top_m"] < 1.7 for e in hedge)
    assert len(named(scene, "tree_row_")) == 6
    assert not any("not built yet" in line for line in scene.report)


def test_nothing_stands_in_a_building_in_water_or_on_another_tree() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house")
    made.box(20, 0, 30, 10, natural="water")
    scene = with_nodes(
        made,
        (5, 5, "natural", "tree"),
        (25, 5, "natural", "tree"),
        (-20, 5, "natural", "tree"),
        (-20.2, 5, "natural", "tree"),
    )
    assert len(named(scene, "tree_n")) == 1
    assert any("3 mapped tree(s)" in line for line in scene.report)


def test_woods_hold_trees_clear_of_the_water_and_the_shed_in_them() -> None:
    made = Map()
    made.box(-40, -40, 40, 40, natural="wood")
    made.box(-10, -10, 10, 10, natural="water")
    made.box(20, 20, 30, 30, building="shed")
    scene = built(made)
    trees = named(scene, "wood_")
    assert 100 < len(trees) < 180
    for entry in trees.values():
        x, y = at(entry)
        assert -40 <= x <= 40
        assert -40 <= y <= 40
        assert not (-11 < x < 11 and -11 < y < 11)
        assert not (19 < x < 31 and 19 < y < 31)
    record = scene.document["provenance"]["objects"][next(iter(trees))]
    assert record["assumed"] == ["position", "size", "species"]
    assert record["elements"]
    places = [at(e) for e in trees.values()]
    assert min(math.dist(a, b) for a, b in itertools.combinations(places, 2)) > 0.69


def test_gardens_by_houses_hold_small_trees_and_the_same_in_a_larger_box() -> None:
    made = Map()
    for x in (-30, 0, 30):
        made.box(x, 0, x + 8, 8, building="house")
    scene = built(made)
    trees = named(scene, "garden_tree_")
    assert trees
    assert all(e["semantic_class"] == "tree" for e in trees.values())
    larger = made.build(half_m=150, options=NO_WEAR)
    assert set(trees) <= set(named(larger, "garden_tree_"))


def test_no_car_stands_on_another_on_a_tree_or_in_water() -> None:
    made = lot()
    made.way([(-60, -10), (60, -10)], waterway="ditch", width="2")
    scene = with_nodes(made, (0, 8, "natural", "tree"), (10, -23, "highway", "street_lamp"))
    boxes = []
    for entry in named(scene, "park_").values():
        length, width, _ = entry["geometry"]["size_m"]
        x, y = at(entry)
        turn = math.radians(entry["transform"]["rotation_deg"][2])
        ahead = (math.cos(turn) * length / 2, math.sin(turn) * length / 2)
        boxes.append(segment_box((x - ahead[0], y - ahead[1]), (x + ahead[0], y + ahead[1]), width))
    assert boxes
    assert not any(overlaps(a, b) for a, b in itertools.combinations(boxes, 2))
    water = segment_box((-60, -10), (60, -10), 2)
    assert not any(overlaps(a, water) for a in boxes)
    for name in ("tree_n", "lamp_"):
        (stem,) = named(scene, name).values()
        assert not any(geometry.inside(at(stem), box) for box in boxes)


def test_library_trees_are_the_light_level_and_stay_within_the_renderers_triangles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = AssetLibrary.open([make_library(tmp_path)])
    made = Map()
    made.box(-40, -40, 40, 40, natural="wood")
    lat, lon = FRAME.from_local([-100, 100], [-100, 100])
    bbox = (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1]))

    def scene(pixel_m: float) -> BuiltScene:
        options = BuilderOptions(wear=0, pixel_m=pixel_m)
        return scene_from_extract(parse_osm(made.extract_xml()), bbox, 1, options, library)

    every = named(scene(0.2), "wood_")
    assert {e["geometry"]["path"].rsplit("/", 1)[1] for e in every.values()} == {"l0.glb"}
    fine = named(scene(0.05), "wood_")
    assert {e["geometry"]["path"].rsplit("/", 1)[1] for e in fine.values()} == {"l1.glb"}

    counts = dict.fromkeys(planting.triangles(library), 1000000)
    monkeypatch.setattr(planting, "triangles", lambda library: counts)
    held = scene(0.2)
    assert len(named(held, "wood_")) == planting.MOST_TRIANGLES // 1_000_000
    assert any(f"of {len(every)} assumed tree(s) left out" in line for line in held.report)


def test_a_hedge_is_solid_to_its_mapped_width_and_stops_at_a_building() -> None:
    made = Map()
    made.way([(-30, 0), (30, 0)], barrier="hedge", width="1.6")
    made.box(-4, -5, 4, 5, building="house")
    hedge = named(built(made), "hedge_")
    corners = [p for e in hedge.values() for p in e["geometry"]["outer_m"]]
    assert all(abs(x) > 3.8 for x, _ in corners)
    assert max(abs(y) for _, y in corners) == pytest.approx(0.8, abs=0.1)


def test_the_edge_of_assumed_ground_has_no_stair_steps() -> None:
    import numpy as np

    from orss.services.osm_scene.unmapped import Raster

    raster = Raster(0.0, 0.0, 1.0, 40, 40)
    rows, columns = np.indices((40, 40))
    slope = (columns <= rows) & (rows < 30)  # a staircase of 1 m steps
    ((outer, holes),) = raster.outlines(slope, np.zeros((40, 40), bool))
    assert holes == []
    assert len(outer) <= 6  # one straight slope, not sixty corners
    ring = np.zeros((40, 40), bool)
    ring[5:25, 5:25] = True
    ring[10:20, 10:20] = False
    ((_, (hole,)),) = raster.outlines(ring, np.zeros((40, 40), bool))
    assert max(x for x, _ in hole) - min(x for x, _ in hole) == pytest.approx(10, abs=1.0)
    touching = np.zeros((40, 40), bool)
    touching[0:4, 0:4] = touching[4:8, 4:8] = True
    assert len(raster.outlines(touching, np.zeros((40, 40), bool))) == 2


def test_a_pond_has_a_kerb_and_a_darker_rim_and_grass_by_a_road_a_kerb() -> None:
    made = Map()
    made.box(-30, -30, -10, -10, natural="water")
    made.box(0, 2.75, 30, 20, landuse="grass")
    made.way([(-5, 0), (40, 0)], highway="residential")
    ground = built(made).document["materials"]["ground_surface"]["layers"]
    masks = {layer["name"]: layer["masks"][0] for layer in ground}
    kerbs = masks["kerbs"]["lines"]
    assert all(line["width_m"] == 0.12 for line in kerbs)
    ys = [y for line in kerbs for _, y in line["points_m"]]
    assert any(abs(y - 2.75) < 0.05 for y in ys)  # where the grass meets the road
    assert not any(abs(y - 20) < 0.05 for y in ys)  # and not where nothing is mapped
    (rim,) = masks["water_rim"]["lines"]
    assert all(-30 < x < -10 and -30 < y < -10 for x, y in rim["points_m"])


def test_a_playground_of_unknown_surface_is_not_all_sand() -> None:
    made = Map()
    made.box(-20, -20, 20, 20, leisure="playground")
    materials = built(made).document["materials"]["ground_surface"]["layers"]
    (layer,) = [x for x in materials if x["name"] == "leisure"]
    shares = {part["material"]: part["share"] for part in layer["blend"]}
    assert 0 < shares["sand"] < 0.25
