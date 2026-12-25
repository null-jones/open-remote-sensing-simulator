"""WP-2.10b: the faults found in review, each pinned by a test."""

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.scene.recipes.fake_library import add_asset, make_library
from tests.services.osm_scene.test_builder import FRAME, Map, buildings, valid
from tests.services.osm_scene.test_parking import cars, footprint, strokes

from orss.errors import InvalidGeoValueError, SceneEmptyError
from orss.osm import parse_osm
from orss.scene.recipes.assets import AssetLibrary
from orss.services.osm_scene import (
    BuilderOptions,
    BuiltScene,
    builder,
    geometry,
    scene_from_extract,
    unmapped,
)

FLAT_OFF = BuilderOptions(wear=0.0)
PLAIN = FLAT_OFF.model_copy(update={"buildings": "plain"})
_INSIDE_M = 0.1
"""Sampled points this far inside a drawn thing count as on it: outlines are rounded to 1 mm
and hedge sides are ragged by 0.1 m."""


def objects(built: BuiltScene, prefix: str) -> dict[str, Any]:
    return {k: v for k, v in built.document["objects"].items() if k.startswith(prefix)}


def samples(ring: Any, step: float = 0.25) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = geometry.bounds(ring)
    return [
        (x, y)
        for x in np.arange(x0 + step / 2, x1, step)
        for y in np.arange(y0 + step / 2, y1, step)
        if geometry.inside((float(x), float(y)), ring)
    ]


def deep_on_drawn(built: BuiltScene, point: tuple[float, float]) -> str | None:
    """What a point is well inside, read from the scene document alone."""
    for name, entry in objects(built, "building_").items():
        shape = entry["geometry"]
        if _deep(point, shape["outer_m"], shape.get("holes_m", [])):
            return name
    for layer in built.document["materials"]["ground_surface"]["layers"]:
        kind = layer["name"].split("_")[0]
        if kind not in ("water", "waterways", "road", "path"):
            continue
        for mask in layer.get("masks", []):
            for area in mask.get("areas", []):
                if _deep(point, area["outer_m"], area.get("holes_m", [])):
                    return str(layer["name"])
            for line in mask.get("lines", []):
                for a, b in itertools.pairwise(line["points_m"]):
                    if geometry.distance_to_segment(point, a, b) < line["width_m"] / 2 - _INSIDE_M:
                        return str(layer["name"])
    return None


def _deep(point: Any, outer: Any, holes: Any) -> bool:
    if not geometry.inside(point, outer) or any(geometry.inside(point, h) for h in holes):
        return False
    return all(
        geometry.distance_to_segment(point, a, b) > _INSIDE_M
        for ring in (outer, *holes)
        for a, b in geometry.edges(ring)
    )


def random_map(seed: int) -> Map:
    rng = np.random.default_rng(seed)
    made = Map()

    def pick() -> tuple[float, float]:
        x, y = rng.uniform(-60, 60, 2)
        return float(round(x, 1)), float(round(y, 1))

    made.box(-70, -70, 70, 70, landuse="residential")
    made.box(-30, -20, 30, 20, amenity="parking")
    made.way([(-60, 0), (60, 0)], highway="service", service="parking_aisle")
    for tags in (
        {"waterway": "river"},
        {"waterway": "ditch"},
        {"highway": "residential"},
        {"highway": "footway"},
        {"barrier": "hedge"},
        {"barrier": "hedge", "width": "2"},
        {"natural": "tree_row"},
    ):
        made.way([pick(), pick(), pick()], **tags)
    for _ in range(4):
        x, y = pick()
        made.box(x, y, x + 9, y + 7, building="house")
    x, y = pick()
    made.box(x, y, x + 20, y + 15, natural="water")
    x, y = pick()
    made.box(x, y, x + 30, y + 30, natural="wood")
    return made


@pytest.mark.parametrize("seed", range(6))
def test_no_car_stem_or_hedge_stands_on_anything_drawn(seed: int) -> None:
    built = random_map(seed).build(half_m=70, seed=seed, options=BuilderOptions(occupancy=1.0))
    for name, entry in objects(built, "park_").items():
        for point in samples(footprint(entry)):
            found = deep_on_drawn(built, point)
            # the aisle at y = 0 is narrowed where bays move in to a hedge or edge
            assert found is None or (found.startswith("road") and abs(point[1]) < 3), (name, found)
            assert not any(
                _deep(point, h["geometry"]["outer_m"], [])
                for h in objects(built, "hedge_").values()
            ), name
    for prefix in ("wood_", "garden_", "tree_", "row_"):
        for name, entry in objects(built, prefix).items():
            x, y = entry["transform"]["translation_m"][:2]
            assert deep_on_drawn(built, (x, y)) is None, name
    for name, entry in objects(built, "hedge_").items():
        for point in samples(entry["geometry"]["outer_m"], 0.2):
            found = deep_on_drawn(built, point)
            assert found is None, (name, found)


@pytest.mark.parametrize("half_m", [10.0, 20.0, 30.0])
@pytest.mark.parametrize(("dx", "dy"), [(0.0, 0.0), (40.0, 10.0), (-40.0, -10.0)])
def test_a_box_that_cuts_a_car_park_is_built(half_m: float, dx: float, dy: float) -> None:
    made = Map()
    made.box(-40 + dx, -10 + dy, 40 + dx, 10 + dy, amenity="parking")
    made.way([(-60 + dx, dy), (60 + dx, dy)], highway="service", service="parking_aisle")
    built = made.build(half_m=half_m, options=BuilderOptions(occupancy=1.0))
    valid(built)
    limit = half_m + 0.05
    for entry in cars(built).values():
        x, y = entry["transform"]["translation_m"][:2]
        assert abs(x) <= limit
        assert abs(y) <= limit
    for stroke in strokes(built):
        for x, y in (stroke["start_m"], stroke["end_m"]):
            assert abs(x) <= limit
            assert abs(y) <= limit


def _hedge_length(built: BuiltScene) -> float:
    total = 0.0
    for entry in objects(built, "hedge_").values():
        ring = entry["geometry"]["outer_m"]
        half = len(ring) // 2
        middle = [
            ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
            for p, q in zip(ring[:half], ring[half:][::-1], strict=True)
        ]
        total += sum(math.dist(a, b) for a, b in itertools.pairwise(middle))
    return total


@pytest.mark.parametrize("seed", range(4))
def test_a_mapped_hedge_wins_over_the_invented_cars(seed: int) -> None:
    made = Map()
    made.box(-30, -12, 30, 12, amenity="parking")
    made.way([(-50, 0), (50, 0)], highway="service", service="parking_aisle")
    made.way([(-24, 6), (24, 6)], barrier="hedge")
    built = made.build(seed=seed, options=BuilderOptions(occupancy=1.0))
    assert _hedge_length(built) == pytest.approx(48, abs=0.5)
    assert cars(built)
    assert any("not laid out where mapped hedges stand" in line for line in built.report)
    for entry in cars(built).values():
        assert not any(
            geometry.inside(p, hedge["geometry"]["outer_m"])
            for hedge in objects(built, "hedge_").values()
            for p in samples(footprint(entry))
        )


def test_hedge_left_out_is_reported() -> None:
    made = Map()
    made.box(-5, -5, 5, 5, building="house")
    made.way([(-20, 0), (20, 0)], barrier="hedge")
    built = made.build()
    assert any("m of mapped hedge left out" in line for line in built.report)


def test_a_stated_height_stays_when_gables_are_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    made = Map()
    for n in range(6):
        made.box(n * 20 - 60, 0, n * 20 - 50, 12, building="house", height="9")
    monkeypatch.setattr(builder, "MAX_OBJECTS", 10)
    built = made.build(options=PLAIN)
    assert [e["geometry"]["top_m"] for e in buildings(built).values()] == [9.0] * 6
    assert any("built flat to fit" in line for line in built.report)


def test_a_gable_has_its_ridge_along_the_long_side_at_the_stated_height() -> None:
    made = Map()
    made.box(-5, -10, 5, 10, building="house", height="8")
    built = made.build(options=PLAIN)
    objs = built.document["objects"]
    (house,) = (v for k, v in objs.items() if k.startswith("building_"))
    east, west, ends = (
        next(v for k, v in objs.items() if k.startswith("gable_") and k.endswith(s))
        for s in ("east", "west", "ends")
    )
    eave = house["geometry"]["top_m"]
    rise = ends["geometry"]["outer_m"][2][1]
    assert eave + rise == pytest.approx(8.0, abs=0.01)
    assert eave < 7.0
    assert ends["geometry"]["top_m"] == pytest.approx(20, abs=0.05)  # as long as the house
    pitch = math.atan2(rise, 5.0)
    for plane, side in ((east, 1.0), (west, -1.0)):
        x, y, z = plane["transform"]["translation_m"]
        angle = math.radians(plane["transform"]["rotation_deg"][1])
        assert plane["transform"]["rotation_deg"][2] == pytest.approx(0, abs=0.1)
        half = plane["geometry"]["size_m"][0] / 2
        # the two edges along the ridge: turning about y by `angle` takes x to (cos, -sin)
        inner, outer = (
            (x + s * half * math.cos(angle), z - s * half * math.sin(angle)) for s in (-side, side)
        )
        assert inner[0] == pytest.approx(0, abs=0.02)
        assert inner[1] == pytest.approx(8.04, abs=0.02)
        assert outer[0] == pytest.approx(side * (5 + 0.15 * math.cos(pitch)), abs=0.02)
        assert outer[1] == pytest.approx(eave + 0.04 - 0.15 * math.sin(pitch), abs=0.02)
        assert plane["geometry"]["size_m"][1] == pytest.approx(20.3, abs=0.05)
        assert y == pytest.approx(0, abs=0.05)
    assert "1 of 1 buildings: roof shape assumed" in built.report
    assert "1 of 1 buildings: roof pitch assumed" in built.report


def test_an_l_shaped_house_has_no_gable_over_the_missing_corner() -> None:
    made = Map()
    made.way(
        [(0, 0), (12, 0), (12, 5), (7, 5), (7, 8), (0, 8)], closed=True, building="house"
    )  # 82 % of its rectangle
    built = made.build(options=FLAT_OFF)
    assert not objects(built, "gable_")
    assert "1 of 1 buildings: roof shape assumed" in built.report


def test_a_small_plain_building_has_the_height_of_a_shed() -> None:
    made = Map()
    made.box(0, 0, 5, 6, building="yes")
    made.box(20, 0, 30, 10, building="yes")
    low, high = sorted(e["geometry"]["top_m"] for e in buildings(made.build()).values())
    assert low < 3.0 * 1.3
    assert high > 4.0


def test_a_bad_tag_is_assumed_and_noted_not_fatal() -> None:
    made = Map()
    made.box(-25, -10, 25, 10, amenity="parking", capacity="²")
    made.way([(-40, 30), (40, 30)], barrier="hedge", height="0.004", width="99")
    built = made.build()
    valid(built)
    assert any("capacity '²' is not a count" in line for line in built.report)
    assert any("width assumed for 1, height for 1" in line for line in built.report)


@pytest.mark.parametrize(
    ("capacity", "words"), [("0", "capacity is 0, no bays"), ("500", "500 bays mapped, only")]
)
def test_what_happened_to_a_capacity_is_said(capacity: str, words: str) -> None:
    made = Map()
    made.box(-25, -10, 25, 10, amenity="parking", capacity=capacity)
    built = made.build()
    assert any(words in line for line in built.report)


def test_the_report_names_what_was_invented() -> None:
    made = Map()
    made.box(-40, -40, -10, -10, natural="wood")
    made.way([(0, 20), (40, 20)], barrier="hedge")
    made.way([(-50, 0), (50, 0)], highway="residential")
    made.box(10, -30, 20, -20, natural="water")
    made.box(30, -30, 40, -18, building="house")
    made.box(-50, 40, -20, 60, amenity="parking")
    made.way([(-60, -50), (-40, -50)], barrier="fence")
    made.node(45, 45)
    xml = made.extract_xml().decode()
    start = xml.index(f'<node id="{made.node(45, 45)}" ')
    end = xml.index("/>", start)
    xml = xml[:end] + '><tag k="highway" v="street_lamp"/></node>' + xml[end + 2 :]
    lat, lon = FRAME.from_local([-100, 100], [-100, 100])
    bbox = (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1]))
    text = "\n".join(scene_from_extract(parse_osm(xml.encode()), bbox, 1).report)
    for words in (
        "lamp post(s): model assumed",
        "bays are of the Dutch size",
        "tree(s): species and size assumed",
        "hedge(s): species assumed; width assumed for 1, height for 1",
        "buildings: roof shape assumed",
        "wear of the roads",
        "kerbs and water rims are assumed",
        "terrain is flat",
    ):
        assert words in text


def test_a_box_whose_only_building_is_a_bow_tie_names_it() -> None:
    made = Map()
    way = made.way([(0, 0), (10, 10), (10, 0), (0, 10)], closed=True, building="house")
    with pytest.raises(SceneEmptyError, match=f"way {way}"):
        made.build()


@pytest.mark.parametrize("bbox", [None, "1 2 3 4", (1.0, 2.0, 3.0), (1.0, 2.0, 3.0, "4")])
def test_a_wrongly_typed_bbox_is_refused_by_name(bbox: Any) -> None:
    extract = parse_osm(b'<osm version="0.6"></osm>')
    with pytest.raises(InvalidGeoValueError, match="four numbers"):
        scene_from_extract(extract, bbox, 1)


def test_a_mapped_tree_row_keeps_off_the_cars() -> None:
    made = Map()
    made.box(-30, -12, 30, 12, amenity="parking")
    made.way([(-50, 0), (50, 0)], highway="service", service="parking_aisle")
    made.way([(-25, 6), (25, 6)], natural="tree_row")
    built = made.build(options=BuilderOptions(occupancy=1.0))
    assert objects(built, "row_") or objects(built, "tree_")
    for entry in {**objects(built, "row_"), **objects(built, "tree_")}.values():
        x, y = entry["transform"]["translation_m"][:2]
        assert not any(geometry.inside((x, y), footprint(car)) for car in cars(built).values())


def test_a_needle_leaved_tree_is_a_conifer(tmp_path: Path) -> None:
    root = make_library(tmp_path)
    leaves = [{"name": "leaves", "material_class": "vegetation.leaf_broadleaf"}]
    add_asset(root, "vegetation", "conifer_island_pine", (3.0, 3.0, 8.0), 0.05, leaves)
    library = AssetLibrary.open([root])

    def tree(**tags: str) -> Any:
        made = Map()
        made.node(10, 10)
        xml = made.extract_xml().decode()
        start = xml.index('<node id="1" ')
        end = xml.index("/>", start)
        inner = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in {"natural": "tree", **tags}.items())
        xml = xml[:end] + f">{inner}</node>" + xml[end + 2 :]
        lat, lon = FRAME.from_local([-50, 50], [-50, 50])
        bbox = (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1]))
        (found,) = objects(
            scene_from_extract(parse_osm(xml.encode()), bbox, 1, None, library), "tree_"
        ).values()
        return found

    assert "broadleaf" in tree()["geometry"]["path"]
    assert "conifer" in tree(leaf_type="needleleaved")["geometry"]["path"]


def test_hedge_sides_are_ragged_and_their_height_varies() -> None:
    made = Map()
    made.way([(-30, 0), (30, 0)], barrier="hedge")
    hedge = objects(made.build(), "hedge_")
    offsets = [abs(y) for e in hedge.values() for _, y in e["geometry"]["outer_m"]]
    assert 0.29 <= min(offsets) < 0.35
    assert 0.45 < max(offsets) <= 0.51
    tops = [e["geometry"]["top_m"] for e in hedge.values()]
    assert 1.2 * 0.85 < min(tops) < 1.17 < 1.23 < max(tops) < 1.2 * 1.15


def test_filling_a_polygon_costs_its_crossings_not_its_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turns = np.linspace(0, 2 * math.pi, 4000, endpoint=False)
    ring = [(900 * math.cos(t), 900 * math.sin(t)) for t in turns]
    raster = unmapped.Raster.over((-1000, -1000, 1000, 1000), 1.0)
    handled = []
    search = np.searchsorted

    def counted(a: Any, v: Any, *args: Any, **kwargs: Any) -> Any:
        handled.append(np.size(v))
        return search(a, v, *args, **kwargs)

    monkeypatch.setattr(unmapped.np, "searchsorted", counted)
    _, _, cells = raster.polygon([ring])
    # two ends of every edge, and every crossing once: two in each row of a convex ring
    assert sum(handled) <= 2 * len(ring) + 2 * cells.shape[0]
    centres = np.arange(-900, 900) + 0.5
    for y in centres[::97]:
        row = cells[int(y - 0.5 - (-900))]
        half = math.sqrt(900**2 - y**2)
        assert row.sum() == pytest.approx(2 * half, abs=2)


def _flanked(*hedge_ys: float) -> BuiltScene:
    """A lot whose edges are far from its one aisle, with hedges along it."""
    made = Map()
    made.box(-30, -20, 30, 25, amenity="parking")
    made.way([(-40, 0), (40, 0)], highway="service", service="parking_aisle")
    for y in hedge_ys:
        made.way([(-35, y), (35, y)], barrier="hedge")
    built = made.build(options=BuilderOptions(occupancy=1.0))
    valid(built)
    return built


def test_rows_stand_with_their_heads_against_the_hedges_either_side() -> None:
    built = _flanked(8.8, -7.1)
    ys = [y for s in strokes(built) for y in (s["start_m"][1], s["end_m"][1])]
    # hedges drawn 0.5 m to each side of their line, heads 0.3 m short of that
    assert max(ys) == pytest.approx(8.0, abs=0.05)
    assert min(ys) == pytest.approx(-6.3, abs=0.05)
    assert any(
        "2 row(s) of bays lined up with a hedge or edge, lane 5.0 m" in r for r in built.report
    )
    rows = {
        y > 0.85 for _, y in (e["transform"]["translation_m"][:2] for e in cars(built).values())
    }
    assert rows == {True, False}
    for entry in cars(built).values():
        for point in samples(footprint(entry)):
            found = deep_on_drawn(built, point)
            # the aisle at y = 0 is narrowed where bays move in to a hedge or edge
            assert found is None or (found.startswith("road") and abs(point[1]) < 3)
            assert not any(
                _deep(point, h["geometry"]["outer_m"], [])
                for h in objects(built, "hedge_").values()
            )


def test_a_hedge_too_near_the_aisle_takes_its_row() -> None:
    built = _flanked(5.0)
    assert any(
        "1 row(s) of bays dropped in places, no room by a hedge or edge" in r for r in built.report
    )
    assert cars(built)
    assert all(e["transform"]["translation_m"][1] < 0 for e in cars(built).values())


def test_without_anything_alongside_the_lane_and_bays_are_the_standard_ones() -> None:
    built = _flanked()
    ys = [y for s in strokes(built) for y in (s["start_m"][1], s["end_m"][1])]
    assert max(ys) == pytest.approx(3 + 5.13, abs=0.02)
    assert min(ys) == pytest.approx(-3 - 5.13, abs=0.02)
    assert not any("lined up" in r for r in built.report)
