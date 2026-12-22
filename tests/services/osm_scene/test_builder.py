"""WP-2.10b: features of a hand-made map to a scene."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from orss.geo.frames import LocalFrame
from orss.osm import parse_osm
from orss.scene.layered import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.services.osm_scene import BuilderOptions, BuiltScene, scene_from_extract
from orss.services.specs.documents import check_data

ORIGIN = (52.0, 5.0)
FRAME = LocalFrame(*ORIGIN)


class Map:
    """A made-up map in metres round ``ORIGIN``."""

    def __init__(self) -> None:
        self.nodes: dict[tuple[float, float], int] = {}
        self.ways: list[str] = []
        self.next_way = 100

    def node(self, x: float, y: float) -> int:
        return self.nodes.setdefault((x, y), len(self.nodes) + 1)

    def way(self, points: Sequence[tuple[float, float]], closed: bool = False, **tags: str) -> int:
        ids = [self.node(x, y) for x, y in points]
        if closed:
            ids.append(ids[0])
        self.next_way += 1
        inner = "".join(f'<nd ref="{i}"/>' for i in ids)
        inner += "".join(f'<tag k="{k.replace("__", ":")}" v="{v}"/>' for k, v in tags.items())
        self.ways.append(f'<way id="{self.next_way}">{inner}</way>')
        return self.next_way

    def box(self, x0: float, y0: float, x1: float, y1: float, **tags: str) -> int:
        return self.way([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, **tags)

    def build(
        self, half_m: float = 100, seed: int = 1, options: BuilderOptions | None = None
    ) -> BuiltScene:
        nodes = []
        for (x, y), i in self.nodes.items():
            lat, lon = FRAME.from_local(x, y)
            nodes.append(f'<node id="{i}" lat="{float(lat):.7f}" lon="{float(lon):.7f}"/>')
        xml = f'<osm version="0.6">{"".join(nodes)}{"".join(self.ways)}</osm>'
        lat, lon = FRAME.from_local([-half_m, half_m], [-half_m, half_m])
        bbox = (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1]))
        return scene_from_extract(parse_osm(xml.encode()), bbox, seed, options)


def valid(built: BuiltScene) -> SceneSpec:
    result = check_data(built.document, "scene")
    assert [i for i in result.issues if i.severity == "error"] == []
    return SceneSpec.model_validate(built.document)


def heights(built: BuiltScene) -> dict[str, float]:
    return {k: v["geometry"]["top_m"] for k, v in built.document["objects"].items()}


def town() -> Map:
    town = Map()
    town.box(-60, -60, 60, 60, landuse="residential")
    town.way([(-80, 0), (80, 0)], highway="residential", sidewalk="both")
    town.way([(0, -80), (0, -5), (0, 80)], highway="footway")
    town.way([(-80, 40), (80, 40)], highway="service", tunnel="yes")
    town.box(-50, -50, -20, -20, leisure="park")
    town.box(10, 10, 20, 20, building="house")
    town.box(20, 10, 30, 20, building="house")
    town.box(40, 10, 50, 20, building="house", height="9")
    town.box(10, 30, 20, 40, building="yes", building__levels="4")
    town.box(20, -40, 50, -10, natural="water")
    town.way([(60, -80), (60, 80)], waterway="ditch")
    return town


@pytest.mark.parametrize("seed", range(10))
def test_a_town_is_a_valid_scene_for_every_seed(seed: int) -> None:
    valid(town().build(seed=seed))


def test_the_same_map_and_seed_give_the_same_scene() -> None:
    assert town().build(seed=3).document == town().build(seed=3).document
    assert heights(town().build(seed=3)) != heights(town().build(seed=4))


def test_heights_come_from_the_tags_and_otherwise_are_assumed_and_counted() -> None:
    built = town().build()
    found = sorted(heights(built).values())
    assert 9.0 in found
    assert 12.0 in found  # 4 levels of 3 m
    assumed = [h for h in found if h not in (9.0, 12.0)]
    assert len(assumed) == 2
    assert all(6 * 0.85 <= h <= 6 * 1.15 for h in assumed)
    assert "2 of 4 buildings: height assumed" in built.report
    assert any("in a tunnel" in line for line in built.report)


def test_terraces_share_one_assumed_height_but_not_a_given_one() -> None:
    row = Map()
    for i in range(5):
        row.box(10 * i, 0, 10 * i + 10, 10, building="house")
    row.box(50, 0, 60, 10, building="house", height="20")
    found = sorted(heights(row.build()).values())
    assert len(set(found[:-1])) == 1
    assert found[-1] == 20


def test_defaults_can_be_changed_without_code() -> None:
    options = BuilderOptions(building_height_m={"house": 10}, height_spread=0)
    built = town().build(options=options)
    assert sorted(heights(built).values()) == [9.0, 10.0, 10.0, 12.0]
    with pytest.raises(ValueError, match="no entry 'castle'"):
        BuilderOptions(building_height_m={"castle": 10})


def test_a_building_is_the_same_in_a_larger_rectangle() -> None:
    made = town()
    made.box(150, 150, 160, 160, building="house")
    small, large = made.build(half_m=100), made.build(half_m=200)
    assert len(large.document["objects"]) == len(small.document["objects"]) + 1
    for name, found in small.document["objects"].items():
        other = large.document["objects"][name]
        # the origin is the centre of the box, so coordinates differ by millimetres
        assert found["geometry"]["top_m"] == other["geometry"]["top_m"]
        assert found["slots"] == other["slots"]
        assert found.get("dirt") == other.get("dirt")


def test_parts_that_cover_an_outline_replace_it() -> None:
    made = Map()
    made.box(0, 0, 20, 10, building="yes")
    made.box(0, 0, 10, 10, building__part="yes", height="5")
    made.box(10, 0, 20, 10, building__part="yes", height="8")
    built = made.build()
    valid(built)
    assert sorted(heights(built).values()) == [5, 8]
    assert any("built from its 2 part(s)" in line for line in built.report)


def test_a_courtyard_that_touches_the_outline_is_moved_in() -> None:
    made = Map()
    outer = [(0, 0), (20, 0), (20, 20), (0, 20)]
    ids = [made.node(*p) for p in outer]
    made.way(outer, closed=True)
    made.way([(0, 0), (10, 5), (5, 10)], closed=True)
    members = f'<member type="way" ref="{made.next_way - 1}" role="outer"/>'
    members += f'<member type="way" ref="{made.next_way}" role="inner"/>'
    assert ids
    made.ways.append(
        f'<relation id="9">{members}<tag k="type" v="multipolygon"/>'
        '<tag k="building" v="yes"/></relation>'
    )
    built = made.build()
    valid(built)
    (found,) = built.document["objects"].values()
    assert len(found["geometry"]["holes_m"]) == 1
    assert any("moved 1 cm" in line for line in built.report)


def shares(built: BuiltScene, count: int = 40_000) -> dict[str, float]:
    """Share of each labelled class of the ground over the inner 100 m square."""
    surface = compile_scene(SceneSpec.model_validate(built.document)).surface(0)
    points = np.random.default_rng(5).uniform(-50, 50, (count, 2))
    weights = surface.weights(points)
    found: dict[str, float] = {}
    for row, name in zip(weights, surface.row_classes, strict=True):
        key = name or "other"
        found[key] = found.get(key, 0.0) + float(row.mean())
    return found


def assert_share(found: float, area_m2: float, count: int = 40_000) -> None:
    expected = area_m2 / 10_000
    error = (expected * (1 - expected) / count) ** 0.5
    assert abs(found - expected) < 5 * error


def test_painted_classes_match_the_areas_of_the_map() -> None:
    made = Map()
    made.box(-40, -40, -10, -10, natural="water")
    made.box(0, 0, 40, 30, landuse="grass")
    made.way([(-80, 30), (-20, 30)], highway="residential")
    found = shares(made.build())
    assert_share(found["water"], 900)
    assert_share(found["grass"], 1200)
    # 30 m of 5.5 m road inside the square, and the half disc of its end
    assert_share(found["road"], 30 * 5.5 + np.pi * 2.75**2 / 2)


def test_a_lake_keeps_its_island_and_the_rectangle_cuts_a_road() -> None:
    made = Map()
    outer = [(-30, -30), (30, -30), (30, 30), (-30, 30)]
    inner = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
    first = made.way(outer, closed=True)
    second = made.way(inner, closed=True)
    made.ways.append(
        f'<relation id="7"><member type="way" ref="{first}" role="outer"/>'
        f'<member type="way" ref="{second}" role="inner"/>'
        '<tag k="type" v="multipolygon"/><tag k="natural" v="water"/></relation>'
    )
    made.way([(-500, 45), (500, 45)], highway="service")
    found = shares(made.build())
    assert_share(found["water"], 3600 - 400)
    assert_share(found["road"], 400)


def test_the_document_names_the_source_and_licence() -> None:
    text: Any = town().build().document["metadata"]["description"]
    assert "OpenStreetMap contributors" in text
    assert "ODbL" in text
