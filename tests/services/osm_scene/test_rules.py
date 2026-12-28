"""WP-2.10b: one rule of the builder a test, on a small hand-drawn map."""

import math
from typing import Any

import numpy as np
import pytest
from tests.services.osm_scene.test_builder import FRAME, Map, buildings, valid

from orss.errors import (
    InvalidGeoValueError,
    SceneBuildError,
    SceneEmptyError,
    SceneTooLargeError,
)
from orss.materials.starter import load_starter_definition
from orss.materials.taxonomy import load_taxonomy
from orss.osm import parse_osm
from orss.scene.layered import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.services.osm_scene import (
    BuilderOptions,
    BuiltScene,
    assumptions,
    builder,
    ground,
    houses,
    scene_from_extract,
)
from orss.services.osm_scene.geometry import offset_line
from orss.services.osm_scene.materials import CLASSES, DRAWN, SPECTRA, WAVELENGTHS_NM
from orss.services.specs.documents import check_data
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

NO_WEAR = BuilderOptions(wear=0.0, pitched_roofs=False)


def built(made: Map, options: BuilderOptions = NO_WEAR, half_m: float = 100, seed: int = 1):
    found = made.build(half_m=half_m, seed=seed, options=options)
    valid(found)
    return found


def layers(scene: BuiltScene) -> list[dict[str, Any]]:
    return scene.document["materials"]["ground_surface"]["layers"]


def top(scene: BuiltScene, x: float, y: float) -> str:
    """The name of the topmost layer that covers a point of the ground."""
    surface = compile_scene(SceneSpec.model_validate(scene.document)).surface(0)
    cover = surface.coverages(np.array([[x, y]]))[:, 0]
    named = [n for n, c in zip(surface.layer_names, cover, strict=True) if c > 0.5]
    return named[-1] if named else ""


def heights(scene: BuiltScene) -> dict[str, float]:
    return {k: v["geometry"]["top_m"] for k, v in buildings(scene).items()}


def only(scene: BuiltScene) -> dict[str, Any]:
    (found,) = buildings(scene).values()
    return found


def both_orders(*boxes: tuple[tuple[float, float, float, float], dict[str, str]]) -> list[Map]:
    """The same map with the elements in either order."""
    found = []
    for ordered in (boxes, boxes[::-1]):
        made = Map()
        for corners, tags in ordered:
            made.box(*corners, **tags)
        found.append(made)
    return found


# --------------------------------------------------------------------------- buildings


@pytest.mark.parametrize("order", [0, 1])
def test_a_terrace_is_of_one_kind(order: int) -> None:
    made = both_orders(
        ((0, 0, 6, 10), {"building": "garage"}),
        ((6, 0, 16, 10), {"building": "house"}),
        ((16, 0, 26, 10), {"building": "house"}),
        ((26, 0, 40, 10), {"building": "apartments"}),
    )[order]
    found = sorted(heights(built(made)).values())
    assert found[0] < 3.5  # the garage keeps its own height
    assert found[-1] > 10  # and the apartments theirs
    assert found[1] == found[2]


def test_a_terrace_is_the_same_whatever_part_of_it_is_in_the_rectangle() -> None:
    made = Map()
    for i in range(6):
        made.box(100 + 10 * i - 30, 0, 110 + 10 * i - 30, 10, building="house")
    small, large = built(made, half_m=75), built(made, half_m=200)
    name = next(iter(heights(small)))
    assert heights(small)[name] == heights(large)[name]
    assert len(set(heights(large).values())) == 1


@pytest.mark.parametrize("kind", ["house", "apartments", "garage", "industrial"])
def test_an_assumed_height_is_that_of_the_building_value(kind: str) -> None:
    made = Map()
    made.box(0, 0, 10, 10, building=kind)
    found = only(built(made, BuilderOptions(height_spread=0)))["geometry"]["top_m"]
    assert found == assumptions.BUILDING_HEIGHTS_M[kind].value


def test_min_level_lifts_a_building_and_a_height_below_it_is_refused() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="yes", building__levels="3", building__min_level="1")
    made.box(20, 0, 30, 10, building="yes", height="2", min_height="4")
    scene = built(made)
    assert only(scene)["geometry"]["base_m"] == 3
    assert any("not above its base" in line for line in scene.report)
    assert "1 of 1 buildings: level height assumed" in scene.report


def test_underground_buildings_are_not_built() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="yes", location="underground")
    made.box(20, 0, 30, 10, building="house")
    scene = built(made)
    assert len(buildings(scene)) == 1
    assert any("under the ground" in line for line in scene.report)


def test_multi_storey_parking_is_a_building_and_is_not_painted() -> None:
    made = Map()
    made.box(0, 0, 40, 30, amenity="parking", parking="multi-storey")
    scene = built(made)
    assert only(scene)["geometry"]["top_m"] > 7
    assert top(scene, 20, 15) not in ("parking",)
    assert not any("not on the ground" in line for line in scene.report)


def test_tags_name_the_roof_and_wall_and_industry_has_concrete_walls() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house", roof__material="bitumen", building__material="wood")
    made.box(20, 0, 30, 10, building="industrial")
    made.box(40, 0, 50, 10, building="house")
    slots = {k: v["slots"] for k, v in buildings(built(made)).items()}
    first, second, third = slots.values()
    assert (first["roof"], first["walls"]) == ("roof_bitumen", "timber")
    assert second["walls"] == "concrete_wall"
    assert third["walls"] in (*houses.WALLS, "illustrative_render")
    plain = buildings(built(made, options=BuilderOptions(buildings="plain")))
    assert [v["slots"]["walls"] for v in plain.values()] == [
        "timber",
        "concrete_wall",
        "brick_wall",
    ]


def test_the_roof_stock_follows_the_building() -> None:
    made = Map()
    for i in range(12):
        made.box(15 * i - 90, 0, 15 * i - 80, 10, building="apartments")
        made.box(15 * i - 90, 30, 15 * i - 80, 40, building="house")
    objects = buildings(built(made)).values()
    roofs = [v["slots"]["roof"] for v in objects]
    flat, houses = roofs[0::2], roofs[1::2]
    assert "roof_bitumen" in flat
    assert "roof_bitumen" not in houses
    assert any(r.startswith("roof_clay_tile") for r in houses)


def test_an_unknown_stated_value_is_listed() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house", roof__material="thatch", building__material="ice")
    made.way([(-50, 30), (50, 30)], highway="residential", surface="concrete:plates")
    made.way([(-50, 40), (50, 40)], highway="residential", surface="rubber")
    scene = built(made)
    text = "\n".join(scene.report)
    assert "'thatch' (1)" in text
    assert "'ice' (1)" in text
    assert "'rubber' (1)" in text
    assert "concrete:plates" not in text  # the suffix is dropped: concrete
    assert any(layer["name"] == "road_concrete" for layer in layers(scene))


def test_buildings_draw_their_tone_and_metal_roofs_no_moss() -> None:
    made = Map()
    for i in range(12):
        made.box(15 * i - 90, 0, 15 * i - 80, 10, building="house")
    made.box(0, 50, 60, 90, building="retail")
    scene = built(made)
    tones = {v.get("dirt", {}).get("amount", 0) for v in buildings(scene).values()}
    assert len(tones) > 1
    materials = scene.document["materials"]
    tiled = next(v for k, v in materials.items() if k.startswith("roof_clay_tile"))
    assert "moss" in [layer["name"] for layer in tiled["layers"]]
    for name in ("roof_metal_light", "roof_membrane"):
        if name in materials:
            assert "moss" not in [layer["name"] for layer in materials[name]["layers"]]


def test_grime_runs_round_every_edge_of_every_roof() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house", roof__material="tile")
    made.box(20, 0, 30, 10, building="house", roof__material="tile")
    surface = built(made).document["materials"]["roof_clay_tile"]
    (grime,) = [x for x in surface["layers"] if x["name"].startswith("edge_grime")]
    rings = grime["masks"][0]["polylines_m"]
    assert len(rings) == 2
    assert all(len(ring) == 5 and ring[0] == ring[-1] for ring in rings)


def test_a_part_in_a_quarter_of_its_outline_leaves_the_rest_at_the_outlines_height() -> None:
    made = Map()
    made.box(0, 0, 20, 20, building="yes", height="10")
    for i in range(4):  # stacked on one quarter
        made.box(0, 0, 10, 10, building__part="yes", height=str(20 + i), min_height=str(i))
    scene = built(made)
    outline = [v for v in buildings(scene).values() if v["geometry"]["top_m"] == 10]
    (found,) = outline
    (hole,) = found["geometry"]["holes_m"]
    assert max(x for x, _ in hole) == pytest.approx(9.99, abs=0.05)
    assert len(buildings(scene)) == 5


def test_parts_that_cover_the_outline_replace_it_and_inherit_its_height() -> None:
    made = Map()
    made.box(0, 0, 20, 10, building="yes", height="60")
    made.box(0, 0, 10, 10, building__part="yes")
    made.box(10, 0, 20, 10, building__part="yes", height="12")
    assert sorted(heights(built(made)).values()) == [12, 60]


def test_a_part_that_cannot_stand_does_not_cover_its_outline() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="yes", height="8")
    made.box(0, 0, 10, 10, building__part="yes", height="5", min_height="8")
    assert list(heights(built(made)).values()) == [8]


def test_a_u_shaped_part_is_matched_to_its_outline() -> None:
    made = Map()
    made.box(0, 0, 30, 30, building="yes", height="6")
    u = [(0, 0), (30, 0), (30, 30), (22, 30), (22, 8), (8, 8), (8, 30), (0, 30)]
    made.way(u, closed=True, building__part="yes", height="9")
    scene = built(made)
    outline = next(v for v in buildings(scene).values() if v["geometry"]["top_m"] == 6)
    assert len(outline["geometry"]["holes_m"]) == 1


def test_a_carport_is_a_slab_on_no_walls() -> None:
    made = Map()
    made.box(0, 0, 6, 5, building="carport")
    scene = built(made)
    found = only(scene)
    assert found["geometry"]["base_m"] > 1.5
    assert found["geometry"]["top_m"] - found["geometry"]["base_m"] == pytest.approx(0.25)
    assert found["slots"]["roof"] == f"roof_{found['slots']['walls']}"


def test_a_building_of_too_many_corners_or_courtyards_is_left_out_with_the_reason() -> None:
    made = Map()
    ring = [
        (20 * math.cos(2 * math.pi * i / 2100), 20 * math.sin(2 * math.pi * i / 2100))
        for i in range(2100)
    ]
    made.way(ring, closed=True, building="yes")
    made.box(50, 50, 60, 60, building="house")
    scene = built(made)
    assert len(buildings(scene)) == 1
    assert any("more than 2000 corners" in line for line in scene.report)


def test_above_the_object_limit_the_refusal_comes_before_any_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(builder, "MAX_OBJECTS", 2)
    monkeypatch.setattr(builder, "build_ground", lambda *a: pytest.fail("built the ground"))
    made = Map()
    for i in range(3):
        made.box(20 * i, 0, 20 * i + 10, 10, building="house")
    with pytest.raises(SceneTooLargeError, match="3 buildings"):
        made.build()


@pytest.mark.exhaustive
def test_thousands_of_parts_and_courtyards_do_not_hang() -> None:
    made = Map()
    for i in range(1500):
        x, y = 12 * (i % 40) - 240, 12 * (i // 40) - 240
        made.box(x, y, x + 10, y + 10, building="yes")
        made.box(x, y, x + 5, y + 10, building__part="yes", height="4")
    built(made, half_m=300)


# --------------------------------------------------------------------------- ground


def test_lanes_and_aisles_and_cycleways_set_the_width() -> None:
    made = Map()
    made.way([(-80, 0), (80, 0)], highway="residential", lanes="3")
    made.way([(-80, 30), (80, 30)], highway="service", service="parking_aisle")
    made.way([(-80, 60), (80, 60)], highway="cycleway")
    widths = {
        line["points_m"][0][1]: line["width_m"]
        for layer in layers(built(made))
        for mask in layer["masks"]
        for line in mask.get("lines", ())
    }
    by_y = {round(y): w for y, w in widths.items()}
    assert by_y == {0: 9.0, 30: 6.0, 60: 2.5}


def test_tagged_widths_are_used() -> None:
    made = Map()
    made.way([(-80, 0), (80, 0)], highway="residential", width="12")
    made.way([(-80, 30), (80, 30)], waterway="river", width="20")
    scene = built(made)
    assert top(scene, 0, 5.5).startswith("road")
    assert top(scene, 0, 7) == ""
    assert top(scene, 0, 39.5).startswith("waterways")


@pytest.mark.parametrize(
    "tags",
    [
        {"highway": "residential", "lanes": "80"},
        {"highway": "footway", "width": "0.01"},
        {"highway": "residential", "lanes": "9999"},
    ],
)
def test_a_width_that_cannot_be_painted_is_assumed_and_noted(tags: dict[str, str]) -> None:
    made = Map()
    made.way([(-80, 0), (80, 0)], **tags)
    scene = built(made)
    assert any("out of range" in line for line in scene.report)


def test_a_very_wide_river_is_painted_in_strips() -> None:
    made = Map()
    made.way([(-500, 0), (500, 0)], waterway="river", width="500")
    scene = built(made, half_m=300)
    for y in (0, 100, 200, 245, -245):
        assert top(scene, 0, y).startswith("waterways"), y
    assert top(scene, 0, 260) == ""
    assert any("strips" in line for line in scene.report)


@pytest.mark.parametrize("order", [0, 1])
def test_a_park_lies_below_what_is_mapped_in_it_and_pitches_above(order: int) -> None:
    made = both_orders(
        ((-60, -60, 60, 60), {"leisure": "park"}),
        ((-50, -50, -10, -10), {"natural": "wood"}),
        ((10, 10, 50, 50), {"landuse": "grass"}),
        ((10, -50, 50, -10), {"natural": "sand"}),
        ((-50, 10, -10, 50), {"leisure": "pitch"}),
    )[order]
    scene = built(made)
    assert top(scene, -30, -30).startswith("wood")
    assert top(scene, 30, 30).startswith("grass")
    assert top(scene, 30, -30).startswith("sand")
    assert top(scene, -30, 30).startswith("leisure")
    assert top(scene, 0, 0).startswith("leisure")


@pytest.mark.parametrize("order", [0, 1])
def test_among_areas_of_one_rank_the_smaller_lies_on_the_larger(order: int) -> None:
    made = both_orders(
        ((-60, -60, 60, 60), {"landuse": "residential"}),
        ((-20, -20, 20, 20), {"landuse": "farmland"}),
    )[order]
    scene = built(made)
    assert [layer["name"] for layer in layers(scene) if layer["name"].startswith("land_use")] == [
        "land_use",
        "land_use_2",
    ]
    inner = next(x for x in layers(scene) if x["name"] == top(scene, 0, 0))
    assert inner["blend"][0]["material"].startswith("soil_")


def test_bridges_and_layers_order_the_roads() -> None:
    made = Map()
    made.way([(-80, 0), (80, 0)], highway="residential", surface="concrete", bridge="yes")
    made.way([(0, -80), (0, 80)], highway="residential")
    made.way([(-80, 40), (80, 40)], highway="residential", layer="1")
    made.way([(30, -80), (30, 80)], highway="residential", surface="concrete")
    scene = built(made)
    assert top(scene, 0, 0) == "bridge_concrete"
    assert top(scene, 30, 40).startswith("road_asphalt")  # layer 1 over layer 0


def test_tunnels_and_culverts_are_not_drawn_and_are_grouped() -> None:
    made = Map()
    for y in (0, 20, 40):
        made.way([(-80, y), (80, y)], waterway="ditch", tunnel="culvert")
    made.way([(-80, -20), (80, -20)], highway="residential", tunnel="yes")
    made.box(-50, -60, -30, -40, natural="water", tunnel="yes")
    scene = built(made)
    assert not layers(scene)
    text = "\n".join(scene.report)
    assert "3 waterways in a culvert, not drawn" in text
    assert "1 water areas under the ground" in text
    assert "tunnel" in text


@pytest.mark.parametrize(
    ("tags", "north", "south"),
    [
        ({"sidewalk": "left"}, True, False),
        ({"sidewalk": "right"}, False, True),
        ({"sidewalk": "no"}, False, False),
        ({"sidewalk": "both"}, True, True),
        ({"sidewalk:left": "yes"}, True, False),
    ],
)
def test_pavements_lie_on_the_tagged_side(tags: dict[str, str], north: bool, south: bool) -> None:
    made = Map()
    made.way([(-80, 0), (80, 0)], highway="residential", **tags)  # eastwards: left is north
    scene = built(made)
    edge = 5.5 / 2 + 0.9
    assert top(scene, 0, edge).startswith("pavements") == north
    assert top(scene, 0, -edge).startswith("pavements") == south
    assert not top(scene, 0, edge + 1.2).startswith("pavements")


def test_a_bridge_has_no_pavement_beside_it() -> None:
    made = Map()
    made.way([(-80, 0), (80, 0)], highway="residential", sidewalk="both", bridge="yes")
    assert not any(x["name"].startswith("pavements") for x in layers(built(made)))


def test_areas_are_cut_to_the_rectangle() -> None:
    made = Map()
    made.box(0, 0, 300, 40, landuse="grass")
    scene = built(made)
    assert top(scene, 90, 20).startswith("grass")
    assert top(scene, 150, 20) == ""


def test_wear_lies_directly_above_its_road_and_below_the_bridge() -> None:
    made = Map()
    made.way([(-80, 0), (80, 0)], highway="residential")
    made.way([(0, -80), (0, 80)], highway="footway", surface="concrete", bridge="yes")
    names = [x["name"] for x in layers(built(made, BuilderOptions(pixel_m=0.1)))]
    assert names == ["road_asphalt", "patches", "cracks", "bridge_concrete"]
    coarse = [x["name"] for x in layers(built(made, BuilderOptions(pixel_m=0.2)))]
    assert coarse == ["road_asphalt", "patches", "bridge_concrete"]


def test_without_wear_none_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    real = builder.check_data
    calls = []

    def costly(document: Any, kind: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            path = "/materials/ground_surface/layers"
            return builder_result(path)
        return real(document, kind)

    monkeypatch.setattr(builder, "check_data", costly)
    scene = built_raw(NO_WEAR)
    assert not any("wear" in line for line in scene.report)


def builder_result(path: str) -> Any:
    from orss.services.specs.documents import CheckResult

    return CheckResult(None, (Issue("scene", path, IssueCode.TOO_MANY, "costly"),))


def built_raw(options: BuilderOptions) -> BuiltScene:
    made = Map()
    made.way([(-80, 0), (80, 0)], highway="residential")
    return made.build(options=options)


def test_any_other_failed_check_is_an_error_that_names_the_element(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orss.services.specs.documents import CheckResult

    bad = Issue("scene", "/objects/building_w101/geometry", IssueCode.OUT_OF_RANGE, "bad")
    monkeypatch.setattr(builder, "check_data", lambda d, k: CheckResult(None, (bad,)))
    made = Map()
    made.box(0, 0, 10, 10, building="house")
    with pytest.raises(SceneBuildError, match="from way 101"):
        made.build()


def test_multi_storey_parking_and_parking_lots_name_what_is_assumed_per_layer() -> None:
    made = Map()
    made.box(-40, -40, -10, -10, amenity="parking")
    made.box(10, 10, 40, 40, landuse="residential")
    made.way([(-80, 60), (80, 60)], highway="residential", sidewalk="both", surface="asphalt")
    scene = built(made, BuilderOptions())
    found = {k: set(v["assumed"]) for k, v in scene.document["provenance"]["layers"].items()}
    assert found["land_use"] == {"surface mix"}
    assert found["pavements"] == {"width", "surface"}
    assert found["parking"] == {"surface"}
    assert found["road_asphalt"] == {"width"}
    assert found["patches"] == {"wear"}
    text = "\n".join(scene.report)
    assert "land use areas: surface mix assumed" in text
    assert "pavements: surface assumed" in text


# --------------------------------------------------------------------------- what is not built


def test_everything_not_built_is_counted() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house", roof__shape="dome")
    made.way([(-50, 30), (50, 30)], barrier="hedge")
    made.way([(-50, 40), (50, 40)], barrier="fence")
    made.box(-40, -40, -20, -20, landuse="allotments")
    points = [(0, -10, "natural", "tree"), (5, -10, "amenity", "waste_basket")]
    made.way([(x, y) for x, y, _, _ in points], highway="footway")
    xml = made.extract_xml().decode()
    for x, y, key, value in points:
        node = made.node(x, y)
        start = xml.index(f'<node id="{node}" ')
        end = xml.index("/>", start)
        xml = xml[:end] + f'><tag k="{key}" v="{value}"/></node>' + xml[end + 2 :]
    lat, lon = FRAME.from_local([-100, 100], [-100, 100])
    scene = scene_from_extract(
        parse_osm(xml.encode()), (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1])), 1
    )
    text = "\n".join(scene.report)
    assert "1 wall(s) and fence(s) not built yet: 1 'fence'" in text
    assert "1 standing thing(s) not built yet: 1 'waste_basket'" in text
    assert "land uses not drawn: 'allotments'" in text
    assert "1 mapped roof shape(s) built flat" in text


def test_an_empty_box_is_refused_unless_asked_for() -> None:
    made = Map()
    made.box(5000, 5000, 5010, 5010, building="house")
    with pytest.raises(SceneEmptyError):
        made.build()
    scene = made.build(options=BuilderOptions(allow_empty=True))
    assert any("bare ground" in line for line in scene.report)


def test_a_box_past_the_data_is_said() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house")
    assert any("past the extract's data" in line for line in built(made).report)


def test_a_road_just_outside_the_box_still_reaches_in() -> None:
    made = Map()
    made.way([(-80, 101), (80, 101)], highway="residential", width="20")
    made.box(0, 0, 10, 10, building="house")
    assert top(built(made), 0, 95).startswith("road")


@pytest.mark.parametrize(
    ("bbox", "seed", "match"),
    [
        ((52.1, 5.0, 52.0, 5.1), 1, "south must be below north"),
        ((52.0, 5.1, 52.1, 5.0), 1, "west must be below east"),
        ((52.0, 179.9, 52.1, -179.9), 1, "antimeridian"),
        ((52.0, 5.0, 53.0, 6.0), 1, "50 km"),
        ((52.0, 5.0, float("nan"), 5.1), 1, "finite"),
        ((52.0, 5.0, 52.001, 5.001), -1, "seed"),
        ((52.0, 5.0, 52.001, 5.001), 2**70, "seed"),
        ((52.0, 5.0, 52.001, 5.001), 1.5, "seed"),
    ],
)
def test_bad_arguments_are_refused_by_name(bbox: Any, seed: Any, match: str) -> None:
    with pytest.raises(InvalidGeoValueError, match=match):
        scene_from_extract(parse_osm(Map().extract_xml()), bbox, seed)


def test_options_refuse_widths_that_cannot_be_painted() -> None:
    with pytest.raises(ValueError, match=r"from 0\.2 to 200 m"):
        BuilderOptions(road_width_m={"residential": 500})


# --------------------------------------------------------------------------- record


def test_the_scene_says_when_the_extract_was_taken_and_notes_hand_drawn_spectra() -> None:
    made = Map()
    made.box(0, 0, 10, 10, natural="water")
    xml = made.extract_xml().replace(
        b'<osm version="0.6">', b'<osm version="0.6"><meta osm_base="2026-01-02T03:04:05Z"/>'
    )
    lat, lon = FRAME.from_local([-100, 100], [-100, 100])
    box = (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1]))
    scene = scene_from_extract(parse_osm(xml), box, 1)
    assert scene.document["provenance"]["extract_time"].startswith("2026-01-02T03:04:05")
    assert "drawn by hand" in scene.document["metadata"]["description"]


def test_the_report_includes_what_the_reader_left_out() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house")
    made.box(20, 0, 30, 10, amenity="fountain")
    assert any("amenity=fountain" in line for line in built(made).report)


def test_a_layer_names_each_of_its_elements() -> None:
    made = Map()
    made.box(0, 0, 10, 10, natural="water")
    made.box(20, 0, 30, 10, natural="water")
    scene = built(made)
    assert len(scene.document["provenance"]["layers"]["water"]["elements"]) == 2


def test_every_material_class_is_in_the_taxonomy_and_water_is_dark() -> None:
    assert set(CLASSES.values()) <= set(load_taxonomy().classes)
    named = {i for ids in SPECTRA.values() for i in ids}
    assert named <= set(load_starter_definition().ids())
    for role in ("water", "crack", "sealant", "oil"):
        assert max(DRAWN[role]) < 0.15, role
    assert len(WAVELENGTHS_NM) == len(DRAWN["water"])


def test_shared_corners_include_buildings() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house")
    made.box(10, 0, 20, 10, natural="water")
    assert (10.0, 0.0) in ground.shared_corners(made.features())


def test_a_map_scene_names_provenance_that_no_longer_exists() -> None:
    made = Map()
    made.box(0, 0, 10, 10, building="house")
    scene = built(made)
    document = {**scene.document, "objects": {}}
    found = check_data(document, "scene").issues
    assert any(i.severity == "warning" and i.path.startswith("/provenance") for i in found)


def test_building_outlines_are_simplified_when_the_scene_is_too_large() -> None:
    from orss.services.osm_scene.buildings import build_objects, prepare_buildings
    from orss.services.osm_scene.materials import Materials
    from orss.services.osm_scene.report import BuildReport

    made = Map()
    wiggle = [(x / 2, 0.02 if x % 2 else 0.0) for x in range(41)]
    made.way([*wiggle, (20, 10), (0, 10)], closed=True, building="house")
    solids = prepare_buildings(made.features(), 1, NO_WEAR, BuildReport())
    exact, _ = build_objects(solids, 1, Materials(), BuildReport())
    coarse, _ = build_objects(solids, 1, Materials(), BuildReport(), 0.3)
    ((first,), (second,)) = (list(exact.values()), list(coarse.values()))
    assert len(first["geometry"]["outer_m"]) == 43
    assert len(second["geometry"]["outer_m"]) == 4


def test_an_offset_line_is_mitred_at_a_corner() -> None:
    # 2 m to the left of a right angle turning left: the corner of the two offset lines
    found = offset_line([(0, 0), (10, 0), (10, 10)], 2.0)
    assert found == [[0, 2], [8, 2], [8, 10]]
