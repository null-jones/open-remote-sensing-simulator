"""WP-2.10e: detailed houses of a map scene: roofs, windows, doors, wall colours, ``plain``."""

import hashlib
import json
import math
from typing import Any

import numpy as np
import pytest

from orss.geo.frames import LocalFrame
from orss.osm import parse_osm
from orss.render.scene import prism_mesh
from orss.scene.spec.models import ExtrudedPolygon, SceneSpec
from orss.services.osm_scene import BuilderOptions, BuiltScene, scene_from_extract
from orss.services.osm_scene import houses as house_rules
from orss.services.specs.documents import check_data

FRAME = LocalFrame(45.0, -30.0)
BBOX = (44.999, -30.002, 45.001, -29.998)
PLAIN = BuilderOptions(buildings="plain")

type Way = tuple[list[tuple[float, float]], dict[str, str]]


def _box(x: float, y: float, w: float = 9, d: float = 7) -> list[tuple[float, float]]:
    return [(x, y), (x + w, y), (x + w, y + d), (x, y + d)]


def _xml(ways: list[Way], line: Way | None = None) -> bytes:
    nodes: dict[tuple[float, float], int] = {}
    out = []
    for number, (points, tags) in enumerate([*ways, *([line] if line else [])], 1):
        ids = [nodes.setdefault(p, len(nodes) + 1) for p in points]
        if "highway" not in tags:
            ids.append(ids[0])
        body = "".join(f'<nd ref="{i}"/>' for i in ids)
        body += "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        out.append(f'<way id="{number if "highway" not in tags else 9000}">{body}</way>')
    places = []
    for (x, y), i in nodes.items():
        lat, lon = FRAME.from_local(x, y)
        places.append(f'<node id="{i}" lat="{float(lat):.7f}" lon="{float(lon):.7f}"/>')
    return f'<osm version="0.6">{"".join(places)}{"".join(out)}</osm>'.encode()


def _build(
    ways: list[Way], seed: int = 3, options: BuilderOptions | None = None, line: Way | None = None
) -> BuiltScene:
    return scene_from_extract(parse_osm(_xml(ways, line)), BBOX, seed, options)


def _buildings(built: BuiltScene) -> dict[str, Any]:
    return {k: v for k, v in built.document["objects"].items() if k.startswith("building_")}


def _one(built: BuiltScene, number: int = 1) -> Any:
    return built.document["objects"][f"building_w{number}"]


def _house(**tags: str) -> dict[str, str]:
    return {"building": "house", **{k.replace("__", ":"): v for k, v in tags.items()}}


FIXTURE: list[Way] = [
    (_box(-40, 0), _house()),
    (_box(-20, 0), {"building": "house", "roof:shape": "hipped", "roof:material": "slate"}),
    (_box(0, 0), {"building": "yes", "building:material": "wood"}),
    (_box(20, 0, 14, 9), {"building": "apartments"}),
    ([(-40, 20), (-31, 20), (-35, 28)], _house()),
]

#: the document the builder wrote before this package (integrate/sixth), floats to 6 places
# Before WP-2.10p it was efadc68a...; with greenery off the document differs from that one only
# in the invented garden trees (gone), their leaf material and the sentence about plants.
PLAIN_DIGEST = "6f34de73077251e884bb1d302c6376d8aaf2455171d8db2c39b504b60317bac7"


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6) + 0.0
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return [_rounded(v) for v in value] if isinstance(value, list) else value


def _pinned_extract() -> bytes:
    """The extract the digest was taken from: its own projection, 111132 m a degree."""
    ways = [
        (_box(-40, 0), {"building": "house"}),
        (_box(-20, 0), {"building": "house", "roof:shape": "hipped", "roof:material": "slate"}),
        (_box(0, 0), {"building": "yes", "building:material": "wood"}),
        (_box(20, 0, 14, 9), {"building": "apartments"}),
        ([(-40, 20), (-31, 20), (-35, 28)], {"building": "house"}),
    ]
    nodes: list[tuple[int, float, float]] = []
    out = []
    for number, (points, tags) in enumerate(ways, 1):
        ids = []
        for x, y in points:
            nodes.append((len(nodes) + 1, 45.0 + y / 111132.0, -30.0 + x / 78847.0))
            ids.append(len(nodes))
        body = "".join(f'<nd ref="{i}"/>' for i in [*ids, ids[0]])
        body += "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        out.append(f'<way id="{number}">{body}</way>')
    places = [f'<node id="{n}" lat="{a:.7f}" lon="{o:.7f}"/>' for n, a, o in nodes]
    return "\n".join(['<osm version="0.6">', *places, *out, "</osm>"]).encode()


def test_plain_gives_the_scene_of_before() -> None:
    """WP-2.10e: buildings: plain gives today's scene, identical."""
    options = PLAIN.model_copy(update={"greenery": "off"})  # gardens came later (WP-2.10p)
    built = scene_from_extract(parse_osm(_pinned_extract()), BBOX, 3, options)
    text = json.dumps(_rounded(built.document), sort_keys=True).encode()
    assert hashlib.sha256(text).hexdigest() == PLAIN_DIGEST
    geometries = [o["geometry"] for o in built.document["objects"].values()]
    assert not any("roof" in g or "facade" in g for g in geometries if isinstance(g, dict))


def test_the_same_seed_gives_the_same_scene() -> None:
    """WP-2.10e: same seed, same bytes; another seed, another draw."""
    first, again = _build(FIXTURE), _build(FIXTURE)
    assert json.dumps(first.document) == json.dumps(again.document)
    assert first.report == again.report
    assert json.dumps(_build(FIXTURE, seed=4).document) != json.dumps(first.document)


def test_a_house_looks_the_same_when_a_neighbour_is_added() -> None:
    """WP-2.10e: a house that does not join the new building keeps every number."""
    road: Way = ([(-60, -8), (60, -8)], {"highway": "residential"})
    before = _build([(_box(0, 0), _house())], line=road)
    after = _build([(_box(0, 0), _house()), (_box(15, 0), _house())], line=road)
    for key in ("geometry", "slots", "dirt"):
        assert _one(before).get(key) == _one(after).get(key)


def test_mapped_values_win_over_drawn_ones() -> None:
    """WP-2.10e: roof shape, slate, wall material and levels come from the map."""
    ways: list[Way] = []
    for x, tags in (
        (-45, {"roof:shape": "hipped", "roof:material": "slate"}),
        (-30, {"roof:shape": "gabled", "building:material": "brick"}),
        (-15, {"roof:shape": "flat", "building:material": "wood"}),
        (0, {"building:levels": "3", "building:material": "plaster", "roof:material": "metal"}),
    ):
        ways.append((_box(x, 0), {"building": "house", **tags}))
    for seed in range(5):
        built = _build(ways, seed)
        slate, brick, wood, tall = (_one(built, n) for n in (1, 2, 3, 4))
        assert slate["geometry"]["roof"]["form"] == "hipped"
        assert slate["slots"]["roof"] == "roof_slate"
        assert brick["geometry"]["roof"]["form"] == "gabled"
        assert brick["slots"]["walls"] in house_rules.BRICKS
        assert wood["geometry"].get("roof", {}).get("form", "flat") == "flat"
        assert wood["slots"]["walls"] == "timber"
        assert tall["geometry"]["facade"]["storeys"] == 3
        assert tall["slots"]["walls"] == "illustrative_render"
        assert tall["slots"]["roof"] == "roof_metal_light"
    materials = built.document["materials"]
    assert materials["slate"]["reflectance"]["spectrum_ids"] == ["slum:R006_sw"]
    assert "PETE_GDS382_Black" in materials["window_pane"]["reflectance"]["spectrum_ids"][0]
    assert any("slate-grey concrete tile" in line for line in built.summary)
    assert "illustrative_" in built.document["metadata"]["description"]
    assert not any("built flat" in line and "roof shape" in line for line in built.report)


def test_a_street_of_houses_has_four_wall_colours_and_no_blank_wall() -> None:
    """WP-2.10e: at least four wall colours; no house wall over 3.6 m without a window, save
    party walls."""
    ways = [(_box(-60 + 12 * (i % 10), 14 * (i // 10) - 20, 9, 3.7 + (i % 4)),
             _house(building__levels=str(1 + i % 2))) for i in range(40)]  # fmt: skip
    built = _build(ways)
    found = _buildings(built)
    assert len({o["slots"]["walls"] for o in found.values()}) >= 4
    for entry in found.values():
        geometry = ExtrudedPolygon.model_validate(entry["geometry"])
        mesh = prism_mesh(geometry)
        glass = mesh.vertices[mesh.faces[mesh.face_slot == mesh.slots.index("windows")]]
        ring = entry["geometry"]["outer_m"]
        for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True):
            length = math.dist((ax, ay), (bx, by))
            if length <= 3.6:
                continue
            off = (
                np.abs((glass[:, :, 1] - ay) * (bx - ax) - (glass[:, :, 0] - ax) * (by - ay))
                / length
            )
            assert np.any(np.all(off < 1e-6, axis=1)), "a blank wall"


def test_a_row_shares_its_roof_and_has_blank_party_walls() -> None:
    row = [(_box(9 * i - 20, 0), _house()) for i in range(4)]
    built = _build(row)
    found = [_one(built, n) for n in (1, 2, 3, 4)]
    assert len({(o["geometry"]["roof"]["form"], o["slots"]["roof"]) for o in found}) == 1
    blanks = [o["geometry"]["facade"]["blank"] for o in found]
    assert [len(b) for b in blanks] == [1, 2, 2, 1]
    for entry in found:
        blank = entry["geometry"]["facade"]["blank"]
        assert all(edge not in blank for edge, _ in entry["geometry"]["facade"]["doors"])


def test_a_door_faces_the_road() -> None:
    for side, edge in ((-8, 0), (15, 2)):
        road: Way = ([(-60, side), (60, side)], {"highway": "residential"})
        built = _build([(_box(0, 0), _house())], line=road)
        assert _one(built)["geometry"]["facade"]["doors"][0][0] == edge


def test_a_garage_gets_one_wide_door_and_no_windows() -> None:
    built = _build([(_box(0, 0, 3.6, 4.5), {"building": "garage"})])
    facade = _one(built)["geometry"]["facade"]
    assert "window_m" not in facade
    assert len(facade["doors"]) == 1
    assert facade["door_m"][0] == pytest.approx(2.4)


@pytest.mark.parametrize(
    ("way", "why"),
    [
        (([(0, 0), (14, 0), (7, 10)], _house()), "not close enough to a rectangle"),
        (
            ([(0, 0), (12, 0), (12, 5), (6, 5), (6, 11), (0, 11)], _house()),
            "not close enough to a rectangle",
        ),
        ((_box(0, 0, 25, 3), _house()), "too narrow or too deep"),
        ((_box(0, 0, 3, 3), _house()), "too small or too large"),
        ((_box(0, 0), _house(height="2.0")), "too low"),
        ((_box(0, 0), _house(height="0.05")), "too low"),
    ],
    ids=["triangle", "L", "sliver", "tiny", "low", "very-low"],
)
def test_an_outline_a_roof_does_not_fit_is_built_flat_and_counted(way: Way, why: str) -> None:
    """WP-2.10e: the fallbacks, each with its reason in the summary, never a crash."""
    for seed in range(8):  # the seeds that draw a flat roof need no reason
        built = _build([way], seed)
        if any("does not fit" in line for line in built.summary):
            break
    assert any(f"1 {why}" in line for line in built.summary)
    geometry = _one(built)["geometry"]
    assert geometry.get("roof", {}).get("form", "flat") == "flat"


def test_courtyards_and_self_touching_outlines_do_not_stop_the_build() -> None:
    """WP-2.10e: a courtyard house is flat with windows; a crossing outline is not built."""
    ring = [(-20, 0), (-8, 0), (-8, 10), (-20, 10)]
    hole = [(-17, 3), (-11, 3), (-11, 7), (-17, 7)]
    xml = _xml([(ring, _house(roof__shape="gabled")), (hole, {})]).decode()
    bow = [(0, 0), (8, 8), (8, 0), (0, 8)]
    both = _xml([(ring, _house(roof__shape="gabled")), (bow, _house())])
    built = scene_from_extract(parse_osm(both), BBOX, 3)
    assert set(_buildings(built)) == {"building_w1"}
    relation = xml.replace(
        "</osm>",
        '<relation id="7"><member type="way" ref="1" role="outer"/>'
        '<member type="way" ref="2" role="inner"/><tag k="type" v="multipolygon"/>'
        '<tag k="building" v="house"/><tag k="roof:shape" v="gabled"/></relation></osm>',
    ).replace('<tag k="building" v="house"/><tag k="roof:shape" v="gabled"/></way>', "</way>")
    built = scene_from_extract(parse_osm(relation.encode()), BBOX, 3)
    entry = built.document["objects"]["building_r7"]
    assert entry["geometry"]["holes_m"]
    assert "roof" not in entry["geometry"]
    assert entry["geometry"]["facade"]["window_m"]
    assert any("1 with a courtyard" in line for line in built.summary)


def test_the_scene_passes_its_checks_and_coarse_pixels_leave_out_parts() -> None:
    built = _build([(_box(12 * i - 40, 0), _house()) for i in range(8)])
    assert check_data(built.document, "scene").ok
    SceneSpec.model_validate(built.document)
    assert any("parts" in o["geometry"].get("roof", {}) for o in _buildings(built).values())
    coarse = _build(
        [(_box(12 * i - 40, 0), _house()) for i in range(8)],
        options=BuilderOptions(pixel_m=10),
    )
    assert not any("parts" in o["geometry"].get("roof", {}) for o in _buildings(coarse).values())
    assert any("too small for this ground pixel" in line for line in coarse.summary)


def test_every_roof_flat_when_pitched_roofs_are_off() -> None:
    built = _build(FIXTURE, options=BuilderOptions(pitched_roofs=False))
    geometries = [o["geometry"] for o in _buildings(built).values()]
    assert {g.get("roof", {}).get("form", "flat") for g in geometries} == {"flat"}
    assert any("facade" in g for g in geometries)


def test_the_option_is_named_and_says_what_is_valid() -> None:
    with pytest.raises(ValueError, match="'detailed' or 'plain'"):
        BuilderOptions.model_validate({"buildings": "fancy"})
