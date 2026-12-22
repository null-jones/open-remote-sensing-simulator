"""WP-2.10a-3: buildings, roads, areas, water and trees in local metres. Made-up areas, laid
out in metres and turned into latitude and longitude with the inverse projection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from xml.sax.saxutils import quoteattr

import numpy as np
import pytest

from orss.errors import InvalidGeoValueError, OsmLimitError
from orss.geo import LocalFrame
from orss.osm import limits, parse_osm
from orss.osm._rings import WorkBudget, _nest
from orss.osm._values import parse_count, parse_lanes, parse_length_m
from orss.osm.features import Features, Polygon, features_from_extract

FRAME = LocalFrame(52.0, 5.0)

type XY = tuple[float, float]


class Map:
    """An OSM XML document built from points in metres."""

    def __init__(self, frame: LocalFrame = FRAME) -> None:
        self.frame = frame
        self.ids: dict[XY, int] = {}
        self.parts: list[str] = []
        self.ways = 0

    def node(self, xy: XY, node_id: int | None = None, **tags: str) -> int:
        if node_id is None and not tags and xy in self.ids:
            return self.ids[xy]
        new = node_id if node_id is not None else len(self.ids) + 1
        if not tags:
            self.ids[xy] = new
        else:
            self.ids[(math.inf, float(new))] = new
        lat, lon = self.frame.from_local(*xy)
        lon = (float(lon) + 180.0) % 360.0 - 180.0
        self.parts.append(
            f'<node id="{new}" lat="{float(lat):.7f}" lon="{lon:.7f}">{_tags(tags)}</node>'
        )
        return new

    def way(self, points: Sequence[XY], tags: dict[str, str] | None = None) -> int:
        self.ways += 1
        way_id = 1000 + self.ways
        refs = "".join(f'<nd ref="{self.node(p)}"/>' for p in points)
        self.parts.append(f'<way id="{way_id}">{refs}{_tags(tags or {})}</way>')
        return way_id

    def relation(self, members: Sequence[tuple[int, str]], tags: dict[str, str]) -> int:
        rel_id = 2000 + len(self.parts)
        refs = "".join(f'<member type="way" ref="{r}" role="{role}"/>' for r, role in members)
        tags = {"type": "multipolygon", **tags}
        self.parts.append(f'<relation id="{rel_id}">{refs}{_tags(tags)}</relation>')
        return rel_id

    def features(self, **options: object) -> Features:
        data = f'<osm version="0.6">{"".join(self.parts)}</osm>'.encode()
        return features_from_extract(parse_osm(data), self.frame, **options)  # type: ignore[arg-type]


def _tags(tags: dict[str, str]) -> str:
    return "".join(f"<tag k={quoteattr(k)} v={quoteattr(v)}/>" for k, v in tags.items())


def square(x: float, y: float, side: float) -> list[XY]:
    return [(x, y), (x + side, y), (x + side, y + side), (x, y + side), (x, y)]


def area_m2(polygons: Sequence[Polygon]) -> float:
    return sum(p.area_m2 for p in polygons)


def near(points: Sequence[XY], expected: Sequence[XY]) -> bool:
    # 7 decimals of a degree are about 1 cm.
    return np.allclose(np.array(points), np.array(expected), atol=0.02)


GRASS = {"landuse": "grass"}


def test_every_kind_in_local_metres() -> None:
    m = Map()
    m.way(
        square(10, 20, 8),
        {"building": "house", "height": "6,5 m", "building:levels": "2", "roof:shape": "gabled"},
    )
    m.way(square(30, 20, 4), {"building:part": "yes", "min_height": "10 ft"})
    m.way([(0, 0), (100, 0)], {"highway": "residential", "width": "5", "lanes": "2"})
    m.way([(0, 5), (100, 5)], {"highway": "footway", "surface": "paving_stones"})
    m.way(square(40, 40, 10), {"amenity": "parking"})
    m.way(square(60, 40, 10), GRASS)
    m.way(square(80, 40, 10), {"landuse": "residential"})
    m.way(square(100, 40, 10), {"natural": "water", "water": "pond"})
    m.way([(0, 90), (100, 90)], {"waterway": "ditch", "width": "2 m"})
    m.way([(0, 70), (10, 70)], {"natural": "tree_row"})
    m.node((3, 4), natural="tree", height="12", diameter_crown="7.5")
    found = m.features()
    house, part = found.buildings
    assert near(house.polygons[0].outer, square(10, 20, 8)[:-1])
    assert (house.value, house.part, house.roof_shape) == ("house", False, "gabled")
    assert (house.height_m, house.levels, house.min_height_m) == (6.5, 2.0, None)
    assert (part.part, part.min_height_m, part.height_m) == (True, pytest.approx(3.048), None)
    road, path = found.roads
    assert near(road.line, [(0, 0), (100, 0)])
    assert (road.value, road.width_m, road.lanes, road.surface) == ("residential", 5.0, 2, None)
    assert (path.width_m, path.lanes, path.surface) == (None, None, "paving_stones")
    assert [(a.category, a.value) for a in found.areas] == [
        ("parking", "parking"),
        ("grass", "grass"),
        ("land_use", "residential"),
    ]
    assert [w.value for w in found.water_areas] == ["pond"]
    assert [(w.value, w.width_m) for w in found.water_lines] == [("ditch", 2.0)]
    assert len(found.tree_rows) == 1
    (tree,) = found.trees
    assert near([tree.position], [(3, 4)])
    assert (tree.height_m, tree.crown_diameter_m) == (12.0, 7.5)
    assert found.report() == ()
    assert found.attribution == "© OpenStreetMap contributors"
    assert "ODbL" in found.licence
    assert (found.origin_latitude_deg, found.origin_longitude_deg) == (52.0, 5.0)


@pytest.mark.parametrize(
    ("text", "metres"),
    [
        ("3.5", 3.5),
        ("3.5 m", 3.5),
        ("3,5", 3.5),
        ("12'6\"", 12 * 0.3048 + 6 * 0.0254),
        ("12'", 12 * 0.3048),
        ("10 ft", 3.048),
        ("2 mi", 3218.688),
    ],
)
def test_lengths(text: str, metres: float) -> None:
    assert parse_length_m(text) == pytest.approx(metres, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "text", ["", "tall", "-3", "3;4", "1,000", "3 metres", "nan", "1e3", "999999 mi", "٣"]
)
def test_other_lengths_are_not_guessed(text: str) -> None:
    assert parse_length_m(text) is None


def test_other_numbers() -> None:
    assert parse_count("2.5") == 2.5
    assert parse_count("2 m") is None
    assert parse_lanes("2") == 2
    assert parse_lanes("0") is None
    assert parse_lanes("-1") is None


def test_unreadable_values_are_counted_with_examples() -> None:
    m = Map()
    for i in range(7):
        m.way(square(i * 20, 0, 5), {"building": "yes", "height": f"tall{i}\x85"})
    found = m.features()
    assert all(b.height_m is None and b.levels is None for b in found.buildings)
    (unread,) = found.unreadable
    assert (unread.key, unread.count, len(unread.examples)) == ("height", 7, 5)
    assert "\x85" not in found.report()[0]


def test_outer_ways_in_any_order_and_direction_with_a_hole() -> None:
    m = Map()
    a = m.way([(0, 0), (100, 0), (100, 100)], {})
    b = m.way([(0, 0), (0, 100), (100, 100)], {})
    inner = m.way(square(20, 20, 30), {})
    m.relation([(inner, "inner"), (b, "outer"), (a, "outer")], GRASS)
    (area,) = m.features().areas
    (polygon,) = area.polygons
    assert polygon.area_m2 == pytest.approx(10_000 - 900, abs=2)
    assert len(polygon.holes) == 1
    assert area.source.kind == "relation"


def test_wrong_roles_are_reported_and_the_geometry_wins() -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), {})
    inner = m.way(square(20, 20, 30), {})
    relation = m.relation([(outer, "inner"), (inner, "outer")], GRASS)
    found = m.features()
    assert area_m2(found.areas[0].polygons) == pytest.approx(9100, abs=2)
    assert found.role_disagreements == (relation,)
    assert "roles" in found.report()[0]


def test_nesting_island_in_a_lake() -> None:
    m = Map()
    ways = [m.way(square(x, x, side), {}) for x, side in [(0, 100), (10, 80), (30, 20)]]
    m.relation(list(zip(ways, ["outer", "inner", "outer"], strict=True)), {"natural": "water"})
    (water,) = m.features().water_areas
    assert len(water.polygons) == 2
    assert area_m2(water.polygons) == pytest.approx(10_000 - 6400 + 400, abs=4)


@pytest.mark.parametrize(
    ("rings", "polygons", "holes", "total"),
    [
        # two squares meeting at one corner, as one way
        ([[(0, 0), (10, 0), (10, 10), (20, 10), (20, 20), (10, 20), (10, 10), (0, 10)]], 2, 0, 200),
        # a hole touching its outer ring at one node, as one way
        ([[(0, 0), (30, 0), (30, 30), (0, 30), (0, 0), (20, 10), (10, 20)]], 1, 1, 750),
        # two holes touching each other at one node
        (
            [
                square(0, 0, 100),
                [(10, 10), (20, 10), (20, 20), (10, 20)],
                [(20, 20), (30, 20), (30, 30), (20, 30)],
            ],
            1,
            2,
            9800,
        ),
    ],
)
def test_rings_that_touch_at_a_node_are_split(
    rings: list[list[XY]], polygons: int, holes: int, total: float
) -> None:
    m = Map()
    ways = [m.way([*r, r[0]] if r[0] != r[-1] else r, {}) for r in rings]
    m.relation([(w, "") for w in ways], GRASS)
    found = m.features()
    assert found.skipped == ()
    got = found.areas[0].polygons
    assert (len(got), sum(len(p.holes) for p in got)) == (polygons, holes)
    assert area_m2(got) == pytest.approx(total, abs=2)


@pytest.mark.parametrize(
    ("rings", "reason"),
    [
        ([[(0, 0), (10, 10), (10, 0), (0, 20), (0, 0)]], "crosses"),
        ([square(0, 0, 10), square(5, 5, 10)], "crosses"),
        ([square(0, 0, 10), [(10, 0), (20, 0), (20, 5), (10, 5), (10, 0)]], "same edge"),
        ([square(0, 0, 10), [(10, 5), (20, 2), (20, 8), (10, 5)]], "touches"),
        ([square(0, 0, 10), square(0, 0, 10)], "same edge"),
        ([[(0, 0), (10, 0), (20, 0), (0, 0)]], "no area"),
        ([[(0, 0), (10, 0), (10, 10)]], "not closed"),
    ],
    ids=["bowtie", "overlap", "shared_side", "vertex_on_edge", "twice", "flat", "open"],
)
def test_bad_outlines_are_left_out_and_named(rings: list[list[XY]], reason: str) -> None:
    m = Map()
    ways = [m.way(r, {}) for r in rings]
    relation = m.relation([(w, "outer") for w in ways], {"natural": "water", "name": "Plas"})
    found = m.features()
    assert found.water_areas == ()
    (skipped,) = found.skipped
    assert (skipped.kind, skipped.id, skipped.name) == ("relation", relation, "Plas")
    assert reason in skipped.reason


def test_a_multipolygon_cut_by_the_extract_edge_is_named_with_what_is_there() -> None:
    m = Map()
    a = m.way([(0, 0), (100, 0), (100, 50)], {})
    relation = m.relation(
        [(a, "outer"), (77, "outer"), (78, "inner")], {"natural": "wood", "name": "Het Bos"}
    )
    found = m.features()
    assert found.areas == ()
    (skipped,) = found.skipped
    assert (skipped.id, skipped.missing, skipped.what) == (relation, 2, "wood=wood")
    assert skipped.present_length_m == pytest.approx(150, abs=0.1)
    line = found.report()[0]
    for text in (f"relation {relation}", "'Het Bos'", "2 of 3 member way(s)", "150 m", "out geom"):
        assert text in line


def test_incomplete_and_open_ways() -> None:
    m = Map()
    m.parts.append('<way id="5"><nd ref="901"/><nd ref="902"/><tag k="building" v="yes"/></way>')
    m.way([(0, 0), (10, 0), (10, 10)], GRASS)
    a, b, c = (m.node(p) for p in [(0, 20), (30, 20), (60, 20)])
    m.parts.append(
        f'<way id="6"><nd ref="{a}"/><nd ref="{b}"/><nd ref="903"/><nd ref="{c}"/>'
        f'<nd ref="{a}"/><tag k="highway" v="service"/></way>'
    )
    found = m.features()
    assert (found.buildings, found.areas) == ((), ())
    assert [len(r.line) for r in found.roads] == [2, 2]
    assert [(s.id, s.missing) for s in found.skipped] == [(5, 2), (6, 1), (1001, 0)]
    assert found.skipped[1].present_length_m == pytest.approx(90, abs=0.1)


def test_outer_way_is_not_drawn_twice_only_for_the_same_kind() -> None:
    m = Map()
    same = m.way(square(0, 0, 50), GRASS)
    other = m.way(square(100, 0, 50), {"building": "yes", "highway": "footway", **GRASS})
    m.relation([(same, "outer")], GRASS)
    m.relation([(other, "outer")], GRASS)
    found = m.features()
    assert [(a.source.kind, a.category) for a in found.areas] == [("relation", "grass")] * 2
    assert [b.source.id for b in found.buildings] == [other]
    assert [r.source.id for r in found.roads] == [other]


def test_old_style_tags_on_the_outer_way() -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), {"building": "yes"})
    inner = m.way(square(20, 20, 30), {})
    m.relation([(outer, "outer"), (inner, "inner")], {})
    (building,) = m.features().buildings
    assert building.source.kind == "relation"
    assert area_m2(building.polygons) == pytest.approx(9100, abs=2)


def test_highways_that_close_on_themselves() -> None:
    m = Map()
    m.way(square(0, 0, 20), {"highway": "tertiary", "junction": "roundabout"})
    m.way(square(40, 0, 20), {"highway": "pedestrian", "area": "yes"})
    m.way(square(80, 0, 20), {"highway": "pedestrian", "place": "square"})
    found = m.features()
    assert [len(r.line) for r in found.roads] == [5]
    assert [(a.category, a.value) for a in found.areas] == [("paved", "pedestrian")] * 2


def test_what_is_above_or_below_the_ground_is_typed() -> None:
    m = Map()
    m.way([(0, 0), (9, 0)], {"highway": "primary", "tunnel": "yes", "layer": "-1"})
    m.way([(0, 2), (9, 2)], {"highway": "primary", "bridge": "viaduct", "covered": "no"})
    m.way([(0, 4), (9, 4)], {"highway": "footway", "level": "0;1", "covered": "arcade"})
    m.way(square(20, 0, 5), {"amenity": "parking", "parking": "underground"})
    m.way(square(30, 0, 5), {"amenity": "parking", "location": "underground", "layer": "x"})
    found = m.features()
    tunnel, bridge, arcade = (r.source for r in found.roads)
    assert (tunnel.tunnel, tunnel.layer, tunnel.bridge) == ("yes", -1, None)
    assert (bridge.bridge, bridge.covered, bridge.tunnel) == ("viaduct", None, None)
    assert (arcade.level, arcade.covered, arcade.layer) == ("0;1", "arcade", None)
    assert [a.source.underground for a in found.areas] == [True, True]
    assert found.areas[0].source.tags["parking"] == "underground"
    assert [u.key for u in found.unreadable] == ["layer"]


def test_selecting_a_rectangle_keeps_shapes_whole() -> None:
    m = Map()
    m.way(square(90, 0, 20), {"building": "across"})
    m.way(square(200, 0, 20), {"building": "outside"})
    m.way(square(-500, -500, 1000), {"landuse": "around"})
    ring = m.way(square(-400, -400, 900), {})
    hole = m.way(square(-10, -10, 300), {})
    m.relation([(ring, "outer"), (hole, "inner")], {"natural": "water"})
    m.way([(-50, 50), (300, 50)], {"highway": "through"})
    m.way([(150, -50), (150, 200)], {"highway": "beside"})
    m.node((50, 50), natural="tree")
    m.node((150, 50), natural="tree")
    found = m.features(select_m=(0.0, 0.0, 100.0, 100.0))
    assert [b.value for b in found.buildings] == ["across"]
    assert near(found.buildings[0].polygons[0].outer, square(90, 0, 20)[:-1])
    assert [r.value for r in found.roads] == ["through"]
    assert [a.value for a in found.areas] == ["around"]
    assert found.water_areas == ()  # the rectangle is wholly in the lake's hole
    assert len(found.trees) == 1
    with pytest.raises(InvalidGeoValueError, match="select_m"):
        m.features(select_m=(1.0, 0.0, 0.0, 1.0))


@pytest.mark.parametrize("far", [(50_100.0, 0.0), (0.0, -3_000_000.0)])
def test_far_positions_are_refused(far: XY) -> None:
    m = Map()
    m.way([(0, 0), far], {"highway": "primary"})
    with pytest.raises(OsmLimitError, match="50 km"):
        m.features(select_m=(0.0, 0.0, 1.0, 1.0))


def test_far_tree_and_other_side_of_the_earth() -> None:
    m = Map()
    m.node((0.0, 60_000.0), natural="tree")
    with pytest.raises(OsmLimitError, match=r"node 1: 60 km"):
        m.features()
    data = b'<osm><node id="1" lat="0" lon="-175"><tag k="natural" v="tree"/></node></osm>'
    with pytest.raises(OsmLimitError, match="50 km"):
        features_from_extract(parse_osm(data), FRAME)


def test_across_the_antimeridian() -> None:
    m = Map(LocalFrame(-17.0, 180.0))
    m.way(square(-50, -50, 100), {"building": "yes"})
    (building,) = m.features().buildings
    assert area_m2(building.polygons) == pytest.approx(10_000, abs=5)


def test_member_geometry_joins_by_position() -> None:
    def point(x: float, y: float) -> str:
        lat, lon = FRAME.from_local(x, y)
        return f'{{"lat": {float(lat):.7f}, "lon": {float(lon):.7f}}}'

    def member(points: list[XY]) -> str:
        geometry = ",".join(point(*p) for p in points)
        return f'{{"type": "way", "ref": {len(points)}, "role": "outer", "geometry": [{geometry}]}}'

    members = ",".join(
        [member([(0, 0), (10, 0), (10, 10)]), member([(0, 0), (0, 5), (0, 10), (10, 10)])]
    )
    data = (
        '{"elements": [{"type": "relation", "id": 1, "tags": {"type": "multipolygon",'
        f' "natural": "water"}}, "members": [{members}]}}]}}'
    )
    (water,) = features_from_extract(parse_osm(data.encode()), FRAME).water_areas
    assert area_m2(water.polygons) == pytest.approx(100, abs=1)


@pytest.mark.parametrize("seed", range(40))
def test_rings_from_cut_shuffled_and_reversed_ways_keep_their_area(seed: int) -> None:
    rng = np.random.default_rng(np.random.SeedSequence([2103, seed]))

    def star(cx: float, cy: float, low: float, high: float) -> list[XY]:
        n = int(rng.integers(5, 40))
        angles = (np.arange(n) + rng.uniform(0.1, 0.9, n)) * 2 * np.pi / n
        radii = rng.uniform(low, high, n)
        return [
            (cx + r * math.cos(a), cy + r * math.sin(a)) for r, a in zip(radii, angles, strict=True)
        ]

    def shoelace(ring: list[XY]) -> float:
        x, y = np.array(ring).T
        return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2

    rings = [star(0, 0, 200, 300)]
    # holes in separate quadrants, well inside the smallest radius of the outer ring
    rings += [star(x, y, 10, 40) for x, y in [(60, 60), (-60, 60), (-60, -60)]]
    rings.append(star(900, 0, 50, 100))
    m = Map()
    members = []
    for ring in rings:
        n = len(ring)
        cuts = sorted(rng.choice(n, size=int(rng.integers(1, 6)), replace=False).tolist())
        for start, stop in zip(cuts, [*cuts[1:], cuts[0] + n], strict=True):
            piece = [ring[i % n] for i in range(start, stop + 1)]
            if rng.random() < 0.5:
                piece.reverse()
            members.append(m.way(piece, {}))
    order = rng.permutation(len(members))
    m.relation([(members[i], "") for i in order], GRASS)
    found = m.features()
    assert found.skipped == ()
    polygons = found.areas[0].polygons
    assert (len(polygons), sorted(len(p.holes) for p in polygons)) == (2, [0, 3])
    expected = shoelace(rings[0]) - sum(map(shoelace, rings[1:4])) + shoelace(rings[4])
    # each corner is moved at most 1 cm by the 7 decimals
    perimeter = sum(math.dist(a, b) for r in rings for a, b in zip(r, r[1:] + r[:1], strict=True))
    assert area_m2(polygons) == pytest.approx(expected, abs=0.01 * perimeter, rel=0)


def crossings(point: XY, ring: Sequence[XY]) -> int:
    """An independent count: edges a ray towards +y meets."""
    count = 0
    for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True):
        if min(ax, bx) <= point[0] < max(ax, bx):
            count += ay + (point[0] - ax) / (bx - ax) * (by - ay) > point[1]
    return count


@pytest.mark.parametrize("seed", range(10))
def test_holes_lie_in_their_polygon(seed: int) -> None:
    rng = np.random.default_rng(np.random.SeedSequence([2104, seed]))
    m = Map()
    members = []
    cells = rng.permutation(16)[:9]
    for cell in cells[:2]:
        members.append(m.way(square(float(cell % 4) * 100, float(cell // 4) * 100, 90), {}))
    for cell in cells[:2]:
        x, y = float(cell % 4) * 100, float(cell // 4) * 100
        for dx, dy in rng.permutation([[10, 10], [50, 10], [10, 50], [50, 50]])[:2]:
            members.append(m.way(square(x + float(dx), y + float(dy), 20), {}))
    m.relation([(w, "") for w in rng.permutation(members).tolist()], GRASS)
    polygons = m.features().areas[0].polygons
    assert len(polygons) == 2
    for polygon in polygons:
        assert len(polygon.holes) == 2
        for hole in polygon.holes:
            assert all(crossings(p, polygon.outer) % 2 == 1 for p in hole)


def test_work_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    m = Map()
    m.way(square(0, 0, 10), GRASS)
    way = m.way([(0, 0), (1, 0), (2, 0), (3, 0)], {})
    m.relation([(way, "outer")] * 5, GRASS)
    monkeypatch.setattr(limits, "MAX_FEATURE_POSITIONS", 20)
    with pytest.raises(OsmLimitError, match="MAX_FEATURE_POSITIONS"):
        m.features()
    monkeypatch.setattr(limits, "MAX_FEATURE_POSITIONS", 100)
    monkeypatch.setattr(limits, "MAX_RING_EDGES", 3)
    with pytest.raises(OsmLimitError, match="MAX_RING_EDGES"):
        m.features()
    monkeypatch.setattr(limits, "MAX_RING_EDGES", 100)
    monkeypatch.setattr(limits, "MAX_SEGMENT_TESTS", 1)
    with pytest.raises(OsmLimitError, match="MAX_SEGMENT_TESTS"):
        m.features()


def test_an_empty_extract_and_other_relations() -> None:
    assert Map().features().report() == ()
    m = Map()
    way = m.way(square(0, 0, 10), {})
    m.parts.append(
        f'<relation id="9"><member type="way" ref="{way}" role="outer"/>'
        '<tag k="type" v="boundary"/><tag k="landuse" v="grass"/></relation>'
    )
    m.parts.append(
        '<relation id="10"><tag k="type" v="multipolygon"/><tag k="landuse" v="grass"/></relation>'
    )
    found = m.features()
    assert found.areas == ()
    assert [s.reason for s in found.skipped] == ["the relation has no way members"]


def test_remaining_tag_rules() -> None:
    m = Map()
    for i, tags in enumerate(
        [
            {"place": "square"},
            {"area:highway": "footway"},
            {"landuse": "reservoir", "name": "Bak"},
            {"waterway": "riverbank"},
            {"leisure": "pitch"},
            {"building": "no"},
        ]
    ):
        m.way(square(i * 20, 0, 10), tags)
    m.way([(0, 40)], {"highway": "stump"})
    first = m.way(square(0, 60, 10), GRASS)
    second = m.way(square(20, 60, 10), {"building": "yes"})
    m.relation([(first, "outer"), (second, "outer")], {})  # outer ways disagree: no feature
    found = m.features()
    assert [(a.category, a.value) for a in found.areas] == [
        ("paved", "square"),
        ("paved", "footway"),
        ("leisure", "pitch"),
        ("grass", "grass"),
    ]
    assert [(w.value, w.source.name) for w in found.water_areas] == [
        ("reservoir", "Bak"),
        ("riverbank", None),
    ]
    assert [s.reason for s in found.skipped] == ["fewer than two points"]


def test_a_way_with_geometry_and_no_node_ids() -> None:
    points = ",".join(
        f'{{"lat": {float(lat):.7f}, "lon": {float(lon):.7f}}}'
        for lat, lon in (FRAME.from_local(*p) for p in square(0, 0, 10))
    )
    data = (
        '{"elements": [{"type": "way", "id": 1, "tags": {"building": "yes"},'
        f' "geometry": [{points}]}}]}}'
    )
    (building,) = features_from_extract(parse_osm(data.encode()), FRAME).buildings
    assert area_m2(building.polygons) == pytest.approx(100, abs=1)


def test_hedges_walls_and_fences_are_typed_lines() -> None:
    m = Map()
    m.way([(0, 0), (20, 0)], {"barrier": "hedge", "height": "1,2", "width": "0.8"})
    m.way([(0, 2), (20, 2)], {"barrier": "retaining_wall", "height": "tall"})
    m.way(square(0, 10, 10), {"barrier": "fence", "landuse": "grass"})
    m.way(square(20, 10, 4), {"barrier": "hedge", "area": "yes"})
    m.way([(0, 4), (9, 4)], {"barrier": "kerb"})  # not one of them
    found = m.features()
    hedge, wall, fence = found.barriers
    assert (hedge.kind, hedge.value, hedge.height_m, hedge.width_m) == ("hedge", "hedge", 1.2, 0.8)
    assert near(hedge.line, [(0, 0), (20, 0)])
    assert (wall.kind, wall.value, wall.height_m) == ("wall", "retaining_wall", None)
    assert (fence.kind, len(fence.line)) == ("fence", 5)
    assert [a.category for a in found.areas] == ["grass", "hedge"]
    assert [u.key for u in found.unreadable] == ["height"]


def test_a_multipolygon_outer_way_keeps_its_fence() -> None:
    m = Map()
    fenced = m.way(square(0, 0, 50), {"barrier": "fence", "landuse": "grass"})
    bare = m.way(square(100, 0, 50), GRASS)
    m.relation([(fenced, "outer"), (bare, "outer")], {})  # old style: tags on the ways
    found = m.features()
    assert [a.source.kind for a in found.areas] == ["relation"]
    assert [b.source.id for b in found.barriers] == [fenced]


@pytest.mark.parametrize(
    ("tags", "kind", "value"),
    [
        ({"man_made": "tower", "tower:type": "communication"}, "tower", "communication"),
        ({"man_made": "mast"}, "mast", "mast"),
        ({"man_made": "water_tower"}, "water_tower", "water_tower"),
        ({"power": "tower"}, "power_tower", "tower"),
        ({"power": "pole"}, "power_pole", "pole"),
        ({"highway": "street_lamp"}, "street_lamp", "street_lamp"),
        ({"highway": "traffic_signals"}, "traffic_signals", "traffic_signals"),
        ({"highway": "give_way"}, "sign", "give_way"),
        ({"highway": "stop", "traffic_sign": "NL:B7"}, "sign", "NL:B7"),
        ({"traffic_sign": "NL:A1"}, "sign", "NL:A1"),
        ({"amenity": "waste_basket"}, "waste_basket", "waste_basket"),
        ({"amenity": "waste_disposal"}, "waste_container", "waste_disposal"),
        ({"amenity": "bench"}, "bench", "bench"),
        ({"amenity": "bicycle_parking"}, "bicycle_rack", "bicycle_parking"),
        ({"emergency": "fire_hydrant"}, "hydrant", "fire_hydrant"),
        ({"barrier": "gate"}, "gate", "gate"),
        ({"barrier": "bollard"}, "bollard", "bollard"),
    ],
)
def test_standing_points(tags: dict[str, str], kind: str, value: str) -> None:
    m = Map()
    m.node((7, -3), **tags, height="4 m")
    (thing,) = m.features().standing
    assert (thing.kind, thing.value, thing.height_m, thing.on_road) == (kind, value, 4.0, False)
    assert near([thing.position], [(7, -3)])
    assert dict(thing.source.tags) == {**tags, "height": "4 m"}


def test_standing_points_on_a_road_are_marked_and_selected() -> None:
    m = Map()
    signal = m.node((10, 0), node_id=500, highway="traffic_signals")
    start = m.node((0, 0))
    m.parts.append(
        f'<way id="7"><nd ref="{start}"/><nd ref="{signal}"/><tag k="highway" v="primary"/></way>'
    )
    m.node((10, 5), highway="street_lamp")
    m.node((900, 0), highway="street_lamp")
    m.node((1, 1), highway="crossing")  # flat: not a standing thing
    found = m.features(select_m=(0.0, -10.0, 100.0, 10.0))
    assert [(s.kind, s.on_road) for s in found.standing] == [
        ("street_lamp", False),
        ("traffic_signals", True),
    ]


def test_far_standing_points_are_refused() -> None:
    m = Map()
    m.node((0.0, 60_000.0), amenity="bench")
    with pytest.raises(OsmLimitError, match=r"node 1: 60 km"):
        m.features()


# --------------------------------------------------------------------------- the review of 8e8027e


def test_b1_a_crossing_at_two_nodes_of_one_position_is_split_there() -> None:
    m = Map()
    at = [(-10, -10), (0, 0), (5, 5), (5, -5), (0, 0), (-10, 10)]
    refs = []
    for number, xy in enumerate(at, start=1):
        m.ids.pop(xy, None)
        refs.append(m.node(xy, node_id=number))
    body = "".join(f'<nd ref="{r}"/>' for r in [*refs, 1])
    m.parts.append(f'<way id="9">{body}<tag k="landuse" v="grass"/></way>')
    found = m.features()
    polygons = found.areas[0].polygons
    assert (len(polygons), sum(len(p.holes) for p in polygons)) == (2, 0)
    assert area_m2(polygons) == pytest.approx(125, abs=0.5)


@pytest.mark.parametrize(
    "tags", [{"height": "30", "building:levels": "9", "layer": "1", "name": "Toren"}]
)
def test_b2_old_style_takes_the_tags_of_the_outer_way(tags: dict[str, str]) -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), {"building": "yes", **tags})
    m.relation([(outer, "outer")], {})
    (building,) = m.features().buildings
    assert building.source.kind == "relation"
    assert (building.height_m, building.levels, building.source.layer) == (30.0, 9.0, 1)
    assert building.source.name == "Toren"


def test_b2_a_tagged_relation_takes_what_only_its_outer_way_says() -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), {"building": "yes", "height": "30"})
    m.relation([(outer, "outer")], {"building": "yes"})
    (building,) = m.features().buildings
    assert (building.source.kind, building.height_m) == ("relation", 30.0)


def heights(found: Features) -> list[tuple[int | None, float | None, int]]:
    return [(b.source.index, b.height_m, round(area_m2(b.polygons))) for b in found.buildings]


def two_outers(first: dict[str, str], second: dict[str, str], relation: dict[str, str]) -> Features:
    m = Map()
    a = m.way(square(0, 0, 20), first)
    b = m.way(square(40, 0, 5), second)
    m.relation([(a, "outer"), (b, "outer")], relation)
    return m.features()


def test_b2_a_height_stays_on_the_ring_it_is_on() -> None:
    found = two_outers(
        {"building": "yes", "height": "30"}, {"building": "yes"}, {"building": "yes"}
    )
    assert heights(found) == [(0, 30.0, 400), (1, None, 25)]
    assert [b.source.kind for b in found.buildings] == ["relation"] * 2


@pytest.mark.parametrize("relation", [{}, {"building": "yes"}])
def test_b2_outers_that_differ_make_a_building_each(relation: dict[str, str]) -> None:
    found = two_outers(
        {"building": "house", "height": "30"}, {"building": "garage", "height": "3"}, relation
    )
    assert heights(found) == [(0, 30.0, 400), (1, 3.0, 25)]
    values = ["yes", "yes"] if relation else ["house", "garage"]
    assert [b.value for b in found.buildings] == values


def test_b2_of_three_outers_two_agree() -> None:
    m = Map()
    ways = [
        m.way(square(x, 0, 10), {"building": "yes", "height": h})
        for x, h in [(0, "9"), (20, "9"), (40, "4")]
    ]
    m.relation([(w, "outer") for w in ways], {"building": "yes"})
    found = m.features()
    assert heights(found) == [(0, 9.0, 100), (1, 9.0, 100), (2, 4.0, 100)]
    assert len({(b.source.kind, b.source.id, b.source.index) for b in found.buildings}) == 3


def test_b2_outers_that_agree_stay_one_building() -> None:
    both = {"building": "yes", "height": "9"}
    found = two_outers(both, both, {"building": "yes", "name": "Hof"})
    assert heights(found) == [(None, 9.0, 425)]


def test_b2_areas_whose_outers_differ_in_value_are_apart() -> None:
    found = two_outers({"landuse": "grass"}, {"landuse": "meadow"}, {})
    assert [(a.source.index, a.value) for a in found.areas] == [(0, "grass"), (1, "meadow")]


def test_b2_ways_of_one_ring_that_differ_are_reported() -> None:
    m = Map()
    ring = square(0, 0, 20)
    a = m.way(ring[:3], {"height": "30"})
    b = m.way(ring[2:], {"height": "3"})
    other = m.way(square(40, 0, 5), {"height": "5"})
    m.relation([(a, "outer"), (b, "outer"), (other, "outer")], {"building": "yes"})
    found = m.features()
    assert heights(found) == [(0, None, 400), (1, 5.0, 25)]
    assert any("differ in height" in line for line in found.report())


@pytest.mark.parametrize(
    ("relation_tags", "way_tags"),
    [
        ({"leisure": "park"}, {"leisure": "pitch"}),
        ({"landuse": "residential"}, {"landuse": "commercial"}),
    ],
)
def test_b2_an_outer_way_of_another_value_is_still_drawn(
    relation_tags: dict[str, str], way_tags: dict[str, str]
) -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), way_tags)
    m.relation([(outer, "outer")], relation_tags)
    assert sorted(a.value for a in m.features().areas) == sorted(
        [*relation_tags.values(), *way_tags.values()]
    )


def test_b2_a_hole_with_an_empty_role_is_still_drawn() -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), {})
    meadow = m.way(square(20, 20, 30), {"landuse": "meadow"})
    m.relation([(outer, ""), (meadow, "")], GRASS)
    assert sorted(a.value for a in m.features().areas) == ["grass", "meadow"]


def test_s2_inner_rings_that_share_an_edge_make_one_hole() -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), {})
    a = m.way(square(10, 10, 20), {})
    b = m.way(square(30, 10, 20), {})
    m.relation([(outer, "outer"), (a, "inner"), (b, "inner")], GRASS)
    found = m.features()
    (area,) = found.areas
    assert area_m2(area.polygons) == pytest.approx(10_000 - 800, abs=2)


def test_s3_a_doubled_node_and_a_tiny_inner_ring_are_repaired() -> None:
    m = Map()
    ring = square(0, 0, 100)
    m.way([ring[0], ring[1], ring[1], *ring[2:]], {})
    outer = m.ways + 1000
    tiny = m.way(square(50, 50, 0.05), {})
    m.relation([(outer, "outer"), (tiny, "inner")], GRASS)
    found = m.features()
    (area,) = found.areas
    assert area_m2(area.polygons) == pytest.approx(10_000, abs=2)
    assert found.report()


def test_s4_a_pedestrian_multipolygon_is_paved() -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), {})
    m.relation([(outer, "outer")], {"highway": "pedestrian"})
    assert [(a.category, a.value) for a in m.features().areas] == [("paved", "pedestrian")]


@pytest.mark.parametrize("value", ["proposed", "construction", "razed", "elevator"])
def test_s5_what_is_not_there_is_not_built(value: str) -> None:
    m = Map()
    m.way([(0, 0), (10, 0)], {"highway": value})
    found = m.features()
    assert found.roads == ()
    assert any(value in line for line in found.report()), found.report()


@pytest.mark.parametrize("value", ["proposed", "construction", "demolished"])
def test_s5_no_building_that_is_not_there(value: str) -> None:
    m = Map()
    m.way(square(0, 0, 10), {"building": value})
    assert m.features().buildings == ()


@pytest.mark.parametrize("value", ["services", "rest_area", "platform"])
def test_s5_closed_places_are_areas(value: str) -> None:
    m = Map()
    m.way(square(0, 0, 10), {"highway": value})
    found = m.features()
    assert (found.roads, [a.value for a in found.areas]) == ((), [value])


def test_s6_what_was_not_used_is_counted() -> None:
    m = Map()
    m.node((0, 0), building="yes")
    m.node((5, 0), amenity="parking")
    way = m.way(square(20, 0, 10), {})
    m.parts.append(
        f'<relation id="9"><member type="way" ref="{way}" role="outer"/>'
        '<tag k="type" v="boundary"/><tag k="landuse" v="grass"/></relation>'
    )
    lines = m.features().report()
    for tag in ("building=yes", "amenity=parking", "landuse=grass"):
        assert any(tag in line for line in lines), (tag, lines)


@pytest.mark.parametrize(
    ("tags", "key", "value"),
    [
        ({"leisure": "swimming_pool"}, "water_areas", "swimming_pool"),
        ({"natural": "sand"}, "areas", "sand"),
        ({"natural": "beach"}, "areas", "beach"),
        ({"natural": "wetland"}, "areas", "wetland"),
        ({"landcover": "grass"}, "areas", "grass"),
        ({"waterway": "canal", "area": "yes"}, "water_areas", "canal"),
    ],
)
def test_s6_more_kinds_of_ground(tags: dict[str, str], key: str, value: str) -> None:
    m = Map()
    m.way(square(0, 0, 10), tags)
    assert [f.value for f in getattr(m.features(), key)] == [value]


def test_s6_land_use_under_a_wood_keeps_both_in_order() -> None:
    m = Map()
    m.way(square(0, 0, 10), {"landuse": "residential", "natural": "wood"})
    assert [a.value for a in m.features().areas] == ["residential", "wood"]


def test_s7_one_far_relation_does_not_refuse_the_rest() -> None:
    m = Map()
    m.way(square(0, 0, 10), GRASS)
    far = m.way(square(70_000, 0, 10), {})
    relation = m.relation([(far, "outer")], {"natural": "water", "name": "Ver"})
    found = m.features()
    assert len(found.areas) == 1
    assert any(str(relation) in line and "50 km" in line for line in found.report())


@pytest.mark.parametrize(
    ("tags", "key"),
    [
        ({"building": "yes", "height": "99999"}, "height"),
        ({"building": "yes", "building:levels": "9999999"}, "building:levels"),
        ({"building": "yes", "height": "0"}, "height"),
        ({"highway": "primary", "width": "0"}, "width"),
    ],
)
def test_s8_values_beyond_reason_are_unreadable(tags: dict[str, str], key: str) -> None:
    m = Map()
    m.way(square(0, 0, 10), tags)
    assert [u.key for u in m.features().unreadable] == [key]


def test_s8_a_floor_above_the_top_is_reported() -> None:
    m = Map()
    m.way(square(0, 0, 10), {"building": "yes", "height": "3", "min_height": "5"})
    assert any("min_height" in line for line in m.features().report())


def test_m1_m2_a_bad_value_is_counted_once_per_element_with_its_kind() -> None:
    m = Map()
    a, b, c = (m.node(p) for p in [(0, 0), (30, 0), (60, 0)])
    m.parts.append(
        f'<way id="6"><nd ref="{a}"/><nd ref="{b}"/><nd ref="903"/><nd ref="{c}"/><nd ref="{a}"/>'
        '<tag k="highway" v="service"/><tag k="width" v="wide"/></way>'
    )
    found = m.features()
    (unread,) = found.unreadable
    assert unread.count == 1
    assert "way 6" in found.report()[-1]


def test_m3_the_report_is_of_the_selected_rectangle() -> None:
    m = Map()
    m.way([(200, 0), (210, 0), (210, 10)], GRASS)
    m.way(square(300, 0, 10), {"building": "yes", "height": "tall"})
    assert m.features(select_m=(0.0, 0.0, 100.0, 100.0)).report() == ()


def test_m5_no_road_of_no_length() -> None:
    m = Map()
    m.way([(0, 0), (0, 0)], {"highway": "primary"})
    assert m.features().roads == ()


def test_m9_multi_storey_parking_is_marked() -> None:
    m = Map()
    m.way(square(0, 0, 10), {"amenity": "parking", "parking": "multi-storey"})
    assert m.features().areas[0].parking == "multi-storey"


def test_m8_building_and_part_on_one_way_is_one_solid() -> None:
    m = Map()
    m.way(square(0, 0, 10), {"building": "yes", "building:part": "yes"})
    assert len(m.features().buildings) == 1


def test_s1_the_positions_of_features_are_limited() -> None:
    assert limits.MAX_FEATURE_POSITIONS <= 2_000_000


def test_hand_computed_tree() -> None:
    # WGS84 at 52 N: the meridian's radius of curvature a(1-e^2)/(1-e^2 sin^2)^1.5 is
    # 6 375 162 m and the parallel's radius N cos(lat) is 3 934 958 m, so 0.001 degrees is
    # 111.267 m north and 68.678 m east.
    data = (
        b'<osm version="0.6"><node id="1" lat="52.001" lon="5.001">'
        b'<tag k="natural" v="tree"/></node></osm>'
    )
    (tree,) = features_from_extract(parse_osm(data), LocalFrame(52.0, 5.0)).trees
    assert tree.position == pytest.approx((68.678, 111.267), abs=0.01, rel=0)


@pytest.mark.parametrize(
    ("tags", "where", "category", "value"),
    [
        *[({"natural": v}, "areas", "wood", v) for v in ("wood", "scrub", "heath")],
        *[({"landuse": v}, "areas", "grass", v) for v in ("grass", "meadow", "village_green")],
        ({"natural": "grassland"}, "areas", "grass", "grassland"),
        ({"landuse": "forest"}, "areas", "wood", "forest"),
        *[({"leisure": v}, "areas", "leisure", v) for v in ("park", "garden", "pitch")],
        ({"leisure": "playground"}, "areas", "leisure", "playground"),
        ({"landcover": "trees"}, "areas", "wood", "trees"),
        ({"landcover": "bare"}, "areas", "land_use", "bare"),
        *[({"landuse": v}, "water_areas", "", v) for v in ("reservoir", "basin")],
        *[({"waterway": v}, "water_areas", "", v) for v in ("riverbank", "dock")],
        *[({"waterway": v}, "water_lines", "", v) for v in ("river", "stream", "canal")],
        *[({"waterway": v}, "water_lines", "", v) for v in ("ditch", "drain")],
        *[({"barrier": v}, "barriers", "wall", v) for v in ("wall", "retaining_wall")],
        ({"barrier": "city_wall"}, "barriers", "wall", "city_wall"),
        ({"barrier": "fence"}, "barriers", "fence", "fence"),
        ({"barrier": "hedge"}, "barriers", "hedge", "hedge"),
        *[
            ({"highway": v}, "unused", "", v)
            for v in (
                "proposed",
                "planned",
                "construction",
                "razed",
                "demolished",
                "dismantled",
                "abandoned",
                "disused",
            )
        ],
    ],
)
def test_every_value_of_the_tag_tables(
    tags: dict[str, str], where: str, category: str, value: str
) -> None:
    m = Map()
    m.way(square(0, 0, 10), tags)
    found = m.features()
    if where == "unused":
        assert (found.roads, found.areas) == ((), ())
        assert [u.tag for u in found.unused] == [f"highway={value}"]
        return
    (thing,) = getattr(found, where)
    assert thing.value == value
    if where == "areas":
        assert thing.category == category
    if where == "barriers":
        assert thing.kind == category


def test_levels_roof_shape_layers_and_where_it_came_from() -> None:
    m = Map()
    m.way(square(0, 0, 10), {"building": "yes", "building:min_level": "2", "layer": "-12"})
    data = (
        '<osm version="0.6"><meta osm_base="2024-01-02T03:04:05Z"/>' + "".join(m.parts) + "</osm>"
    )
    found = features_from_extract(parse_osm(data.encode()), FRAME)
    (building,) = found.buildings
    assert (building.min_level, building.roof_shape, building.source.layer) == (2.0, None, -12)
    assert found.timestamp is not None
    assert found.timestamp.isoformat() == "2024-01-02T03:04:05+00:00"
    assert found.licence_url == "https://opendatacommons.org/licenses/odbl/1-0/"


def test_an_inner_way_with_the_same_tags_is_drawn_in_its_hole() -> None:
    m = Map()
    outer = m.way(square(0, 0, 100), {})
    inner = m.way(square(20, 20, 30), GRASS)
    m.relation([(outer, "outer"), (inner, "inner")], GRASS)
    found = m.features()
    relation, way = sorted(found.areas, key=lambda a: a.source.kind)
    assert (relation.source.kind, way.source.kind) == ("relation", "way")
    assert area_m2(relation.polygons) == pytest.approx(9100, abs=2)
    assert area_m2(way.polygons) == pytest.approx(900, abs=2)


def test_a_member_way_with_a_missing_node_leaves_the_relation_out() -> None:
    m = Map()
    a, b, c = (m.node(p) for p in [(0, 0), (10, 0), (10, 10)])
    body = "".join(f'<nd ref="{r}"/>' for r in (a, b, c, 999, a))
    m.parts.append(f'<way id="7">{body}</way>')
    relation = m.relation([(7, "outer")], GRASS)
    found = m.features()
    assert found.areas == ()
    assert [(s.id, s.missing) for s in found.skipped] == [(relation, 1)]


def test_an_island_in_a_hole_of_an_island_takes_the_nearest_ring_as_parent() -> None:
    m = Map()
    sides = [(0, 100), (10, 80), (20, 60), (30, 40)]
    ways = [m.way(square(x, x, side), {}) for x, side in sides]
    m.relation([(w, "") for w in ways], GRASS)
    polygons = m.features().areas[0].polygons
    island, lake = sorted(polygons, key=lambda p: p.area_m2)
    assert (len(island.holes), len(lake.holes)) == (1, 1)
    assert island.area_m2 == pytest.approx(2000, abs=2)
    assert lake.area_m2 == pytest.approx(3600, abs=2)


def test_the_work_of_nesting_is_charged(monkeypatch: pytest.MonkeyPatch) -> None:
    m = Map()
    ways = [m.way(square(0, 3 * i, 2), {}) for i in range(60)]  # a column: all boxes overlap in x
    m.relation([(w, "") for w in ways], GRASS)
    monkeypatch.setattr(limits, "MAX_SEGMENT_TESTS", 100_000)
    assert m.features().skipped == ()
    monkeypatch.setattr(limits, "MAX_SEGMENT_TESTS", 1_000)
    with pytest.raises(OsmLimitError, match="MAX_SEGMENT_TESTS"):
        m.features()


def test_m6_lengths_in_other_units() -> None:
    assert parse_length_m("1.5 km") == 1500.0
    assert parse_length_m("10 yd") == pytest.approx(9.144, rel=1e-12, abs=0)
    assert parse_length_m("1 nmi") == 1852.0
    assert parse_length_m("0", allow_zero=True) == 0.0


@pytest.mark.parametrize("seed", range(150))
def test_grids_of_cells_match_their_areas_and_points(seed: int) -> None:
    """Cells of a grid, some with holes and islands, outlines cut, reversed and shuffled.
    Cells that touch at corners make rings that meet there; a shared side is cancelled."""
    rng = np.random.default_rng(np.random.SeedSequence([2105, seed]))
    size, n = 20.0, int(rng.integers(2, 6))
    cells = [(i, j) for i in range(n) for j in range(n) if rng.random() < 0.55] or [(0, 0)]
    outlines: list[list[XY]] = []
    expected = 0.0
    holed: set[tuple[int, int]] = set()
    islands: set[tuple[int, int]] = set()
    for i, j in cells:
        x, y = i * size, j * size
        outlines.append(square(x, y, size))
        expected += size**2
        if rng.random() < 0.4:
            holed.add((i, j))
            outlines.append(square(x + 4, y + 4, 12))
            expected -= 12**2
            if rng.random() < 0.5:
                islands.add((i, j))
                outlines.append(square(x + 8, y + 8, 4))
                expected += 4**2
    m = Map()
    members = []
    for outline in outlines:
        ring = outline[:-1]
        cuts = sorted(rng.choice(4, size=int(rng.integers(1, 4)), replace=False).tolist())
        for start, stop in zip(cuts, [*cuts[1:], cuts[0] + 4], strict=True):
            piece = [ring[k % 4] for k in range(start, stop + 1)]
            members.append(m.way(piece[::-1] if rng.random() < 0.5 else piece, {}))
    m.relation([(members[k], "") for k in rng.permutation(len(members))], GRASS)
    found = m.features()
    assert found.skipped == ()
    polygons = found.areas[0].polygons
    # corners move at most 1 cm by the 7 decimals
    assert area_m2(polygons) == pytest.approx(expected, abs=0.01 * 80 * len(outlines), rel=0)

    def covered(point: XY) -> bool:
        i, j = int(point[0] // size), int(point[1] // size)
        if (i, j) not in cells:
            return False
        dx, dy = point[0] - i * size, point[1] - j * size
        if (i, j) in holed and 4 < dx < 16 and 4 < dy < 16:
            return (i, j) in islands and 8 < dx < 12 and 8 < dy < 12
        return True

    for i in range(n):
        for j in range(n):
            for dx, dy in [(1.5, 1.7), (6.0, 6.3), (10.0, 9.5), (17.0, 14.0)]:
                p = (i * size + dx, j * size + dy)
                inside = sum(
                    crossings(p, q.outer) % 2 == 1 and not any(crossings(p, h) % 2 for h in q.holes)
                    for q in polygons
                )
                assert inside == covered(p), p


@pytest.mark.parametrize("seed", range(200))
def test_any_set_of_triangles_of_a_lattice_is_outlined_right(seed: int) -> None:
    """Each triangle is a way of its own: shared sides cancel and what is left meets at
    vertices in every possible way, where the edges have to be paired by angle."""
    rng = np.random.default_rng(np.random.SeedSequence([2106, seed]))
    side, n = 10.0, int(rng.integers(2, 6))
    cut = rng.random((n, n)) < 0.5  # which diagonal
    triangles: list[list[XY]] = []
    for i in range(n):
        for j in range(n):
            x, y = i * side, j * side
            a, b, c, d = (x, y), (x + side, y), (x + side, y + side), (x, y + side)
            triangles += [[a, b, c], [a, c, d]] if cut[i, j] else [[a, b, d], [b, c, d]]
    chosen = [t for t in triangles if rng.random() < 0.5] or triangles[:1]
    m = Map()
    ways = [m.way([*t, t[0]], {}) for t in chosen]
    m.relation([(ways[k], "") for k in rng.permutation(len(ways))], GRASS)
    found = m.features()
    assert found.skipped == ()
    polygons = found.areas[0].polygons
    perimeter = 3 * side * 1.42 * len(chosen)
    assert area_m2(polygons) == pytest.approx(len(chosen) * side**2 / 2, abs=0.01 * perimeter)
    for t in triangles:
        centre = (sum(p[0] for p in t) / 3, sum(p[1] for p in t) / 3)
        inside = sum(
            crossings(centre, q.outer) % 2 == 1
            and not any(crossings(centre, h) % 2 for h in q.holes)
            for q in polygons
        )
        assert inside == (t in chosen), centre


def test_comparing_rings_is_charged_to_the_budget() -> None:
    def ring(x: float, y: float, side: float) -> tuple[list[XY], set[str]]:
        return square(x, y, side)[:-1], set()

    column = [ring(0, 3 * i, 2) for i in range(60)]  # boxes that all overlap in x
    budget = WorkBudget(10**9)
    _nest(column, budget)
    assert 10**9 - budget.pairs >= 60 * 59 // 2
    nested = [ring(i, i, 100 - 2 * i) for i in range(20)]  # each inside all before it
    budget = WorkBudget(10**9)
    _nest(nested, budget)
    assert 10**9 - budget.pairs >= 4 * 20 * 19 // 2 + 20 * 19 // 2


def test_the_edges_of_all_areas_are_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    m = Map()
    way = m.way(square(0, 0, 10), {})
    for _ in range(5):
        m.relation([(way, "outer")], GRASS)
    monkeypatch.setattr(limits, "MAX_AREA_EDGES", 25)  # 5 nodes each time
    assert len(m.features().areas) == 5
    monkeypatch.setattr(limits, "MAX_AREA_EDGES", 24)
    with pytest.raises(OsmLimitError, match="MAX_AREA_EDGES"):
        m.features()
