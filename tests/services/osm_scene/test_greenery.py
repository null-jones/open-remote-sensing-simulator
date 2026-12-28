"""WP-2.10p: greenery where the map says nothing, and closed woods.

Cover is counted from above on the built scene: scatter entries expanded, painted lawn by its
share of the mix. Without an asset library the plants are balls, whose cover is exact; the tests
marked ``external`` count the same on the library's meshes.
"""

import itertools
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.osm_scene import cover
from tests.services.osm_scene.test_builder import FRAME, Map, valid

from orss.osm import parse_osm
from orss.scene.recipes.assets import AssetLibrary
from orss.services.osm_scene import (
    BuilderOptions,
    BuiltScene,
    geometry,
    greenery,
    planting,
    scene_from_extract,
)
from orss.services.osm_scene.planting import door_points
from orss.services.osm_scene.unmapped import Raster
from orss.services.specs import serialization

SEEDS = (1, 2, 3, 4, 5)


def build(
    made: Map, half_m: float, seed: int = 1, root: Path | None = None, **options: Any
) -> BuiltScene:
    lat, lon = FRAME.from_local([-half_m, half_m], [-half_m, half_m])
    bbox = (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1]))
    library = None if root is None else AssetLibrary.open([root])
    chosen = BuilderOptions(**{"wear": 0.0, **options})
    return scene_from_extract(parse_osm(made.extract_xml()), bbox, seed, chosen, library)


def wood(**tags: str) -> Map:
    made = Map()
    made.box(-140, -140, 140, 140, **(tags or {"natural": "wood"}))
    return made


def covers(made: Map, half_m: float, root: Path | None = None, **options: Any) -> np.ndarray:
    """Cover from above of the middle of the box, one value a seed."""
    raster = Raster.over((-half_m + 6, -half_m + 6, half_m - 6, half_m - 6), 0.25)
    return np.array(
        [
            cover.crowns(build(made, half_m, seed, root, **options), raster, root).mean()
            for seed in SEEDS
        ]
    )


def z(values: np.ndarray, bound: float) -> float:
    """How many standard errors of the mean the values lie above ``bound``."""
    error = float(values.std(ddof=1)) / math.sqrt(len(values))
    return (float(values.mean()) - bound) / max(error, 1e-9)


@pytest.mark.parametrize("half_m", [25.0, 50.0, 100.0])
def test_a_closed_wood_is_closed_in_leaf_season(half_m: float) -> None:
    found = covers(wood(), half_m)
    assert z(found, 0.80) > 5, found
    assert found.mean() < 0.99, found  # gaps between crowns remain


def test_an_open_wood_and_scrub_have_their_own_cover() -> None:
    sparse = covers(wood(natural="wood", density="sparse"), 50.0)
    assert z(sparse, 0.15) > 5, sparse
    assert z(-sparse, -0.45) > 5, sparse
    scrub = covers(wood(natural="scrub"), 50.0)
    assert z(scrub, 0.45) > 5, scrub
    assert z(-scrub, -0.75) > 5, scrub


def test_a_deciduous_wood_is_bare_in_winter_and_a_conifer_wood_is_not() -> None:
    assert covers(wood(), 50.0, month=1).max() < 0.02
    assert covers(wood(natural="wood", leaf_type="needleleaved"), 50.0, month=1).min() > 0.8
    assert covers(wood(), 50.0, month=7).min() > 0.8
    objects = build(wood(), 50.0, month=1).document["objects"]
    assert {entry["geometry"]["type"] for entry in objects.values()} == {"cylinder"}


@pytest.mark.parametrize(
    ("month", "latitude", "bare"),
    [(1, 52.0, True), (7, 52.0, False), (1, -40.0, False), (7, -40.0, True), (1, 10.0, False),
     (None, 52.0, False)],
)  # fmt: skip
def test_leaf_season(month: int | None, latitude: float, bare: bool) -> None:
    assert greenery.leaf_off(month, latitude) is bare


def town(landuse: str = "residential") -> Map:
    """Streets with pavements and rows of houses, nothing green mapped."""
    made = Map()
    for y in (-70, -20, 30, 80):
        made.way([(-110, y), (110, y)], highway="residential", sidewalk="both")
    for x in (-60, 60):
        made.way([(x, -110), (x, 110)], highway="residential")
    for y in (-70, -20, 30, 80):
        for x0 in (-105, -50, -20, 10, 70):
            for k in range(3):
                x = x0 + k * 9
                made.box(x, y + 9, x + 8, y + 18, building="house")
                made.box(x, y - 18, x + 8, y - 9, building="house")
    made.box(-150, -150, 150, 150, landuse=landuse)
    return made


def share(built: BuiltScene, half_m: float, root: Path | None = None) -> float:
    """Vegetation seen from above of the whole box."""
    raster = Raster.over((-half_m, -half_m, half_m, half_m), 0.25)
    return float(cover.green(built, raster, root).mean())


@pytest.mark.parametrize("half_m", [50.0, 100.0])
def test_a_residential_town_is_as_green_as_published(half_m: float) -> None:
    zone = greenery.ZONES["open_low"]
    found = np.array([share(build(town(), half_m, seed), half_m) for seed in SEEDS])
    assert z(found, zone.low) > 5, found
    assert z(-found, -zone.high) > 5, found
    report = " ".join(build(town(), half_m).report)
    assert "open low-rise" in report
    assert "aimed at 45%" in report


def test_the_option_sets_the_share_or_switches_it_off() -> None:
    made = town()
    off = build(made, 100.0, greenery="off")
    assert "scatter" not in off.document
    assert not [n for n in off.document["objects"] if n.startswith(("street_", "front_"))]
    assert not [x for x in ground(off) if x["name"].startswith("door_path")]
    less, more = (share(build(made, 100.0, greenery=v), 100.0) for v in (0.2, 0.6))
    assert less < share(build(made, 100.0), 100.0) < more
    assert more - less > 0.2
    desert = share(build(made, 100.0, climate="desert"), 100.0)
    assert desert < less + 0.1


@pytest.mark.parametrize("value", [-0.1, 0.9, "lush"])
def test_a_share_out_of_range_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="greenery"):
        BuilderOptions(greenery=value)


@pytest.mark.parametrize(
    ("kind", "built", "height", "found"),
    [
        ("residential", 0.3, 6, "open_low"),
        ("residential", 0.1, 6, "sparse"),
        ("residential", 0.5, 6, "compact_low"),
        ("central", 0.5, 15, "compact_mid"),
        ("central", 0.3, 15, "open_mid"),
        ("industrial", 0.3, 8, "large_low"),
    ],
)
def test_the_zone_is_told_from_the_map(kind: str, built: float, height: float, found: str) -> None:
    assert greenery.zone_type(kind, built, height) == found


def test_industrial_ground_is_less_green_than_residential() -> None:
    made = Map()
    made.way([(-100, 0), (100, 0)], highway="residential")
    for x in (-60, 0, 40):
        made.box(x, 10, x + 30, 40, building="industrial")
    made.box(-120, -120, 120, 120, landuse="industrial")
    built = build(made, 100.0)
    assert "large low-rise" in " ".join(built.report)
    assert share(built, 100.0) < 0.25


def ground(built: BuiltScene) -> list[dict[str, Any]]:
    return list(built.document["materials"]["ground_surface"]["layers"])


@pytest.mark.parametrize("seed", SEEDS)
def test_nothing_invented_stands_on_a_road_in_a_house_or_before_a_door(seed: int) -> None:
    built = build(town(), 100.0, seed)
    valid(built)
    objects = built.document["objects"]
    houses = [o["geometry"] for n, o in objects.items() if n.startswith("building_")]
    doors = [g["outer_m"][edge] for g in houses for edge, _ in g.get("facade", {}).get("doors", [])]
    assert doors
    roads = [
        line
        for layer in ground(built)
        if layer["name"].startswith(("road_", "path_"))
        for mask in layer["masks"]
        for line in mask.get("lines", [])
    ]
    found = cover.expanded(built)
    stems = {
        n: o.transform.translation_m[:2]
        for n, o in found.items()
        if o.semantic_class in ("tree", "shrub") and o.geometry.type == "sphere"
    }
    for middle, (u, v) in door_points(objects):  # not before a door, nor on the path from it
        path = (middle[0] + 4.0 * u, middle[1] + 4.0 * v)
        for name, at in stems.items():
            assert geometry.distance_to_segment(at, middle, path) > 0.55, name
            assert not name.startswith("street_tree") or math.dist(at, middle) >= 2.9, name
        for name, entry in objects.items():
            if name.startswith("front_hedge"):
                ring = np.array(entry["geometry"]["outer_m"])
                assert math.dist(ring.mean(axis=0), middle) > 1.0, name
    assert any(n.startswith("street_tree") for n in stems)
    assert any(n.startswith("garden_plant_") for n in stems)
    for name, at in stems.items():
        for line in roads:
            for a, b in itertools.pairwise(line["points_m"]):
                assert geometry.distance_to_segment(at, a, b) > line["width_m"] / 2 - 0.02, name
        assert not any(geometry.inside(at, g["outer_m"]) for g in houses), name
    for entry in objects.values():  # hedges
        if entry["semantic_class"] != "shrub" or entry["geometry"]["type"] != "extruded_polygon":
            continue
        for x, y in entry["geometry"]["outer_m"]:
            assert not any(geometry.inside((x, y), g["outer_m"]) for g in houses)
    # labels: every copy has its own instance id and its class
    ids = [o.instance_id for n, o in found.items() if n.startswith("garden_plant_")]
    assert len(ids) == len(set(ids))


def test_a_mapped_tree_wins_over_the_invented_row() -> None:
    made = town()
    made.node(0.0, 33.3)
    xml = made.extract_xml().decode()
    start = xml.index(f'<node id="{made.node(0.0, 33.3)}" ')
    end = xml.index("/>", start)
    xml = xml[:end] + '><tag k="natural" v="tree"/></node>' + xml[end + 2 :]
    lat, lon = FRAME.from_local([-100, 100], [-100, 100])
    bbox = (float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1]))
    built = scene_from_extract(parse_osm(xml.encode()), bbox, 1, BuilderOptions(wear=0))
    objects = built.document["objects"]
    assert len([n for n in objects if n.startswith("tree_n")]) == 1
    for name, entry in objects.items():
        if name.startswith("street_tree"):
            assert math.dist(entry["transform"]["translation_m"][:2], (0, 33.3)) > 6.5


def test_the_same_seed_gives_the_same_greenery_and_another_seed_another() -> None:
    first, again, other = (build(town(), 100.0, seed) for seed in (7, 7, 8))
    assert first.document == again.document
    assert first.document["objects"] != other.document["objects"]
    assert cover.expanded(first).keys() == cover.expanded(again).keys()


def test_an_orchard_is_planted_in_rows() -> None:
    made = Map()
    made.box(-60, -60, 60, 60, landuse="orchard")
    built = build(made, 50.0)
    places = np.array(
        [
            entry["transform"]["translation_m"][:2]
            for name, entry in built.document["objects"].items()
            if name.startswith("orchard_")
        ]
    )
    # in rows: few northings, one spacing apart
    rows = np.unique(places[:, 1])
    assert len(rows) < 0.2 * len(places)
    assert np.diff(rows) == pytest.approx(np.diff(rows)[0], abs=0.01)
    raster = Raster.over((-44, -44, 44, 44), 0.25)
    assert cover.crowns(built, raster).mean() == pytest.approx(greenery.ORCHARD_COVER, abs=0.08)


def test_between_a_house_and_paving_is_garden_and_beside_a_shop_paving() -> None:
    made = Map()
    made.box(-30, -30, 0, 30, amenity="parking", surface="asphalt")
    made.box(8, -20, 20, 20, building="house")
    names = [x["name"] for x in ground(build(made, 60.0))]
    assert not [n for n in names if n.startswith("gap_")]
    shop = Map()
    shop.box(-30, -30, 0, 30, amenity="parking", surface="asphalt")
    shop.box(8, -20, 20, 20, building="retail")
    assert "gap_asphalt" in [x["name"] for x in ground(build(shop, 60.0))]


def test_the_cost_of_a_town_box_is_small() -> None:
    built = build(town(), 100.0)
    total = len(cover.expanded(built))
    assert total < 250_000
    assert len(built.document["objects"]) < 5_000


# --------------------------------------------------------------------------- the library

LIBRARY = os.environ.get("ORSS_ASSET_LIBRARY", "")


@pytest.mark.external
@pytest.mark.skipif(not LIBRARY, reason="ORSS_ASSET_LIBRARY is not set")
@pytest.mark.parametrize("half_m", [25.0, 50.0, 100.0])
def test_a_wood_of_library_trees_is_closed(half_m: float) -> None:
    found = covers(wood(), half_m, Path(LIBRARY))
    assert z(found, 0.80) > 5, found
    assert found.mean() < 0.99, found


@pytest.mark.external
@pytest.mark.skipif(not LIBRARY, reason="ORSS_ASSET_LIBRARY is not set")
def test_a_town_of_library_plants_is_as_green_as_published() -> None:
    zone = greenery.ZONES["open_low"]
    root = Path(LIBRARY)
    found = np.array([share(build(town(), 100.0, seed, root), 100.0, root) for seed in SEEDS])
    assert z(found, zone.low) > 5, found
    assert z(-found, -zone.high) > 5, found


# --------------------------------------------------------------------------- ground layers


def _dense_town() -> Map:
    """A town of many small woods of every sort, orchards, gardens and house rows that overlap."""
    made = town()
    sorts: list[dict[str, str]] = [
        {"natural": "wood"},
        {"natural": "wood", "leaf_type": "needleleaved"},
        {"natural": "wood", "leaf_type": "mixed"},
        {"natural": "scrub"},
        {"natural": "heath"},
        {"natural": "wood", "density": "open"},
        {"landuse": "forest"},
        {"landuse": "orchard"},
        {"leisure": "garden"},
        {"natural": "scrub", "leaf_type": "needleleaved"},
        {"leisure": "park"},
    ]
    for k in range(77):
        x, y = -105 + 19 * (k % 11), -100 + 29 * (k // 11)
        made.box(x, y, x + 24, y + 16, **sorts[(k + k // 11) % len(sorts)])
    return made


def test_greenery_adds_few_ground_layers_however_many_areas() -> None:
    # a scene holds 64 ground layers: planting must not take one a garden or wood
    made = _dense_town()
    plain = ground(build(made, 100.0, greenery="off"))
    green = ground(build(made, 100.0))
    assert len(green) <= len(plain) + 8, [x["name"] for x in green]
    woods = [x["name"] for x in green if x["name"].startswith(("wood_", "orchard"))]
    assert len(woods) <= 8, woods


def test_layers_are_saved_by_merging_paving_and_never_the_planting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orss.services.osm_scene import builder

    made = _dense_town()
    full = [x["name"] for x in ground(build(made, 100.0))]
    paving = [n for n in full if n.startswith(("road_", "pavements"))]
    monkeypatch.setattr(builder, "MAX_LAYERS", len(full) - 2)
    fewer = [x["name"] for x in ground(build(made, 100.0))]
    assert len(fewer) <= len(full) - 2
    planted = ("garden_ground", "door_paths", "leisure", "orchard", "wood_", "grass")
    assert [n for n in fewer if n.startswith(planted)] == [n for n in full if n.startswith(planted)]
    assert len([n for n in fewer if n.startswith(("road_", "pavements"))]) <= len(paving) - 2


def _values(value: object) -> int:
    """Values of a document as its limit counts them: scalars, lists and mappings."""
    if isinstance(value, dict):
        return 1 + sum(_values(v) for v in value.values())
    if isinstance(value, list | tuple):
        return 1 + sum(_values(v) for v in value)
    return 1


def test_a_document_that_is_too_large_gets_fewer_assumed_plants_and_not_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full = build(town(), 50)
    bare = build(town(), 50, greenery="off")
    planted = len(full.document["objects"]) - len(bare.document["objects"])
    values, without = _values(full.document), _values(bare.document)
    # room for about four fifths of what planting adds
    monkeypatch.setattr(serialization, "MAX_NODES", without + (values - without) * 4 // 5)
    built = build(town(), 50)
    kept = len(built.document["objects"]) - len(bare.document["objects"])
    assert 0.4 * planted < kept < 0.9 * planted
    assert any("left out" in line for line in built.given_up)


# ----------------------------------------------------------------- the review of WP-2.10p


def test_the_cover_and_sizes_are_the_stated_ones() -> None:
    assert greenery.WOOD_COVER == {"closed": 0.90, "open": 0.30, "scrub": 0.60, "heath": 0.20}
    assert greenery.ORCHARD_COVER == 0.40
    assert (planting._STREET_SHARE, planting._STREET_SCALE) == (0.5, (1.0, 1.4))
    assert (planting._GARDEN_TREE_SCALE, planting._WOOD_SCALE) == ((0.7, 1.1), (1.6, 2.4))
    assert planting._HEDGED == 0.35


def test_street_trees_keep_out_of_playgrounds_car_parks_and_buildings() -> None:
    made = Map()
    made.way([(-110, 0), (110, 0)], highway="residential", sidewalk="both")
    made.box(-90, 2.5, -40, 20, leisure="playground")
    made.box(-20, 2.5, 30, 20, amenity="parking", surface="asphalt")
    made.box(45, 3.0, 90, 12, building="yes")
    made.box(-150, -150, 150, 150, landuse="residential")
    built = build(made, 100.0, greenery=0.6, car_parks=False)
    trees = [
        e["transform"]["translation_m"][:2]
        for n, e in built.document["objects"].items()
        if n.startswith("street_tree")
    ]
    assert any(y > 0 for _, y in trees)
    assert any(y < 0 for _, y in trees)
    for x, y in trees:
        assert not (y > 2.5 and (-90 < x < -40 or -20 < x < 30))
        assert not (y > 1.0 and 43 < x < 92)


def test_no_greenery_plants_no_hedges_and_a_hedge_is_not_on_every_street() -> None:
    assert not [n for n in build(town(), 100.0, greenery=0.0).document["objects"]
                if n.startswith("front_hedge")]  # fmt: skip
    objects = build(town(), 100.0).document["objects"]
    sides = {n.rsplit("_", 1)[0] for n in objects if n.startswith("front_hedge")}
    assert 0 < len(sides) < 9  # about a third of the twelve sides of the six streets


def test_no_plant_stands_on_another_or_in_a_hedge() -> None:
    made = town()
    made.box(62, -18, 100, 28, natural="wood")
    objects = build(made, 100.0).document["objects"]
    stems = [
        e["transform"]["translation_m"][:2]
        for e in objects.values()
        if e["semantic_class"] in ("tree", "shrub") and "translation_m" in e.get("transform", {})
    ]
    assert len(stems) > 200
    raster = np.array(sorted(stems))
    for k, at in enumerate(raster):
        near = raster[k + 1 : k + 60]
        near = near[near[:, 0] - at[0] < 0.7]
        assert not len(near) or np.hypot(*(near - at).T).min() >= 0.69, at
    rings = [e["geometry"]["outer_m"] for n, e in objects.items() if n.startswith("front_hedge")]
    assert rings
    assert not any(geometry.inside(tuple(at), ring) for ring in rings for at in stems)


def test_planted_things_say_they_are_assumed_and_wood_trees_name_their_wood() -> None:
    made = town()
    made.box(62, -18, 100, 28, natural="wood")
    built = build(made, 100.0)
    records = built.document["provenance"]["objects"]
    for kind in ("street_tree", "garden_plant", "front_hedge"):
        found = [r for n, r in records.items() if n.startswith(kind)]
        assert found, kind
        assert all("planting" in r["assumed"] for r in found), kind
    wooded = [r for n, r in records.items() if n.startswith("wood_")]
    assert wooded
    assert all(r["elements"] for r in wooded)


def test_another_seed_places_the_garden_plants_elsewhere() -> None:
    def gardens(seed: int) -> set[tuple[float, float]]:
        objects = build(town(), 50.0, seed).document["objects"]
        return {
            tuple(e["transform"]["translation_m"][:2])
            for n, e in objects.items()
            if n.startswith("garden_plant")
        }

    assert len(gardens(1) & gardens(2)) < 0.05 * len(gardens(1))


def test_a_thinned_planting_keeps_whole_hedges_and_reports_what_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def pieces(built: BuiltScene) -> Counter[str]:
        return Counter(
            e["group"] for n, e in built.document["objects"].items() if n.startswith("front_hedge")
        )

    def built_share(built: BuiltScene) -> int:
        line = next(x for x in built.report if "aimed at" in x)
        return int(line.split("about ")[1].split("%")[0])

    full = build(town(), 100.0)
    bare = build(town(), 100.0, greenery="off")
    least = len(bare.document["objects"])
    total = least + (len(full.document["objects"]) - least) * 2 // 5
    monkeypatch.setattr(planting, "MAX_OBJECTS", total)
    thinned = build(town(), 100.0)
    assert len(thinned.document["objects"]) <= total
    assert any("left out" in x for x in thinned.given_up)
    assert built_share(thinned) < built_share(full)
    assert all(count == pieces(full)[group] for group, count in pieces(thinned).items())


def test_a_large_town_with_woods_keeps_as_many_trees_as_before_the_planting() -> None:
    """800 m, about one block in eleven a wood. The code before WP-2.10p placed 1 527 trees
    here; the planting of streets and gardens must not take the woods' room."""
    made = Map()
    ys, xs = range(-370, 400, 60), range(-360, 400, 120)
    for y in ys:
        made.way([(-410, y), (410, y)], highway="residential", sidewalk="both")
    for x in xs:
        made.way([(x, -410), (x, 410)], highway="residential")
    for i, y in enumerate(ys):
        for j, x0 in enumerate(range(-440, 400, 120)):
            block = (i * 7 + j * 3) % 11
            if block == 4:
                made.box(x0 + 90, y + 8, x0 + 180, y + 52, leisure="park")
            elif block == 7:
                made.box(x0 + 92, y + 8, x0 + 140, y + 52, natural="wood")
                made.box(x0 + 145, y + 10, x0 + 180, y + 50, landuse="grass")
            elif block == 9:
                made.box(x0 + 90, y + 8, x0 + 150, y + 45, amenity="parking", surface="asphalt")
            else:
                for k in range(9):
                    x = x0 + 88 + k * 9.5
                    if x > 400:
                        break
                    made.box(x, y + 8, x + 8, y + 17, building="house")
                    made.box(x, y + 43, x + 8, y + 52, building="house")
    made.box(-420, -420, 420, 420, landuse="residential")
    objects = build(made, 400.0, wear=0.3).document["objects"]
    assert sum(e["semantic_class"] == "tree" for e in objects.values()) >= 1527
    assert any(n.startswith("wood_") for n in objects)


@pytest.mark.parametrize(("month", "said"), [(None, False), (6, False), (12, True)])
def test_a_month_the_scenes_sun_cannot_occur_in_is_noted(month: int | None, said: bool) -> None:
    # the box is at about 52 deg N: the noon sun of December is some 75 deg from overhead
    built = build(wood(), 20.0, month=month)
    assert any("never that high" in line for line in built.report) is said
    assert built.document["sun"]["solar_zenith_deg"] == 40.0
