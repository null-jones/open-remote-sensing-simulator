"""WP-2.11l: a car park made to a ground size (the 'large' layout)."""

import itertools
import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from tests.scene.recipes.helpers import spec_of
from tests.scene.recipes.parking.checks import check, on_paving
from tests.scene.recipes.parking.geometry import box, inside, shared_area

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes import car_park
from orss.scene.recipes._common import Materials
from orss.scene.recipes._parking import CarParkParams
from orss.scene.recipes.parking import cars as cars_module
from orss.scene.recipes.parking import document as document_module
from orss.scene.recipes.parking.boxes import Box, inscribed
from orss.scene.recipes.parking.cars import driving_cars, place_cars
from orss.scene.recipes.parking.geometry import Polygon
from orss.scene.recipes.parking.large import make_large
from orss.scene.recipes.parking.site import Site

SIZES = [
    (32.0, 32.0, "uk"),
    (32.0, 90.0, "us"),
    (45.0, 40.0, "nl"),
    (70.0, 60.0, "us"),
    (120.0, 100.0, "uk"),
    (180.0, 190.0, "us"),
]
_TOUCH_M2 = 0.02


@pytest.mark.parametrize(("width", "depth", "standard"), SIZES)
def test_wp211l_c2_a_large_lot_keeps_the_rules_of_a_site(
    width: float, depth: float, standard: str
) -> None:
    area = width * depth  # a large lot takes a second to build and has more of everything
    for seed in range(3 if area > 20_000 else 8 if area > 5_000 else 25):
        site = make_large(width, depth, standard, seed)
        assert check(site, len(site.bays)) == [], seed
        solid = [*site.shelters, *site.walkways]
        for shape in solid:
            assert on_paving(site.outline, shape), seed
            for bay in site.bays:
                assert shared_area(shape, bay.polygon) < _TOUCH_M2, seed
            for aisle in (*site.aisles, *site.roads):
                assert shared_area(shape, box(aisle.a, aisle.b, aisle.width_m)) < _TOUCH_M2, seed
        for x, y in site.chargers:  # beyond the far end of a bay, on none
            assert not any(inside(b.polygon, (x, y)) for b in site.bays), seed
        for island, shelter in itertools.product(site.islands, site.shelters):
            assert shared_area(island.polygon, shelter) < _TOUCH_M2, seed


def test_wp211l_c2_the_bays_grow_with_the_ground() -> None:
    small, middle, large = (len(make_large(s, s, "us", 1).bays) for s in (40.0, 90.0, 180.0))
    assert small >= 12
    assert middle >= 3 * small
    assert large >= 3 * middle


def test_wp211l_c2_some_lots_have_walkways() -> None:
    assert any(make_large(150.0, 130.0, "us", s, heading_deg=0.0).walkways for s in range(8))


def test_wp211l_c2_sections_differ() -> None:
    """Not one pattern repeated: rows in more than one direction, more than one way in, and
    sections that differ in how full and how worn they are."""
    for seed in range(8):
        site = make_large(150.0, 130.0, "us", seed, heading_deg=0.0)
        directions = {round(b.axis_deg % 180.0) for b in site.bays}
        assert len(directions) >= 2, seed
        assert len(site.roads) >= 2, seed
        assert len({z.occupancy for z in site.zones}) == len(site.zones) >= 4
        assert site.shelters
        assert site.crossings


Points = list[tuple[float, float]]


def _ends(rectangle: tuple[tuple[float, float], ...], out_m: float) -> Points:
    """The middles of the first and third edges, ``out_m`` beyond them."""
    a, b, c, d = rectangle
    first = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    third = ((c[0] + d[0]) / 2, (c[1] + d[1]) / 2)
    long = math.dist(first, third)
    step = ((third[0] - first[0]) / long * out_m, (third[1] - first[1]) / long * out_m)
    return [(first[0] - step[0], first[1] - step[1]), (third[0] + step[0], third[1] + step[1])]


def _lots() -> list[Site]:
    return [
        make_large(w, d, standard, seed)
        for w, d, standard in SIZES
        for seed in range(3 if w * d > 20_000 else 12)
    ]


def test_wp211l_c2_every_crossing_joins_two_things_people_walk_on() -> None:
    crossings = 0
    for site in _lots():
        paved = [*site.walkways, *site.paths]
        for crossing in site.crossings:
            crossings += 1
            a, b, _, _ = crossing
            assert math.dist(a, b) == pytest.approx(3.0, abs=0.01)
            for end in _ends(crossing, 0.2):
                assert any(inside(q, end) for q in paved), end
    assert crossings > 50


def test_wp211l_c2_every_walkway_strip_begins_and_ends_somewhere() -> None:
    """At a crossing, at the store's or the street's footway, never loose in the lot."""
    strips = 0
    for site in _lots():
        for strip in site.walkways:
            strips += 1
            for end in _ends(strip, 0.2):
                assert any(inside(q, end) for q in (*site.crossings, *site.paths)), end
            for other in (*(b.polygon for b in site.bays), *(i.polygon for i in site.islands)):
                assert shared_area(strip, other) < _TOUCH_M2
    assert strips > 50


def test_wp211l_c2_no_island_stands_alone_in_open_paving() -> None:
    """A bay against its side, or a long strip by the edge of the lot or by a lane with rows
    near."""
    for site in _lots():
        bays = [b.polygon for b in site.bays]
        lanes = [box(a.a, a.b, a.width_m + 2.4) for a in site.aisles]
        edges = [box(p, q, 3.4) for p, q in itertools.pairwise((*site.outline, site.outline[0]))]
        for island in site.islands:
            place = inscribed(island.polygon)
            theta = math.radians(place.angle_deg)
            if _bay_beside(bays, place, theta, 0.9):
                continue
            assert place.length_m >= 8.9
            half = place.length_m / 2 + 0.6
            grown = box(
                (place.x - math.cos(theta) * half, place.y - math.sin(theta) * half),
                (place.x + math.cos(theta) * half, place.y + math.sin(theta) * half),
                place.width_m + 1.4,
            )
            assert any(shared_area(grown, q) > 0.0 for q in edges) or (
                any(shared_area(grown, q) > 0.0 for q in lanes)
                and _bay_beside(bays, place, theta, 8.2)
            ), island


def _bay_beside(bays: list[Polygon], place: Box, theta: float, within_m: float) -> bool:
    out = place.width_m / 2 + within_m
    across = (-math.sin(theta), math.cos(theta))
    probe = box(
        (place.x - across[0] * out, place.y - across[1] * out),
        (place.x + across[0] * out, place.y + across[1] * out),
        place.length_m * 0.6,
    )
    return any(shared_area(probe, q) > 0.0 for q in bays)


def _vehicles(document: dict, driving: bool = False) -> list[Points]:  # type: ignore[type-arg]
    return [
        _box_of(entry)
        for name, entry in document["objects"].items()
        if entry["semantic_class"] in ("vehicle", "truck")
        and name.startswith("driving_") == driving
    ]


@pytest.mark.parametrize(
    ("width", "depth", "standard", "seed"),
    [(34.0, 40.0, "uk", 2), (90.0, 85.0, "us", 5), (150.0, 140.0, "nl", 9)],
)
def test_wp211l_c2_the_document_has_its_cars_in_its_bays(
    width: float, depth: float, standard: str, seed: int
) -> None:
    document = car_park(
        layout="large", lot_width_m=width, lot_depth_m=depth, standard=standard, seed=seed
    )
    spec_of(document)
    site = make_large(width, depth, standard, seed)
    cars = _vehicles(document)
    assert len(cars) == round(0.7 * len(site.bays))
    assert f"of {len(site.bays)} bays" in document["metadata"]["description"]
    ids = [
        o["instance_id"]
        for o in document["objects"].values()
        if o["semantic_class"] in ("vehicle", "truck")
    ]
    assert len(set(ids)) == len(ids)
    others = {
        o["instance_id"]
        for o in document["objects"].values()
        if o["semantic_class"] not in ("vehicle", "truck")
    }
    assert not others & set(ids)
    # the few under way: in a lane, facing along it, on nothing, at most a few in a hundred
    moving = _vehicles(document, driving=True)
    assert len(moving) <= 0.04 * len(cars)
    headings = [
        o["transform"]["rotation_deg"][2]
        for name, o in document["objects"].items()
        if name.startswith("driving_")
    ]
    for shape, heading in zip(moving, headings, strict=True):
        middle = (sum(p[0] for p in shape) / 4, sum(p[1] for p in shape) / 4)
        lane = [a for a in site.aisles if inside(box(a.a, a.b, a.width_m), middle)]
        assert lane
        along = math.degrees(math.atan2(lane[0].b[1] - lane[0].a[1], lane[0].b[0] - lane[0].a[0]))
        assert abs((heading - along + 90.0) % 180.0 - 90.0) < 0.1
        assert on_paving(site.outline, shape)
        for other in (*cars, *site.crossings, *(i.polygon for i in site.islands)):
            assert shared_area(shape, other) < _TOUCH_M2
    near: dict[tuple[int, int], list[int]] = {}
    for n, car in enumerate(cars):
        x = sum(p[0] for p in car) / 4
        y = sum(p[1] for p in car) / 4
        # its middle in a bay (a careless one is at most 0.18 m over the line)
        assert any(
            math.dist((x, y), b.centre) < 3.0 and (inside(b.polygon, (x, y))) for b in site.bays
        ), n
        near.setdefault((int(x // 12), int(y // 12)), []).append(n)
    for (i, j), here in near.items():
        around = [
            m for di in (-1, 0, 1) for dj in (-1, 0, 1) for m in near.get((i + di, j + dj), [])
        ]
        for a in here:
            assert all(shared_area(cars[a], cars[b]) < _TOUCH_M2 for b in around if b != a)
    # no tree or bush trunk in a bay
    for entry in document["objects"].values():
        if entry["semantic_class"] in ("tree", "shrub") and "transform" in entry:
            x, y = entry["transform"]["translation_m"][:2]
            assert not any(
                math.dist((x, y), b.centre) < 3.0 and inside(b.polygon, (x, y)) for b in site.bays
            )


def test_wp211l_c3_the_largest_lot_keeps_under_the_limit_of_objects() -> None:
    document = car_park(
        layout="large", lot_width_m=260.0, lot_depth_m=260.0, occupancy=1.0, standard="uk", seed=1
    )
    spec_of(document)
    assert 1500 < len(document["objects"]) < 250_000
    assert len(document["materials"]) <= 1000


def test_wp211l_c5_the_same_seed_writes_the_same_lot() -> None:
    wanted = {"layout": "large", "lot_width_m": 80.0, "lot_depth_m": 75.0}
    assert car_park(**wanted, seed=3) == car_park(**wanted, seed=3)
    assert car_park(**wanted, seed=3) != car_park(**wanted, seed=4)


@pytest.mark.parametrize(
    ("values", "says"),
    [
        ({"layout": "large"}, "lot_width_m"),
        ({"layout": "large", "lot_width_m": 50.0}, "lot_depth_m"),
        ({"layout": "blocks", "lot_width_m": 50.0}, "only for the 'large'"),
        ({"layout": "large", "lot_width_m": 20.0, "lot_depth_m": 50.0}, "lot_width_m"),
    ],
)
def test_wp211l_the_lot_size_goes_with_the_large_layout(
    values: dict[str, object], says: str
) -> None:
    with pytest.raises(InvalidRecipeParameterError, match=says):
        car_park(**values)


def _emptiest_m(site: Site, cell_m: float = 0.5) -> float:
    """The radius of the largest circle about a point of the lot that no bay, island, walkway,
    footway or shelter reaches, to about ``cell_m``."""
    xs, ys = [p[0] for p in site.outline], [p[1] for p in site.outline]
    x0, y0 = min(xs), min(ys)
    size = (int((max(xs) - x0) / cell_m) + 1, int((max(ys) - y0) / cell_m) + 1)

    def pixels(polygon: tuple[tuple[float, float], ...]) -> Points:
        return [((x - x0) / cell_m, (y - y0) / cell_m) for x, y in polygon]

    bare = Image.new("1", size, 1)
    draw = ImageDraw.Draw(bare)
    for polygon in (
        *(b.polygon for b in site.bays),
        *(i.polygon for i in site.islands),
        *site.walkways,
        *site.paths,
        *site.shelters,
    ):
        draw.polygon(pixels(polygon), fill=0)
    lot = Image.new("1", size, 0)
    ImageDraw.Draw(lot).polygon(pixels(site.outline), fill=1)
    far = distance_transform_edt(np.asarray(bare))
    return float(far[np.asarray(lot)].max()) * cell_m


def _area_m2(polygon: tuple[tuple[float, float], ...]) -> float:
    pairs = itertools.pairwise((*polygon, polygon[0]))
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in pairs)) / 2


def test_wp211l_c2_a_large_lot_uses_its_area() -> None:
    """A lot holds about as many bays as a laid-out one: 310 to 330 square feet a car, aisles
    included (29 to 31 m2), by the University of Idaho NIATT lab manual, "Parking Stall Layout
    Considerations" (read as a search excerpt: the page was not served on 2026-12-28).
    The bounds are wider (median 25 to 40 m2, 95 % below 50 m2) for the
    loop, walkway and islands, and small lots. No point is far from a bay, island or footway:
    nearly every circle without any of them has a radius under 9.5 m (a lane of 7 m, the spare
    beside it and half a metre of raster), and none one over 11.5 m."""
    rng = np.random.default_rng(211)
    per_bay, empty = [], []
    for n in range(40):  # building a lot of 200 m takes a second
        width, depth = rng.uniform(32.0, 170.0, 2)
        site = make_large(float(width), float(depth), ("us", "uk", "nl")[n % 3], n)
        per_bay.append(_area_m2(site.outline) / len(site.bays))
        empty.append(_emptiest_m(site))
    assert 25.0 <= np.median(per_bay) <= 40.0
    assert np.percentile(per_bay, 95) < 50.0
    assert np.percentile(empty, 95) <= 9.5
    assert max(empty) <= 11.5


def test_wp211l_c2_angled_rows_are_whole_rows() -> None:
    leaning = 0
    for site in _lots():
        rows: dict[int, int] = {}
        for bay in site.bays:
            lane = site.aisles[bay.aisle]
            along = math.atan2(lane.b[1] - lane.a[1], lane.b[0] - lane.a[0])
            if abs(math.cos(math.radians(bay.axis_deg) - along)) > 0.2:
                rows[bay.run] = rows.get(bay.run, 0) + 1
        assert all(count >= 5 for count in rows.values()), rows
        leaning += len(rows)
    assert leaning > 10


def test_wp211l_c2_no_car_reaches_into_a_shelter_or_another_car(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With cars as long and wide as the largest vehicle models of the asset library that
    fit a bay (5.77 x 2.3 m), every one careless, over many lots."""
    large_types = tuple(replace(t, size=(5.77, 2.3, t.size[2])) for t in cars_module.CAR_TYPES)
    monkeypatch.setattr(cars_module, "CAR_TYPES", large_types)
    shelters = moving = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        width, depth = (float(v) for v in rng.uniform(60.0, 110.0, 2))
        standard = ("us", "uk")[seed % 2]
        site = make_large(width, depth, standard, seed)
        use = Materials(CarParkParams(layout="large", lot_width_m=width, lot_depth_m=depth))
        parked = place_cars(site, use, None, seed=seed, occupancy=1.0, careless_share=1.0)
        driving, _ = driving_cars(site, use, None, seed=seed, parked=parked.shapes)
        under_way = [_box_of(entry) for _, entry in driving]
        standing = [_box_of(entry) for _, entry in parked.objects]
        shelters += len(site.shelters)
        moving += len(under_way)
        for car, shelter in itertools.product(standing, site.shelters):
            assert shared_area(car, shelter) < _TOUCH_M2, seed
        lanes = [box(a.a, a.b, a.width_m) for a in site.aisles]
        for (_, entry), car in zip(driving, under_way, strict=True):
            middle = (sum(p[0] for p in car) / 4, sum(p[1] for p in car) / 4)
            (number,) = [n for n, q in enumerate(lanes) if inside(q, middle)]
            # in no other lane: not driving through a junction
            assert not any(
                shared_area(car, q) > _TOUCH_M2 for n, q in enumerate(lanes) if n != number
            ), seed
            lane = site.aisles[number]
            if not lane.one_way:  # on its own side of the road: left for uk, right for us
                turn = math.radians(entry["transform"]["rotation_deg"][2])
                left = (middle[0] - lane.a[0]) * -math.sin(turn) + (
                    middle[1] - lane.a[1]
                ) * math.cos(turn)
                assert (left > 0.0) == (standard == "uk"), seed
        for car, other in itertools.product(under_way, standing):
            if math.dist(car[0], other[0]) < 14.0:
                assert shared_area(car, other) < _TOUCH_M2, seed
    assert shelters > 100
    assert moving > 100


def _box_of(entry: dict) -> Points:  # type: ignore[type-arg]
    x, y, _ = entry["transform"]["translation_m"]
    turn = math.radians(entry["transform"]["rotation_deg"][2])
    length, width, _ = entry["geometry"]["size_m"]
    dx, dy = math.cos(turn) * length / 2, math.sin(turn) * length / 2
    return box((x - dx, y - dy), (x + dx, y + dy), width)


def test_wp211l_c2_lanes_are_no_wider_than_lanes() -> None:
    widths: dict[bool, list[float]] = {False: [], True: []}
    rng = np.random.default_rng(5)
    for seed in range(40):
        for standard in ("us", "uk", "nl"):
            width, depth = (float(v) for v in rng.uniform(32.0, 160.0, 2))
            site = make_large(width, depth, standard, seed)
            for lane in site.aisles:
                widths[lane.one_way].append(lane.width_m)
    assert 5.0 < max(widths[False]) <= 7.0
    assert 3.0 < max(widths[True]) <= 5.0


def test_wp211l_c1_a_large_lot_has_a_store_shelters_and_its_paint_and_paving() -> None:
    for seed, standard in ((3, "uk"), (4, "us")):
        site = make_large(130.0, 120.0, standard, seed)
        document = car_park(
            layout="large", lot_width_m=130.0, lot_depth_m=120.0, standard=standard, seed=seed
        )
        objects = document["objects"].items()
        assert site.buildings
        assert any(o["semantic_class"] == "building" for _, o in objects)
        assert site.shelters
        tops = [
            o["transform"]["translation_m"][2] + o["geometry"]["size_m"][2] / 2
            for name, o in objects
            if name.startswith("shelter_")
        ]
        assert max(tops) > 1.9  # a roof that people stand under
        assert any(name.startswith("driving_car_") for name, _ in objects)
        layers = {layer["name"]: layer for layer in document["materials"]["pavement"]["layers"]}
        assert site.walkways
        assert "walkways" in layers
        assert site.crossings
        assert len(layers["crossings"]["strokes"]) >= 3 * len(site.crossings)
        worn = {v["paint_left"] for k, v in layers.items() if k.startswith("bay_lines_")}
        assert len(worn) >= 2  # the sections' paint differs


def test_wp211l_c2_the_bays_inside_are_in_sections_and_few_are_surfaced_again() -> None:
    surfaces: list[str] = []
    bays: list[int] = []
    for site in _lots():
        assert all(-1 <= n < len(site.zones) for n in site.bay_zones)
        # rows along the lot's edge are in no section, the others are
        bays += site.bay_zones
        surfaces += [z.surface for z in site.zones]
    assert sum(n >= 0 for n in bays) > len(bays) / 2
    assert {"new", "old", "as the rest"} == set(surfaces)
    assert surfaces.count("as the rest") > len(surfaces) / 2


def test_wp211l_c1_the_cars_of_a_document_are_placed_by_how_full_each_section_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: list[list[float]] = []

    def placed(site: Site, *args: object, **kwargs: Any) -> object:
        given.append(list(kwargs["weights"]))
        return place_cars(site, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(document_module, "place_cars", placed)
    car_park(layout="large", lot_width_m=130.0, lot_depth_m=120.0, standard="us", seed=4)
    site = make_large(130.0, 120.0, "us", 4)
    drawn = [site.zones[n].occupancy if n >= 0 else 1.0 for n in site.bay_zones]
    assert given == [drawn]
    assert len(set(drawn)) >= 4
