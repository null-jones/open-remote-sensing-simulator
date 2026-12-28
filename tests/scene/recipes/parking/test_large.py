"""WP-2.11l: a car park made to a ground size (the 'large' layout)."""

import itertools
import math

import pytest
from tests.scene.recipes.helpers import spec_of
from tests.scene.recipes.parking.checks import check, on_paving
from tests.scene.recipes.parking.geometry import box, inside, shared_area

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes import car_park
from orss.scene.recipes.parking.large import make_large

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
    for seed in range(4 if width * depth > 20_000 else 25):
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


def _vehicles(document: dict) -> list[list[tuple[float, float]]]:  # type: ignore[type-arg]
    out = []
    for entry in document["objects"].values():
        if entry["semantic_class"] not in ("vehicle", "truck"):
            continue
        x, y, _ = entry["transform"]["translation_m"]
        turn = math.radians(entry["transform"]["rotation_deg"][2])
        length, width, _ = entry["geometry"]["size_m"]
        dx, dy = math.cos(turn) * length / 2, math.sin(turn) * length / 2
        out.append(box((x - dx, y - dy), (x + dx, y + dy), width))
    return out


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
