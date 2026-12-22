"""WP-1.13k: what a site is made of, over many seeds: sizes, variety, and where the cars go."""

import math
from typing import Any

import numpy as np
import pytest
from tests.scene.recipes.parking.geometry import Point, along, box, inside, shared_area

from orss.scene.recipes import CarParkParams
from orss.scene.recipes._common import Materials
from orss.scene.recipes.parking import place_cars
from orss.scene.recipes.parking.build import make_site
from orss.scene.recipes.parking.site import DIMS, Site
from orss.scene.recipes.parking.types import TYPES

SEEDS = range(40)


def test_wp113k_the_sizes_of_the_three_standards() -> None:
    """The numbers and their sources are in ``parking/site.py``; written out here so that a
    changed digit is seen."""
    found = {
        name: (
            d.bay_width_m, d.bay_depth_m, d.two_way_m, dict(d.one_way_m), d.parallel_m,
            d.accessible_width_m, d.hatch_m, d.keeps_left,
        )
        for name, d in DIMS.items()
    }  # fmt: skip
    assert found == {
        "uk": (2.4, 4.8, 6.0, {45: 3.6, 60: 4.2, 90: 6.0}, (6.0, 2.0), 2.8, 1.2, True),
        "nl": (2.5, 5.13, 6.0, {45: 4.0, 60: 4.0, 90: 6.0}, (6.0, 2.0), 3.5, 0.0, False),
        "us": (2.74, 5.49, 7.3, {45: 3.96, 60: 5.49, 90: 7.32}, (6.7, 2.44), 2.74, 1.52, False),
    }  # fmt: skip


def _sites(layout: str, bays: int, standard: str = "uk") -> list[Site]:
    return [make_site(layout, bays, standard, seed) for seed in SEEDS]


@pytest.mark.parametrize("layout", list(TYPES))
def test_wp113k_shapes_headings_and_bay_sizes_vary_with_the_seed(layout: str) -> None:
    sites = _sites(layout, min(40, TYPES[layout].most))
    widths = {round(b.width_m, 2) for s in sites for b in s.bays if b.kind == "car"}
    assert len(widths) > 5 or layout == "roadside"
    turns = [along(s.roads[0].a, s.roads[0].b) for s in sites]
    quarters = {(t[0] > 0, t[1] > 0) for t in turns}
    assert len(quarters) == 4  # the lot is turned every way
    shapes = []
    for s in sites:
        t = along(s.roads[0].a, s.roads[0].b)
        u = [p[0] * t[0] + p[1] * t[1] for p in s.outline]
        v = [p[1] * t[0] - p[0] * t[1] for p in s.outline]
        shapes.append((max(u) - min(u)) / (max(v) - min(v)))
    assert np.std(shapes) > 0.08


def test_wp113k_a_heading_turns_the_whole_site() -> None:
    first, turned = (make_site("blocks", 40, "uk", 3, h) for h in (0.0, 90.0))
    for a, b in zip(first.bays, turned.bays, strict=True):
        assert b.axis_deg == pytest.approx((a.axis_deg + 90.0) % 360.0, abs=0.01)
    t, u = (along(s.roads[0].a, s.roads[0].b) for s in (first, turned))
    assert u[0] == pytest.approx(-t[1], abs=0.01)
    assert u[1] == pytest.approx(t[0], abs=0.01)


def test_wp113k_half_the_sites_are_mirrored() -> None:
    """The handedness of an L: which side of its spine the building stands, seen from the way
    in. Turning keeps it, mirroring does not."""
    sides = []
    for seed in SEEDS:
        s = make_site("l_shape", 50, "uk", seed)
        way = s.roads[0]
        start = min((way.a, way.b), key=lambda p: math.dist(p, (0.0, 0.0)))
        out = along(start, way.b if start == way.a else way.a)
        at = np.mean(np.array(s.buildings[0]), axis=0) - start
        sides.append(out[0] * at[1] - out[1] * at[0] > 0)
    assert 8 <= sum(sides) <= 32  # binomial(40, 0.5): 5 standard errors are 16 either way


@pytest.mark.parametrize("layout", ["blocks", "angled", "ring", "l_shape", "strip"])
def test_wp113k_buildings_stand_clear_of_the_lot(layout: str) -> None:
    for s in _sites(layout, 40):
        for building in s.buildings:
            gap = min(
                math.dist(p, _nearest(p, s.outline)) for p in building
            )  # fmt: skip
            assert gap > 1.5
            assert not any(inside(s.outline, p) for p in building)


def _nearest(p: Point, outline: tuple[Point, ...]) -> Point:
    found = []
    for a, b in zip(outline, (*outline[1:], outline[0]), strict=True):
        t = along(a, b)
        s = min(max((p[0] - a[0]) * t[0] + (p[1] - a[1]) * t[1], 0.0), math.dist(a, b))
        found.append((a[0] + t[0] * s, a[1] + t[1] * s))
    return min(found, key=lambda q: math.dist(p, q))


def test_wp113k_accessible_bays_are_near_the_door_with_shared_strips() -> None:
    accessible, others, strips = [], [], 0
    wanted = 0
    for s in _sites("blocks", 100):
        near = [math.dist(b.centre, s.door) for b in s.bays if b.kind == "accessible"]
        accessible.append(np.median(near))
        others.append(np.median([math.dist(b.centre, s.door) for b in s.bays]))
        wanted += len(near) // 2
        strips += sum(
            any(
                shared_area(box_of(b.polygon, 0.15), h) > 0.01
                for b in s.bays
                if b.kind == "accessible"
            )
            for h in s.hatches
        )
    assert np.mean(accessible) < 0.7 * np.mean(others)
    assert strips >= 0.8 * wanted


def box_of(polygon: tuple[Point, ...], grown: float) -> list[Point]:
    """``polygon`` with its corners pushed ``grown`` metres further from the middle."""
    x, y = np.mean(np.array(polygon), axis=0)
    out = []
    for p in polygon:
        f = grown / math.dist(p, (x, y))
        out.append((p[0] + (p[0] - x) * f, p[1] + (p[1] - y) * f))
    return out


def test_wp113k_surplus_bays_are_planted_away_from_the_door() -> None:
    planted, bays = [], []
    for s in _sites("blocks", 60):
        for island in s.islands:
            sides = sorted(
                math.dist(a, b) for a, b in zip(island.polygon, island.polygon[1:], strict=False)
            )
            if island.planting == "grass" and len(sides) == 3 and 2.1 < sides[0] < 2.7:
                planted.append(math.dist(np.mean(np.array(island.polygon), axis=0), s.door))
        bays += [math.dist(b.centre, s.door) for b in s.bays]
    assert len(planted) > 10
    assert np.mean(planted) > np.mean(bays)


# --------------------------------------------------------------------------- the cars


def _parked(site: Site, **options: Any) -> list[dict[str, Any]]:
    use = Materials(CarParkParams(bays=4))
    parked = place_cars(site, use, None, seed=5, **options)
    return [entry for _, entry in parked.objects]


def _car(entry: dict[str, Any]) -> tuple[Point, Point, list[Point]]:
    """``(middle, way it heads, footprint)``."""
    x, y, _ = entry["transform"]["translation_m"]
    turn = math.radians(entry["transform"]["rotation_deg"][2])
    ahead = (math.cos(turn), math.sin(turn))
    length, width, _ = entry["geometry"]["size_m"]
    a = (x - ahead[0] * length / 2, y - ahead[1] * length / 2)
    b = (x + ahead[0] * length / 2, y + ahead[1] * length / 2)
    return (x, y), ahead, box(a, b, width)


@pytest.mark.parametrize("layout", ["roadside", "angled", "strip", "blocks"])
def test_wp113k_cars_keep_to_the_traffic_and_off_each_other(layout: str) -> None:
    for seed in SEEDS:
        s = make_site(layout, 30, ("uk", "nl", "us")[seed % 3], seed)
        cars = [_car(e) for e in _parked(s, occupancy=1.0)]
        for (i, (_, _, a)), (j, (_, _, b)) in __import__("itertools").combinations(
            enumerate(cars), 2
        ):
            assert shared_area(a, b) < 0.02, (seed, i, j)
        for (middle, ahead, shape), bay in zip(cars, s.bays, strict=True):
            for island in s.islands:
                assert shared_area(shape, island.polygon) < 0.05, (seed, "on an island")
            aisle = s.aisles[bay.aisle]
            t = along(aisle.a, aisle.b)
            lean = ahead[0] * t[0] + ahead[1] * t[1]
            if aisle.one_way and bay.kind != "parallel":
                assert lean > 0.2, seed
            if bay.kind == "parallel":
                left = t[0] * (middle[1] - aisle.a[1]) - t[1] * (middle[0] - aisle.a[0]) > 0
                if aisle.one_way:
                    assert lean > 0.9, seed
                else:  # with the traffic of its side of the road
                    assert (lean > 0) == (left == DIMS[s.standard].keeps_left), seed


def test_wp113k_the_cars_look_like_a_car_park() -> None:
    paints, occupied, everywhere, engines, dirty = set(), [], [], [], 0
    for seed in SEEDS:
        s = make_site("blocks", 60, "uk", seed)
        cars = _parked(s, occupancy=0.3, condition=0.7, car_dirt=0.3)
        paints |= {c["slots"]["body"] if "slots" in c else c["material"] for c in cars}
        dirty += sum("dirt" in c for c in cars)
        occupied.append(np.mean([math.dist(_car(c)[0], s.door) for c in cars]))
        everywhere.append(np.mean([math.dist(b.centre, s.door) for b in s.bays]))
        # every bay used and stained: most engines, and so stains, are under the noses
        use = Materials(CarParkParams(bays=4))
        full = place_cars(s, use, None, seed=seed, occupancy=1.0, oil_bay_share=1.0)
        for stain, (_, entry) in zip(full.stains, full.objects, strict=True):
            middle, ahead, _ = _car(entry)
            engines.append(
                (stain[0] - middle[0]) * ahead[0] + (stain[1] - middle[1]) * ahead[1] > 0
            )
    assert len(paints) >= 4
    assert dirty > 0
    assert np.mean(occupied) < 0.97 * np.mean(everywhere)
    assert np.mean(engines) > 0.75
