"""WP-1.13k: every layout as a scene document, over many seeds.

What is measured here is measured on the document, with the tests' own geometry: kerbs, poles,
paint, roofs and cars against the roads, the bays and the doors of the site the document was
written from.
"""

import math
from typing import Any

import numpy as np
import pytest
from tests.scene.recipes.parking.checks import drawn_kerbs
from tests.scene.recipes.parking.geometry import Point, along, box, inside, shared_area

from orss.scene.recipes.parking.build import make_site
from orss.scene.recipes.parking.site import Aisle, Site
from orss.scene.recipes.parking.types import TYPES
from orss.services.recipes import recipe_document

STANDARDS = ("uk", "nl", "us")


def _case(layout: str, seed: int) -> tuple[dict[str, Any], Site, list[str], int]:
    kind = TYPES[layout]
    rng = np.random.default_rng(np.random.SeedSequence([1131, seed]))
    bays = round(math.exp(rng.uniform(math.log(kind.least), math.log(min(kind.most, 90)))))
    standard = STANDARDS[seed % 3]
    made = recipe_document(
        "car_park", {"layout": layout, "bays": bays, "seed": seed, "standard": standard}
    )
    errors = [f"{i.path}: {i.message}" for i in made.issues if i.severity == "error"]
    return made.document, make_site(layout, bays, standard, seed), errors, bays


def _ways(site: Site) -> list[Aisle]:
    return [*site.roads, *([site.street] if site.street else [])]


def _footprint(entry: dict[str, Any]) -> list[Point]:
    """The top view of a box object."""
    x, y, _ = entry["transform"]["translation_m"]
    length, width, _ = entry["geometry"]["size_m"]
    turn = math.radians(entry["transform"].get("rotation_deg", [0, 0, 0])[2])
    u = (math.cos(turn) * length / 2, math.sin(turn) * length / 2)
    return box((x - u[0], y - u[1]), (x + u[0], y + u[1]), width)


def _off(p: Point, way: Aisle) -> float:
    """From a point to the middle line of a way."""
    t = along(way.a, way.b)
    s = (p[0] - way.a[0]) * t[0] + (p[1] - way.a[1]) * t[1]
    s = min(max(s, 0.0), math.dist(way.a, way.b))
    return math.dist(p, (way.a[0] + t[0] * s, way.a[1] + t[1] * s))


def _layer(document: dict[str, Any], name: str) -> list[dict[str, Any]]:
    layers = document["materials"]["pavement"]["layers"]
    return [layer for layer in layers if layer["name"] == name or layer["name"] == f"{name}_2"]


def _problems(document: dict[str, Any], site: Site, bays: int) -> list[str]:
    problems = []
    objects = document["objects"]
    ways = _ways(site)
    roads = [box(w.a, w.b, w.width_m - 0.05) for w in ways]
    x0, y0, x1, y1 = site.extent
    for name, entry in objects.items():
        label = entry["semantic_class"]
        at = entry["transform"]["translation_m"]
        if name.startswith("kerb_"):
            shape = _footprint(entry)
            if any(shared_area(shape, road) > 0.06 for road in roads):
                problems.append(f"{name} crosses a road")
            if not all(x0 - 0.3 <= x <= x1 + 0.3 and y0 - 0.3 <= y <= y1 + 0.3 for x, y in shape):
                problems.append(f"{name} leaves the scene")
        if label == "pole":
            here = (at[0], at[1])
            if any(_off(here, w) < w.width_m / 2 + 0.2 for w in ways):
                problems.append(f"{name} stands in a road")
            if inside(site.outline, here):
                problems.append(f"{name} stands on the lot")
        if label == "tree":
            reach = entry["geometry"].get("radius_m", 0.0)
            here = (at[0], at[1])
            square = [(here[0] + i * reach, here[1] + j * reach) for i, j in
                      ((-0.7, -0.7), (0.7, -0.7), (0.7, 0.7), (-0.7, 0.7))]  # fmt: skip
            if reach and any(shared_area(square, b) > 0.05 for b in site.buildings):
                problems.append(f"{name} grows through a building")
        if label == "building" and name.startswith("building_") and "h" not in name:
            walls = entry["geometry"]["size_m"]
            # a parapet is 0.3 m thick, and along a long roof is larger than 40 m2 in plan
            if min(walls[0], walls[1]) > 0.35 and walls[0] * walls[1] > 40 and walls[2] < 2.5:
                problems.append(f"{name} is {walls[2]} m high")
    for plot in site.buildings:
        if any(shared_area(plot, road) > 0.1 for road in roads):
            problems.append("a building stands in a road")

    lines = sum(len(layer["strokes"]) for layer in _layer(document, "bay_lines"))
    if lines < bays:
        problems.append(f"{lines} bay lines for {bays} bays")
    accessible = sum(b.kind == "accessible" for b in site.bays)
    symbols = sum(
        s["type"] == "arc"
        for layer in _layer(document, "accessible_marks")
        for s in layer["strokes"]
    )
    if symbols != 2 * accessible:
        problems.append(f"{symbols} arcs for {accessible} accessible bays")
    for layer in _layer(document, "aisle_marks"):
        for stroke in layer["strokes"]:
            if stroke["type"] == "arrow":
                turn = math.radians(stroke["rotation_deg"])
                tail = stroke["tail_m"]
                head = (tail[0] + 2.4 * math.cos(turn), tail[1] + 2.4 * math.sin(turn))
                middle = ((tail[0] + head[0]) / 2, (tail[1] + head[1]) / 2)
                lane = min(site.aisles, key=lambda a: _off(middle, a))
                t = along(lane.a, lane.b)
                if t[0] * math.cos(turn) + t[1] * math.sin(turn) < 0.99:
                    problems.append("an arrow points against the traffic")
            if stroke["type"] == "segment" and stroke["width_m"] == 0.3:  # a give-way line
                a, b = stroke["start_m"], stroke["end_m"]
                middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                if site.street is None or _off(middle, site.street) > site.street.width_m / 2 + 1:
                    problems.append("a give-way line where there is no street")

    kerbs = [_footprint(o) for n, o in objects.items() if n.startswith("kerbed_")]
    problems += drawn_kerbs(site, kerbs)
    (verge,) = _layer(document, "verge")
    paved = [f for m in verge["masks"] if m["type"] == "near_footprints" for f in m["footprints"]]
    for way in ways:
        middle = ((way.a[0] + way.b[0]) / 2, (way.a[1] + way.b[1]) / 2)
        if not any(_within(middle, f) for f in paved) and not inside(site.outline, middle):
            problems.append("grass grows on a road")
    if not _layer(document, "kerb_dirt") or not _layer(document, "dirt"):
        problems.append("a lot of middling condition is spotless")
    return problems


def _within(p: Point, footprint: dict[str, Any]) -> bool:
    (x, y), (length, width) = footprint["center_m"], footprint["size_m"]
    turn = math.radians(footprint["rotation_deg"])
    u, v = p[0] - x, p[1] - y
    return (
        abs(u * math.cos(turn) + v * math.sin(turn)) <= length / 2
        and abs(v * math.cos(turn) - u * math.sin(turn)) <= width / 2
    )


def _run(layout: str, seeds: range) -> list[str]:
    out = []
    for seed in seeds:
        document, site, errors, bays = _case(layout, seed)
        found = errors + _problems(document, site, bays)
        out += [f"seed {seed}, {bays} bays: {p}" for p in found[:3]]
    return out


@pytest.mark.parametrize("layout", list(TYPES))
def test_wp113k_documents_hold_together(layout: str) -> None:
    assert _run(layout, range(50)) == []


@pytest.mark.slow
@pytest.mark.parametrize("layout", list(TYPES))
def test_wp113k_documents_hold_together_over_many_seeds(layout: str) -> None:
    assert _run(layout, range(50, 500)) == []


@pytest.mark.parametrize("layout", ["l_shape", "angled"])
def test_wp113k_a_large_neglected_lot_is_still_a_valid_scene(layout: str) -> None:
    made = recipe_document(
        "car_park",
        {"layout": layout, "bays": 400, "seed": 1, "condition": 1.0, "standard": "us"},
    )
    assert [i.message for i in made.issues if i.severity == "error"] == []
