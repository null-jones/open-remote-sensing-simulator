"""One mask for many areas and lines (ADR-0002 amendment 1)."""

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from orss.scene.layered import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surface_checks import MAX_EDGE_TESTS
from orss.scene.spec.surfaces import MAX_MASK_CORNERS
from orss.scene.surface import InsideAreas, InsidePolygon
from orss.services.specs.documents import check_data

Point = tuple[float, float]


def square(x: float, y: float, size: float) -> list[Point]:
    return [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]


def turned(ring: list[Point], number: int) -> list[Point]:
    """The same outline from another corner, every other time the other way round."""
    ring = ring[number % len(ring) :] + ring[: number % len(ring)]
    return ring[::-1] if number % 2 else ring


def owners(rings: list[list[Point]], points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return sum(InsideAreas([(ring, ())]).evaluate(points) for ring in rings)  # type: ignore[return-value]


@pytest.mark.parametrize("shear", [0.0, 0.3, 1.0 / 7.0])
def test_a_point_on_a_shared_edge_belongs_to_exactly_one_of_the_neighbours(shear: float) -> None:
    size, count = 1.7, 4
    corner = [
        [(i * size + shear * j * size, j * size + shear * i * size) for j in range(count + 1)]
        for i in range(count + 1)
    ]
    rings = [
        turned(
            [corner[i][j], corner[i + 1][j], corner[i + 1][j + 1], corner[i][j + 1]], i * count + j
        )
        for i in range(count)
        for j in range(count)
    ]
    # Every corner, and points computed along every inner edge, in both of its directions.
    on = [corner[i][j] for i in range(1, count) for j in range(1, count)]
    for i in range(count + 1):
        for j in range(count + 1):
            for di, dj in ((1, 0), (0, 1)):
                if i + di > count or j + dj > count:
                    continue
                if (dj == 0 and j in (0, count)) or (di == 0 and i in (0, count)):
                    continue
                p, q = np.array(corner[i][j]), np.array(corner[i + di][j + dj])
                for t in np.linspace(0.0, 1.0, 29)[1:-1]:
                    on += [tuple(p + t * (q - p)), tuple(q + (1 - t) * (p - q))]
    points = np.array(on)
    assert np.array_equal(owners(rings, points), np.ones(len(points)))
    assert np.array_equal(
        InsideAreas([(ring, ()) for ring in rings]).evaluate(points), np.ones(len(points))
    )


def test_an_island_filling_a_hole_leaves_no_point_twice_or_without() -> None:
    hole = square(2.0, 2.0, 3.0)
    ring = InsideAreas([(square(0.0, 0.0, 9.0), [hole])])
    island = InsideAreas([(turned(hole, 3), ())])
    at = np.array(
        [(2.0, y) for y in np.linspace(2, 5, 13)]
        + [(5.0, y) for y in np.linspace(2, 5, 13)]
        + [(x, 2.0) for x in np.linspace(2, 5, 13)]
        + [(x, 5.0) for x in np.linspace(2, 5, 13)]
    )
    assert np.array_equal(ring.evaluate(at) + island.evaluate(at), np.ones(len(at)))


def star(rng: np.random.Generator, corners: int, centre: Point, radius: float) -> list[Point]:
    angle = np.sort(rng.uniform(0.0, 2.0 * math.pi, corners))
    reach = rng.uniform(0.3, 1.0, corners) * radius
    return [
        (centre[0] + r * math.cos(a), centre[1] + r * math.sin(a))
        for a, r in zip(angle, reach, strict=True)
    ]


def test_many_areas_with_holes_and_overlaps_match_each_tested_on_its_own() -> None:
    rng = np.random.default_rng(7)
    areas = []
    for number in range(60):
        centre = (float(rng.uniform(0, 100)), float(rng.uniform(0, 100)))
        outer = star(rng, int(rng.integers(3, 300)), centre, float(rng.uniform(2, 25)))
        holes = [star(rng, 12, centre, 2.0)] if number % 3 == 0 else []
        areas.append((outer, holes))
    points = rng.uniform(-10.0, 110.0, (40_000, 2))
    expected = np.zeros(len(points), dtype=bool)
    for outer, holes in areas:
        inside = InsidePolygon(tuple(outer)).evaluate(points) > 0
        for hole in holes:
            inside ^= InsidePolygon(tuple(hole)).evaluate(points) > 0
        expected |= inside
    assert np.array_equal(InsideAreas(areas).evaluate(points) > 0, expected)


def test_a_ragged_outline_whose_edges_span_its_height_is_still_right() -> None:
    teeth = [(x * 0.5, 30.0 if x % 2 else 0.0) for x in range(400)]
    comb = [*teeth, (200.0, -5.0), (0.0, -5.0)]
    mask = InsideAreas([(comb, ())])
    points = np.random.default_rng(3).uniform((-1.0, -6.0), (201.0, 31.0), (20_000, 2))
    assert np.array_equal(mask.evaluate(points), InsidePolygon(tuple(comb)).evaluate(points))
    assert len(mask._outlines.items) <= 8 * len(comb)


@pytest.mark.parametrize("turn_deg", [30.0, 90.0, 135.0])
def test_a_bent_line_covers_the_closed_form_area_with_round_ends_and_joins(
    turn_deg: float,
) -> None:
    half, first, second = 3.0, 20.0, 15.0
    turn = math.radians(turn_deg)
    end = (first + second * math.cos(turn), second * math.sin(turn))
    mask = InsideAreas(lines=[([(0.0, 0.0), (first, 0.0), end], 2 * half)])
    # Two strips and two half discs; at the bend, a sector outside and an overlap inside.
    area = 2 * half * (first + second) + math.pi * half**2
    area += half**2 * turn / 2 - half**2 * math.tan(turn / 2)
    low, high = np.array([-4.0, -4.0]), np.array([38.0, 30.0])
    count = 1_000_000
    points = np.random.default_rng(np.random.SeedSequence(2024)).uniform(low, high, (count, 2))
    share = area / float(np.prod(high - low))
    z = (mask.evaluate(points).mean() - share) / math.sqrt(share * (1 - share) / count)
    assert abs(z) < 5


def test_each_line_has_its_own_width() -> None:
    mask = InsideAreas(lines=[([(0, 0), (10, 0)], 1.0), ([(0, 5), (10, 5)], 6.0)])
    at = [(5, 0.49), (5, 0.51), (5, 2.01), (5, 1.99), (10.49, 0), (10.51, 0), (12.9, 5)]
    assert mask.evaluate(at).tolist() == [1, 0, 1, 0, 1, 0, 1]


# --------------------------------------------------------------------------- in a scene


def scene(*layers: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
        "ground": {"material": "ground", "semantic_class": "soil"},
        "materials": {
            "soil": {"reflectance": 0.3},
            "grass": {"reflectance": 0.4},
            "asphalt": {"reflectance": 0.1},
            "ground": {
                "type": "layered",
                "base": {"material": "soil"},
                "layers": list(layers),
            },
        },
    }


def layer(material: str, semantic_class: str, **mask: Any) -> dict[str, Any]:
    return {
        "type": "noise",
        "material": material,
        "coverage": 1,
        "semantic_class": semantic_class,
        "masks": [{"type": "inside_areas", **mask}],
    }


def ring(x: float, y: float, size: float) -> list[list[float]]:
    return [list(p) for p in square(x, y, size)]


def test_abundances_are_the_areas_of_the_outlines_and_no_point_is_without_a_class() -> None:
    lawns = [
        {"outer_m": ring(10, 10, 30), "holes_m": [ring(20, 20, 10)]},
        {"outer_m": ring(30, 10, 30)},
    ]
    document = scene(
        layer("grass", "vegetation", areas=lawns),
        layer("asphalt", "road", lines=[{"points_m": [[0, 70], [100, 70]], "width_m": 8}]),
    )
    compiled = compile_scene(SceneSpec.model_validate(document))
    surface = compiled.surface(0)
    count = 400_000
    points = np.random.default_rng(np.random.SeedSequence(11)).uniform(0.0, 100.0, (count, 2))
    weights = surface.weights(points)
    assert np.abs(weights.sum(axis=0) - 1.0).max() <= 1e-12
    assert np.isin(weights, (0.0, 1.0)).all()
    found = {
        compiled.materials[index].material_id: float(row.mean())
        for index, row in zip(surface.indices, weights, strict=True)
    }
    # The lawns: 900 less its hole of 100, plus 900, less their overlap (10 x 30) counted once.
    grass = (900 - 100 + 900 - 300) / 1e4
    road = 100 * 8 / 1e4  # the line's round ends lie outside the square sampled
    for name, share in (("grass", grass), ("asphalt", road), ("soil", 1 - grass - road)):
        z = (found[name] - share) / math.sqrt(share * (1 - share) / count)
        assert abs(z) < 5, name
    assert surface.row_classes.count(None) == 1  # only the base keeps the ground's class


def errors(mask: dict[str, Any]) -> list[tuple[str, str]]:
    result = check_data(scene({**layer("grass", "vegetation"), "masks": [mask]}), "scene")
    return [(issue.path, issue.message) for issue in result.errors]


@pytest.mark.parametrize(
    ("mask", "path", "words"),
    [
        ({}, "areas", "give 'areas' or 'lines'"),
        ({"areas": [{"outer_m": [[0, 0], [1, 1]]}]}, "areas/0/outer_m", "3"),
        ({"lines": [{"points_m": [[0, 0], [1, 1]], "width_m": 0.01}]}, "lines/0/width_m", "0.05"),
        (
            {
                "areas": [
                    {"outer_m": [[i, i % 2] for i in range(MAX_MASK_CORNERS // 2 + 1)]},
                    {"outer_m": [[i, i % 2] for i in range(MAX_MASK_CORNERS // 2)]},
                ]
            },
            "areas",
            "at most 20000",
        ),
    ],
)
def test_the_mask_says_what_is_wrong_and_where(
    mask: dict[str, Any], path: str, words: str
) -> None:
    found = errors({"type": "inside_areas", **mask})
    assert any(f"/masks/0/{path}" in where and words in what for where, what in found), found


def test_a_mask_that_would_cost_too_much_is_refused() -> None:
    n = int(MAX_EDGE_TESTS / 2) + 100  # a square has two edges a ray can cross
    same = [{"outer_m": ring(0, 0, 10)} for _ in range(n)]
    found = errors({"type": "inside_areas", "areas": same})
    assert any("tested against" in what for _, what in found), found
    assert not errors({"type": "inside_areas", "areas": same[:100]})
