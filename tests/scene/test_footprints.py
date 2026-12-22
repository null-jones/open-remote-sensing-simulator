"""Ground covered by shapes (WP-2.10b-3)."""

import math

import numpy as np
import pytest

from orss.scene.footprints import (
    Rings,
    Work,
    boundary_distance,
    distance,
    meets_rectangle,
    quad_boundary_distance,
    quad_shared_area,
    shared_area,
)

SQUARE = Rings.of([(0, 0), (4, 0), (4, 4), (0, 4)])
ELL = Rings.of([(0, 0), (12, 0), (12, 4), (4, 4), (4, 12), (0, 12)])


def _rect(x: float, y: float, w: float, h: float) -> Rings:
    return Rings.of([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


@pytest.mark.parametrize(
    ("first", "second", "area"),
    [
        (SQUARE, _rect(2, 1, 4, 2), 4.0),
        (SQUARE, _rect(4, 0, 4, 4), 0.0),  # a shared wall
        (SQUARE, _rect(4, 4, 4, 4), 0.0),  # a shared corner
        (SQUARE, _rect(1, 1, 2, 2), 4.0),  # inside
        (SQUARE, SQUARE, 16.0),
        (ELL, _rect(6, 6, 4, 4), 0.0),  # in the yard
        (ELL, _rect(2, 2, 4, 4), 12.0),
        (ELL, ELL, 80.0),
        (SQUARE, Rings.of([(2, -1), (6, 3), (2, 7), (-2, 3)]), 15.0),  # a turned square
        (
            Rings.of([(0, 0), (10, 0), (10, 10), (0, 10)], [(2, 2), (8, 2), (8, 8), (2, 8)]),
            _rect(1, 1, 4, 4),
            7.0,  # 16 less the 9 over the hole
        ),
    ],
)
def test_shared_area(first: Rings, second: Rings, area: float) -> None:
    offset = np.array([50_000.3, -20_000.7])  # exact also far from the origin
    for a, b in ((first, second), (second, first)):
        assert shared_area(a, b) == pytest.approx(area, abs=1e-9)
        assert shared_area(a.shifted(offset), b.shifted(offset)) == pytest.approx(area, abs=1e-6)


def test_shared_area_against_sampling() -> None:
    rng = np.random.default_rng(3)
    angle = 2 * math.pi * np.arange(17) / 17
    star = Rings.of(np.stack([np.cos(angle), np.sin(angle)], 1) * rng.uniform(1, 5, (17, 1)))
    other = Rings.of(np.stack([np.cos(angle), np.sin(angle)], 1) * rng.uniform(1, 5, (17, 1)) + 2)
    from orss.scene.footprints import contains

    step = 0.02
    at = np.arange(-6, 8, step) + step / 2
    x, y = np.meshgrid(at, at)
    points = np.stack([x.ravel(), y.ravel()], 1)
    sampled = np.count_nonzero(contains(star, points) & contains(other, points)) * step**2
    # the grid's error is at most about the perimeter times the step
    assert shared_area(star, other) == pytest.approx(sampled, abs=0.5)


def test_distances() -> None:
    assert distance(ELL, 2, 2) == 0
    assert distance(ELL, 8, 6) == pytest.approx(2.0)
    assert boundary_distance(ELL, _rect(5, 7, 2, 2)) == pytest.approx(1.0)
    assert boundary_distance(SQUARE, _rect(4, 1, 2, 2)) == 0


def _convex_quad(rng: np.random.Generator, spread: float) -> np.ndarray:
    """Four points of a random ellipse, counter-clockwise."""
    angle = np.sort(rng.uniform(0, 2 * np.pi, 4))
    ring = np.column_stack([np.cos(angle), np.sin(angle)]) * rng.uniform(1.0, 6.0, 2)
    return ring + rng.uniform(-spread, spread, 2)


def test_the_quick_way_for_four_corners_agrees_with_the_strips() -> None:
    rng = np.random.default_rng(3)
    first = np.stack([_convex_quad(rng, 4.0) for _ in range(400)])
    second = np.stack([_convex_quad(rng, 4.0) for _ in range(400)])
    want = [shared_area(Rings.of(a), Rings.of(b)) for a, b in zip(first, second, strict=True)]
    assert sum(w > 0.1 for w in want) > 100
    assert sum(w == 0 for w in want) > 50
    np.testing.assert_allclose(quad_shared_area(first, second), want, atol=1e-8, rtol=0)
    apart = np.flatnonzero(np.array(want) == 0)
    np.testing.assert_allclose(
        quad_boundary_distance(first[apart], second[apart]),
        [boundary_distance(Rings.of(first[k]), Rings.of(second[k])) for k in apart],
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize("turn_deg", [0.0, 30.0, 137.0])
@pytest.mark.parametrize(
    ("shift", "area"),
    [
        ((0.0, 0.0), 24.0),  # the same shape
        ((6.0, 0.0), 0.0),  # a shared wall
        ((6.0, 2.0), 0.0),  # part of a wall
        ((6.0, 4.0), 0.0),  # a corner
        ((3.0, 0.0), 12.0),  # two walls in one line
        ((1.0, 1.0), 15.0),
    ],
)
def test_four_corner_shapes_with_edges_along_each_other(
    shift: tuple[float, float], area: float, turn_deg: float
) -> None:
    c, s = np.cos(np.radians(turn_deg)), np.sin(np.radians(turn_deg))
    box = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]])
    turn = np.array([[c, s], [-s, c]])
    first, second = (box @ turn)[None] + 500.0, ((box + shift) @ turn)[None] + 500.0
    assert quad_shared_area(first, second)[0] == pytest.approx(area, abs=1e-8)


def test_work_runs_out() -> None:
    a = Rings.of([[0, 0], [4, 0], [4, 4], [0, 4]])
    b = Rings.of([[1, 1], [5, 1], [5, 5], [1, 5]])
    assert shared_area(a, b, Work(1000)) == pytest.approx(9.0)
    assert math.isnan(shared_area(a, b, Work(10)))
    assert math.isnan(shared_area(a, b, Work(20)))  # enough for the edges, not the strips


def test_area_of_rings_is_the_outline_less_the_holes() -> None:
    holed = Rings.of(
        [[0, 0], [10, 0], [10, 10], [0, 10]],
        [[1, 1], [1, 3], [3, 3], [3, 1]],
        [[5, 5], [8, 5], [8, 8]],
    )
    assert holed.area_m2 == pytest.approx(100 - 4 - 4.5)


@pytest.mark.parametrize(
    ("centre", "half", "meets"),
    [
        ((5.0, 5.0), (1.0, 1.0), False),  # in the yard
        ((5.0, 5.0), (3.5, 1.0), True),  # reaching into the wall
        ((1.0, 1.0), (0.2, 0.2), True),  # inside the wall: no edge passes through
        ((12.0, 5.0), (1.0, 1.0), False),
        ((11.0, 5.0), (1.0, 1.0), False),  # touching from outside
        ((5.0, 5.0), (8.0, 8.0), True),  # round it all
    ],
)
def test_a_rectangle_meets_a_ring_building(
    centre: tuple[float, float], half: tuple[float, float], meets: bool
) -> None:
    ring = Rings.of([[0, 0], [10, 0], [10, 10], [0, 10]], [[3, 3], [7, 3], [7, 7], [3, 7]])
    assert meets_rectangle(ring, *centre, *half, 1.0, 0.0) is meets
