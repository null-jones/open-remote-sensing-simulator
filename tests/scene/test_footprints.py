"""Ground covered by shapes (WP-2.10b-3)."""

import math

import numpy as np
import pytest

from orss.scene.footprints import Rings, boundary_distance, distance, shared_area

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
