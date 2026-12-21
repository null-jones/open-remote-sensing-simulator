"""Closed forms and quadratures of the L1 oracles against each other and published values."""

import math
from itertools import pairwise

import numpy as np
import pytest
from validation.l1 import radiometry as r
from validation.l1.geometry import Z_UP, direction

UNIT = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])


def _mean_factor(points_of, normal, polygon, n=40):
    nodes, weights = r.gauss_legendre(n, 0, 1)
    s, t = np.meshgrid(nodes, nodes, indexing="ij")
    values = r.form_factor(points_of(s.ravel(), t.ravel()), normal, polygon)
    return float(np.outer(weights, weights).ravel() @ values)


def test_form_factors_between_cube_faces():
    """Howell's catalogue C-11 and C-14: 0.19982 opposite and 0.20004 adjacent for a cube.

    Five faces must also add to 1, which checks the two against each other.
    """
    top = UNIT + np.array([0, 0, 1])
    side = np.array([[0.0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]])

    def floor(s, t):
        return np.stack([s, t, 0 * s], axis=1)

    opposite = _mean_factor(floor, Z_UP, top)
    adjacent = _mean_factor(floor, Z_UP, side)
    assert opposite == pytest.approx(0.19982, abs=1e-5)  # published to five figures
    assert adjacent == pytest.approx(0.20004, abs=2e-5)  # plus the rule's error at the edge
    assert opposite + 4 * adjacent == pytest.approx(1.0, abs=3e-5)


def test_element_to_parallel_rectangle_closed_form():
    """Howell B-3: element under the corner of an a x b rectangle at distance c."""
    a, b, c = 2.0, 3.0, 1.5
    x, y = a / c, b / c
    p, q = math.sqrt(1 + x * x), math.sqrt(1 + y * y)
    expected = (x / p * math.atan(y / p) + y / q * math.atan(x / q)) / (2 * math.pi)
    polygon = np.array([[0.0, 0, c], [a, 0, c], [a, b, c], [0, b, c]])
    got = r.form_factor(np.zeros((1, 3)), Z_UP, polygon)[0]
    assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("tilt", [0, 20, 60, 90, 120])
@pytest.mark.parametrize("turn", [0, 75, 180])
def test_open_sky_matches_the_closed_forms(tilt, turn):
    normal = direction(tilt, 40 + turn)
    slope = (1 + math.cos(math.radians(tilt))) / 2
    assert r.open_sky(normal, r.ISOTROPIC) == pytest.approx(slope, rel=1e-10)
    expected = r.gradient_on_slope(tilt, 40 + turn, 40)
    assert r.open_sky(normal, r.gradient_sky(40)) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("shape", [r.gradient_sky(90), r.lobe_sky(40, 200)])
def test_open_sky_matches_a_plain_sum_over_the_hemisphere(shape):
    """Second method: midpoint sum over zenith and azimuth about the vertical."""
    normal = direction(50, 250)
    mu, az = (np.arange(1200) + 0.5) / 1200, (np.arange(2400) + 0.5) * 360 / 2400
    zenith, azimuth = np.meshgrid(np.degrees(np.arccos(mu)), az, indexing="ij")
    s = np.stack(
        [
            np.sin(np.radians(zenith)) * np.sin(np.radians(azimuth)),
            np.sin(np.radians(zenith)) * np.cos(np.radians(azimuth)),
            np.cos(np.radians(zenith)),
        ],
        axis=-1,
    )
    total = np.sum(shape.evaluate(zenith, azimuth) * np.maximum(0, s @ normal))
    total *= 2 * math.pi / zenith.size / math.pi
    assert r.open_sky(normal, shape) == pytest.approx(total, rel=1e-5)  # midpoint rule error


@pytest.mark.parametrize("normal", [Z_UP, direction(30, 60), direction(55, 270)])
def test_blocked_sky_by_area_matches_the_polygon_formula(normal):
    """Quadrature over the wall against Lambert's formula, on a polygon needing no clipping."""
    polygon = np.array([[-1.5, -3, 2.5], [-1.5, 3, 2.5], [-1.5, 3, 5], [-1.5, -3, 5]])
    point = np.zeros(3)
    assert ((polygon - point) @ normal > 0).all()
    area = r.sky_behind_polygon(point, normal, polygon, r.ISOTROPIC)
    assert area == pytest.approx(r.form_factor(point[None], normal, polygon)[0], rel=1e-8)


def test_blocked_sky_behind_an_endless_wall():
    """A very long wall hides a wedge of sky with a closed form for a sky gradient.

    Horizontal surface, wall of height H at distance D to the east, top at elevation g:
    ``(1 - cos g)/2`` of the isotropic irradiance, and with the gradient towards the wall
    ``4/(3 pi) integral_0^g sin cos = 2/(3 pi) sin(g)^2`` more.
    """
    height, distance, half = 4.0, 2.0, 400.0
    wall = np.array(
        [[distance, y, z] for y, z in ((-half, 0), (half, 0), (half, height), (-half, height))]
    )
    # Split along its length so that the quadrature resolves the part near the point.
    edges = np.concatenate([-np.geomspace(half, 1, 14), np.geomspace(1, half, 14)])
    strips = []
    for y0, y1 in pairwise(edges):
        strip = wall.copy()
        strip[[0, 3], 1], strip[[1, 2], 1] = y0, y1
        strips.append(strip)
    g = math.atan(height / distance)
    flat = (1 - math.cos(g)) / 2
    for shape, expected in (
        (r.ISOTROPIC, flat),
        (r.gradient_sky(90), flat + 2 / (3 * math.pi) * math.sin(g) ** 2),
        (r.gradient_sky(270), flat - 2 / (3 * math.pi) * math.sin(g) ** 2),
    ):
        got = sum(r.sky_behind_polygon(np.zeros(3), Z_UP, s, shape) for s in strips)
        assert got == pytest.approx(expected, rel=2e-4)  # the ends beyond 400 m are missing


def test_blocked_sky_ignores_what_is_below_the_horizon():
    wall = np.array([[1.0, -1, -3], [1, 1, -3], [1, 1, -1], [1, -1, -1]])
    assert r.sky_behind_polygon(np.zeros(3), direction(80, 90), wall, r.ISOTROPIC) == 0.0


def test_polygon_quadrature_is_exact_for_polynomials():
    points, weights = r.polygon_quadrature(np.array([[0.0, 0], [2, 0], [2, 1], [0, 1]]), 4)
    assert weights.sum() == pytest.approx(2.0, rel=1e-13)
    # integral of x^3 y^2 over [0, 2] x [0, 1] = 4 / 3
    assert weights @ (points[:, 0] ** 3 * points[:, 1] ** 2) == pytest.approx(4 / 3, rel=1e-12)
