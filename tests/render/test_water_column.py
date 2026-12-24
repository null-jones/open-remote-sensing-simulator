"""WP-8.1a: the closed-form column of water that only absorbs (ADR-0009, section 1.3).

The oracle is Beer-Lambert along the refracted path, written out below with its own Fresnel and
Snell formulas; it shares nothing with :mod:`orss.render.water_column`.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

from orss.errors import RenderError
from orss.render.water_column import (
    DEPTH_NODES_M,
    SKY,
    SUN,
    Column,
    WaterOptics,
    absorbing_column,
    depth_weights,
    direction_weights,
    facet_factor,
    pure_water,
)

#: made-up absorption, m^-1, from clearer than pure water to the red edge
ABSORPTION = np.array([0.005, 0.05, 0.2, 0.8, 3.0])
GRID = 400.0 + 50.0 * np.arange(len(ABSORPTION))
INDEX = np.full(len(ABSORPTION), 1.34)


def _optics() -> WaterOptics:
    return WaterOptics(GRID, ABSORPTION, INDEX, np.zeros_like(GRID))


def _fresnel(cos_i: float, n: float) -> float:
    """Unpolarised Fresnel reflectance of a smooth dielectric from the thinner side."""
    if cos_i >= 1:
        return ((n - 1) / (n + 1)) ** 2
    sin_t = math.sin(math.acos(cos_i)) / n
    cos_t = math.sqrt(1 - sin_t**2)
    rs = (cos_i - n * cos_t) / (cos_i + n * cos_t)
    rp = (n * cos_i - cos_t) / (n * cos_i + cos_t)
    return 0.5 * (rs**2 + rp**2)


def _quadrature(count: int = 100) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(count)
    return (x + 1) / 2, w / 2


@cache
def _underside_reflectance(n: float, count: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cosines, weights and reflectances of the underside, split at the critical cosine."""
    crit = math.sqrt(1 - 1 / n**2)
    x, w = _quadrature(count)
    low, high = x * crit, crit + x * (1 - crit)
    seen = [_fresnel(math.sqrt(max(0.0, 1 - n**2 * (1 - m**2))), n) for m in high]
    cosines = np.concatenate([low, high])
    weights = np.concatenate([w * crit, w * (1 - crit)])
    return cosines, weights, np.concatenate([np.ones(count), seen])


def _underside_return(depth: float, a: float, n: float = 1.34) -> float:
    """``s``: what a Lambertian bottom sends up that the underside brings back to it."""
    m, w, r = _underside_reflectance(n)
    return float(2 * np.sum(w * m * r * np.exp(-2 * a * depth / m)))


def _closed_form(sun_deg: float, view_deg: float, depth: float, a: float, rho: float) -> float:
    """``L_w`` of ADR-0009, section 9, per unit sun irradiance, bounces ``1/(1 - s rho)``."""
    n = 1.34
    cos0 = math.cos(math.radians(sun_deg))
    mu0 = math.cos(math.asin(math.sin(math.radians(sun_deg)) / n))
    muv = math.cos(math.asin(math.sin(math.radians(view_deg)) / n))
    path = math.exp(-a * depth * (1 / mu0 + 1 / muv))
    into = (1 - _fresnel(cos0, n)) * (1 - _fresnel(math.cos(math.radians(view_deg)), n))
    bounce = 1 / (1 - _underside_return(depth, a) * rho)
    return into * cos0 * rho * path * bounce / (math.pi * n**2)


def _leaving(column: Column, sun_or_sky: int, view_deg: float, depth: float, rho: float):
    """The column's radiance above the surface, as the tracer composes it."""
    u = math.sin(math.radians(view_deg))
    below = column.below(sun_or_sky, depth, u, 0.0, rho)[0]
    return below * column.transmission_nadir * float(facet_factor(math.cos(math.radians(view_deg))))


@pytest.mark.parametrize("sun_deg", [30.0, 60.0])
@pytest.mark.parametrize("view_deg", [0.0, 30.0, 60.0])
def test_wp81a_beer_lambert_along_the_refracted_path(sun_deg: float, view_deg: float) -> None:
    """WP-8.1a: absorbing water over a bottom against the closed form.

    Tolerance: 0.5 % (ADR-0009, section 9: interpolation in depth and Fresnel weights), or
    1e-5 sr^-1, the ADR's worst depth error of 0.00004 in reflectance, where the signal is
    nearly gone (strong absorption in deep water, whose relative error is large).
    """
    column = absorbing_column(_optics(), GRID, sun_deg)
    for depth in (0.31, 1.7, 5.3, 13.0):
        for rho in (0.05, 0.4):
            got = _leaving(column, SUN, view_deg, depth, rho)
            want = [_closed_form(sun_deg, view_deg, depth, a, rho) for a in ABSORPTION]
            assert got == pytest.approx(np.array(want), rel=5e-3, abs=1e-5)


def test_wp81a_the_sky_reaches_the_bottom_through_the_cone() -> None:
    """WP-8.1a: the uniform sky, integrated in the water's cone, against a second quadrature."""
    column = absorbing_column(_optics(), GRID, 30.0)
    n, crit = 1.34, math.sqrt(1 - 1 / 1.34**2)
    x, w = _quadrature()
    m = crit + x * (1 - crit)
    radiance = np.array([n**2 * (1 - _fresnel(math.sqrt(1 - n**2 * (1 - v**2)), n)) for v in m])
    for depth in (0.7, 4.0):
        for i, a in enumerate(ABSORPTION):
            down = 2 * math.pi * np.sum(w * (1 - crit) * m * radiance * np.exp(-a * depth / m))
            muv = math.cos(math.asin(math.sin(math.radians(30)) / n))
            rho = 0.4
            want = down * rho / math.pi * math.exp(-a * depth / muv)
            want /= 1 - _underside_return(depth, a) * rho
            got = column.below(SKY, depth, 0.5, 0.0, rho)[0][i]
            assert got == pytest.approx(want, rel=5e-3, abs=4e-5)  # the ADR, in radiance


def test_wp81a_no_absorption_over_white_gives_n_squared_below_the_surface() -> None:
    """WP-8.1a furnace at the column: sky radiance 1 is n^2 inside, whatever the depth."""
    zero = WaterOptics(GRID, np.zeros(5), INDEX, np.zeros(5))
    column = absorbing_column(zero, GRID, 40.0)
    for depth in (0.02, 0.4, 3.0, 30.0):
        below = column.below(SKY, depth, 0.3, 0.2, 1.0)[0]
        # tolerance: Gauss quadrature of smooth integrands
        assert below == pytest.approx(np.full(5, 1.34**2), rel=1e-6, abs=0)


def test_wp81a_interpolation_in_depth_is_within_the_adr_bound() -> None:
    """WP-8.1a: ADR-0009, 1.3: 90 % of errors below 0.11 %, at worst 0.00004 in reflectance.

    Checked over random depths from 0.05 to 40 m, a bottom of 0.3, against the closed form;
    only errors of reflectances above 0.001 count in the relative figure.
    """
    a = np.array([0.005, 0.02, 0.1, 0.4, 1.5, 6.0])
    grid = 400.0 + 10.0 * np.arange(6)
    optics = WaterOptics(grid, a, np.full(6, 1.34), np.zeros(6))
    column = absorbing_column(optics, grid, 30.0)
    rng = np.random.default_rng(8)
    depth = np.exp(rng.uniform(math.log(0.05), math.log(40.0), 200))
    to_reflectance = math.pi / math.cos(math.radians(30.0))
    got = column.below(SUN, depth, 0.0, 0.0, 0.3) * to_reflectance
    got = got * column.transmission_nadir
    want = (
        np.array([[_closed_form(30.0, 0.0, d, v, 0.3) for v in a] for d in depth]) * to_reflectance
    )
    error = np.abs(got - want)
    seen = want > 1e-3
    assert np.percentile(error[seen] / want[seen], 90) < 0.0011
    assert error.max() < 4e-5


def test_wp81a_node_weights_add_up_to_one() -> None:
    """WP-8.1a: depth and direction weights, including the clipped ends, sum to 1."""
    depth = np.concatenate([DEPTH_NODES_M, [0.0, 0.01, 0.0499, 0.3, 39.9, 325.0, 1000.0]])
    node, weight = depth_weights(depth)
    assert weight.sum(1) == pytest.approx(np.ones(len(depth)), abs=1e-12)
    assert node.min() >= 0
    assert node.max() < len(DEPTH_NODES_M)
    u = np.linspace(-1.4, 1.4, 57)
    radial = np.arange(15) * 0.1
    for across_nodes in (None, radial):
        along_nodes = radial if across_nodes is None else np.arange(-14, 15) * 0.1
        node, weight = direction_weights(along_nodes, across_nodes, u, u[::-1])
        assert weight.sum(1) == pytest.approx(np.ones(len(u)), abs=1e-12)
        assert node.min() >= 0
        assert node.max() < len(along_nodes) * (1 if across_nodes is None else len(across_nodes))


def test_wp81a_two_dimensional_direction_nodes_reproduce_a_polynomial() -> None:
    """WP-8.1a: the grid the solver of 8.1b fills: cubic in each component, even across."""
    along, across = np.arange(-14, 15) * 0.1, np.arange(15) * 0.1
    value = np.array([1 + 0.3 * x + x**2 * y**2 for x in along for y in across])
    u = np.random.default_rng(3).uniform(-0.9, 0.9, (100, 2))
    node, weight = direction_weights(along, across, u[:, 0], u[:, 1])
    got = np.sum(weight * value[node], axis=1)
    want = 1 + 0.3 * u[:, 0] + u[:, 0] ** 2 * u[:, 1] ** 2
    assert got == pytest.approx(want, abs=1e-10)


def test_wp81a_depth_is_interpolated_to_the_dry_bottom() -> None:
    """WP-8.1a: below the first node, 0.05 m / 2^(20/3) = 0.49 mm, the column is linear between
    the dry bottom and that node."""
    first = 0.05 / 2 ** (20 / 3)
    assert DEPTH_NODES_M[1] == pytest.approx(first, rel=1e-12, abs=0)
    assert DEPTH_NODES_M[-1] == pytest.approx(0.05 * 2 ** (38 / 3), rel=1e-12, abs=0)
    node, weight = depth_weights([first / 4])
    assert node[0, :2].tolist() == [0, 1]
    assert weight[0, :2] == pytest.approx([0.75, 0.25], abs=1e-12)


def test_wp81a_pure_water_takes_segelstein_n_and_k_beyond_700_nm() -> None:
    """``a = 4 pi k / wavelength`` from the shipped table from 700 nm; illustrative below."""
    a, n, k = pure_water().evaluate([550.0, 1000.0, 1450.0])
    # the file's rows around these wavelengths, read by eye from a second parse
    assert n == pytest.approx([1.3356, 1.3217, 1.3130], abs=2e-3)
    assert a[1:] == pytest.approx([37.7, 3149.0], rel=0.02)
    assert a[0] == pytest.approx(0.06, rel=1e-6)  # illustrative, not the file's 0.07
    assert k[1:] == pytest.approx(a[1:] * np.array([1000e-9, 1450e-9]) / (4 * np.pi), rel=1e-9)


def test_wp81a_optics_are_checked_and_missing_outside_their_range() -> None:
    with pytest.raises(RenderError, match="absorption_per_m"):
        WaterOptics([400.0, 500.0], [-1.0, 0.1], [1.3, 1.3], [0.0, 0.0])
    with pytest.raises(RenderError, match="strictly increasing"):
        WaterOptics([500.0, 400.0], [0.1, 0.1], [1.3, 1.3], [0.0, 0.0])
    with pytest.raises(RenderError, match="depth"):
        depth_weights([-0.1])
    column = absorbing_column(_optics(), [300.0, 450.0], 30.0)
    assert np.isnan(column.transmission_nadir[0])
    assert np.isnan(column.below(SUN, 2.0, 0.1, 0.0, 0.3)[0, 0])
    assert np.isfinite(column.below(SUN, 2.0, 0.1, 0.0, 0.3)[0, 1])
    water = pure_water()
    assert np.all(water.absorption_per_m > 0)
    with pytest.raises(RenderError, match="sun_zenith_deg"):
        absorbing_column(water, [500.0], 90.0)
