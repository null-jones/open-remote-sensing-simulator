"""WP-1.14b: the rules of the view interpolation, each against a value worked out by hand, and
what it refuses."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.atmosphere.test_views import GAS_GRID, STATE, gas_backend, geometry

from orss.atmosphere import (
    ALL_VIEW_NODES,
    AtmosphereTables,
    DiscreteOrdinatesBackend,
    TableCache,
    ViewNode,
    interpolate_tables,
    synthetic_solar_irradiance,
    view_stencil,
)
from orss.atmosphere.views import INTERPOLATED_NOTE, VIEW_LATTICE_VERSION
from orss.core import SpectralGrid
from orss.errors import CacheKeyError, InvalidGeometryError, OutsideAnalyticValidityError

BACKEND = DiscreteOrdinatesBackend(synthetic_solar_irradiance())
GRID = SpectralGrid([450.0, 670.0, 1650.0])
BASE = geometry(3000.0, sun_zenith=60.0)
SUN_AZIMUTH_DEG = BASE.solar_azimuth_deg

Lattice = dict[ViewNode, AtmosphereTables]


@pytest.fixture(scope="module")
def clear() -> Lattice:
    return BACKEND.compute_views(STATE, BASE, GRID, ALL_VIEW_NODES)


@pytest.fixture(scope="module")
def gas() -> Lattice:
    return gas_backend().compute_views(STATE, BASE, GAS_GRID, ALL_VIEW_NODES)


def _at(lattice: Lattice, zenith_deg: float, relative_deg: float) -> AtmosphereTables:
    return interpolate_tables(lattice, zenith_deg, SUN_AZIMUTH_DEG + relative_deg)


def _value(zenith_deg: float, relative_deg: float, function: str) -> float:
    """A smooth function of direction, carried through the stencil."""

    def of(node: ViewNode) -> float:
        a = math.radians(node.relative_azimuth_deg)
        if function == "azimuth":
            return math.cos(a)
        return math.sin(math.radians(node.view_zenith_deg)) * math.cos(a)

    return sum(w * of(node) for node, w in view_stencil(zenith_deg, relative_deg))


@pytest.mark.parametrize("plane_deg", [0.0, 180.0])
def test_the_interpolant_is_flat_across_the_principal_plane(plane_deg: float) -> None:
    """Mirrored, not clamped: an even function has no slope there (a clamped stencil would give
    half the step to the next node, 1e-4 over 0.1 degree here)."""
    step = 0.1 if plane_deg == 0.0 else -0.1
    change = _value(30.0, plane_deg + step, "azimuth") - _value(30.0, plane_deg, "azimuth")
    assert abs(change) < 1e-5


@pytest.mark.parametrize("relative_deg", [0.0, 40.0, 120.0])
def test_through_nadir_the_stencil_continues_on_the_other_side(relative_deg: float) -> None:
    """``sin z cos a`` is smooth through nadir: its slope there is the chord between the nodes at
    5 degrees on the two sides (none at all without the turn of 180 degrees in azimuth)."""
    slope = _value(0.01, relative_deg, "direction") / 0.01
    chord = math.sin(math.radians(5.0)) / 5.0 * math.cos(math.radians(relative_deg))
    assert slope == pytest.approx(chord, rel=0, abs=2e-4)


def test_a_view_within_rounding_of_a_node_is_that_node() -> None:
    assert view_stencil(5.000000000001, 29.999999999999) == ((ViewNode(1, 3), 1.0),)


@pytest.mark.parametrize(
    ("zenith_deg", "relative_deg"), [(33.0, 1.0), (33.0, 179.0), (1.0, 40.0), (2.5, 180.0)]
)
def test_near_the_principal_plane_and_nadir_it_is_close_to_compute(
    clear: Lattice, zenith_deg: float, relative_deg: float
) -> None:
    between = _at(clear, zenith_deg, relative_deg)
    direct = BACKEND.compute(STATE, between.geometry, GRID)
    for name in ("path_radiance_w_m2_sr_nm", "transmittance_up_diffuse"):
        # measured under 0.06 % at these zeniths
        assert getattr(between, name) == pytest.approx(getattr(direct, name), rel=2e-3, abs=0)


def test_without_gas_the_upward_transmittance_is_exact(clear: Lattice) -> None:
    between = _at(clear, 41.3, 100.0)
    direct = BACKEND.compute(STATE, between.geometry, GRID)
    assert between.transmittance_up == pytest.approx(direct.transmittance_up, rel=1e-12, abs=0)


def _q(zenith_index: float, azimuth_index: float) -> float:
    """A quadratic in the node indices, which cubic convolution reproduces exactly."""
    x, y = zenith_index, azimuth_index  # in steps of 5 and of 15 degrees
    return 0.2 + 0.03 * x + 0.002 * x * x + 0.02 * y + 0.001 * y * y


def _with_rules(node: ViewNode, t: AtmosphereTables, like: AtmosphereTables) -> AtmosphereTables:
    """``t`` with every view-dependent array following its blending rule from ``q``."""
    assert like.line_products is not None
    assert t.line_products is not None
    mu = math.cos(math.radians(node.view_zenith_deg))
    grow = math.exp(_q(node.zenith_index, node.relative_azimuth_deg / 15.0))
    up = np.full(3, math.exp(-_q(node.zenith_index, node.relative_azimuth_deg / 15.0) / mu))
    lines = like.line_products
    return replace(
        t,
        transmittance_up=up,
        transmittance_up_diffuse=np.full(3, 1e-3 * grow) * (1.0 - up),
        path_radiance_w_m2_sr_nm=like.path_radiance_w_m2_sr_nm * grow,
        two_way_direct_w_m2_nm=1e-3 * grow * up * like.direct_irradiance_normal_w_m2_nm,
        two_way_sky_w_m2_sr_nm=1e-3 * grow * up * like.sky_radiance_coeff_w_m2_sr_nm,
        line_products=replace(
            t.line_products,
            adjacent_direct_w_m2_nm=grow * lines.adjacent_direct_w_m2_nm,
            adjacent_sky_w_m2_sr_nm=grow * lines.adjacent_sky_w_m2_sr_nm,
            coupling_direct=grow * up * lines.coupling_direct,
            coupling_diffuse=grow * lines.coupling_diffuse,
        ),
    )


@pytest.mark.parametrize(("zenith_deg", "relative_deg"), [(12.0, 52.0), (43.7, 131.0)])
def test_each_quantity_is_blended_by_its_rule(
    gas: Lattice, zenith_deg: float, relative_deg: float
) -> None:
    """The depth ``-mu ln T_up``, the logarithms of path and of the other terms, and the ratios
    to ``T_up`` are quadratics here, so the blend of each is exact; blending the values, or
    without ``mu``, or taking the first node's, is not."""
    like = gas[ViewNode(0, 0)]
    lattice = {node: _with_rules(node, t, like) for node, t in gas.items()}
    between = _at(lattice, zenith_deg, relative_deg)
    q = _q(zenith_deg / 5.0, relative_deg / 15.0)
    grow, up = math.exp(q), math.exp(-q / math.cos(math.radians(zenith_deg)))
    lines, base = between.line_products, like.line_products
    assert lines is not None
    assert base is not None
    expected = {
        "T_up": (between.transmittance_up, np.full(3, up)),
        "path": (between.path_radiance_w_m2_sr_nm, grow * like.path_radiance_w_m2_sr_nm),
        "two-way direct": (
            between.two_way_direct_w_m2_nm,
            1e-3 * grow * up * like.direct_irradiance_normal_w_m2_nm,
        ),
        "two-way sky": (
            between.two_way_sky_w_m2_sr_nm,
            1e-3 * grow * up * like.sky_radiance_coeff_w_m2_sr_nm,
        ),
        "adjacent direct": (lines.adjacent_direct_w_m2_nm, grow * base.adjacent_direct_w_m2_nm),
        "adjacent sky": (lines.adjacent_sky_w_m2_sr_nm, grow * base.adjacent_sky_w_m2_sr_nm),
        "coupling direct": (lines.coupling_direct, grow * up * base.coupling_direct),
        "coupling diffuse": (lines.coupling_diffuse, grow * base.coupling_diffuse),
    }
    for name, (got, wanted) in expected.items():
        assert got == pytest.approx(wanted, rel=1e-11, abs=0), name


@pytest.mark.parametrize("zenith_deg", [2.5, 7.0, 12.5, 17.0, 61.0])
def test_interpolated_tables_stay_within_their_bounds(gas: Lattice, zenith_deg: float) -> None:
    """Every node at its bound (``T_up + t_d = 1``, two-way at the un-attenuated value) with
    ``T_up`` swinging from node to node: cubic weights would overshoot."""
    changed = {}
    for node, t in gas.items():
        up = np.full(3, 0.9 if node.zenith_index % 2 else 0.2)
        changed[node] = replace(
            t,
            transmittance_up=up,
            transmittance_up_diffuse=1.0 - up,
            two_way_direct_w_m2_nm=t.direct_irradiance_normal_w_m2_nm,
            two_way_sky_w_m2_sr_nm=t.sky_radiance_coeff_w_m2_sr_nm,
        )
    between = _at(changed, zenith_deg, 37.0)
    total = between.transmittance_up + between.transmittance_up_diffuse
    assert np.all(total <= 1.0 + 1e-12)
    assert np.all(between.two_way_direct_w_m2_nm <= between.direct_irradiance_normal_w_m2_nm)
    assert np.all(between.two_way_sky_w_m2_sr_nm <= between.sky_radiance_coeff_w_m2_sr_nm)


@pytest.mark.parametrize(("below", "zenith_deg"), [(1, 7.0), (3, 17.0)])
def test_the_two_upward_transmittances_never_add_to_more_than_one(
    gas: Lattice, below: int, zenith_deg: float
) -> None:
    """A step from ``T_up`` 0.999 to 0.5 between two zenith nodes, ``t_d`` the rest at each: the
    blends of the two, each in its own form, add to 1.26 without the bound."""
    changed = {}
    for node, t in gas.items():
        up = np.full(3, 0.999 if node.zenith_index < below else 0.5)
        changed[node] = replace(t, transmittance_up=up, transmittance_up_diffuse=1.0 - up)
    between = _at(changed, zenith_deg, 37.0)
    total = between.transmittance_up + between.transmittance_up_diffuse
    assert np.all(total <= 1.0 + 1e-12)


@pytest.mark.parametrize(
    "field",
    [
        "state",
        "grid",
        "geometry",
        "backend_name",
        "backend_version",
        "solar_label",
        "sky_bases",
        "line_products",
    ],
)
def test_tables_that_differ_in_more_than_the_view_are_refused_by_name(
    gas: Lattice, field: str
) -> None:
    stencil = view_stencil(12.0, 40.0)
    node = stencil[3][0]
    t = gas[node]
    other = {
        "state": lambda: replace(t, state=replace(STATE, aod_550nm=0.4)),
        "grid": lambda: replace(t, grid=SpectralGrid([939.0, 941.0, 944.0])),
        "geometry": lambda: replace(t, geometry=replace(t.geometry, sensor_altitude_m=2000.0)),
        "backend_name": lambda: replace(t, backend_name="another"),
        "backend_version": lambda: replace(t, backend_version="another"),
        "solar_label": lambda: replace(t, solar_label="another"),
        "sky_bases": lambda: replace(t, sky_bases=t.sky_bases[::-1]),
        "line_products": lambda: replace(t, line_products=None),
    }[field]()
    with pytest.raises(InvalidGeometryError, match=field):
        _at({**gas, node: other}, 12.0, 40.0)


@pytest.mark.parametrize("azimuth", ["north", None, float("nan")])
def test_an_azimuth_that_is_no_number_is_refused(clear: Lattice, azimuth: object) -> None:
    with pytest.raises(InvalidGeometryError, match="view_azimuth_deg"):
        interpolate_tables(clear, 10.0, azimuth)  # type: ignore[arg-type]


def test_nodes_that_are_no_mapping_are_refused(clear: Lattice) -> None:
    with pytest.raises(InvalidGeometryError, match="mapping"):
        interpolate_tables(list(clear.values()), 10.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(InvalidGeometryError, match="nodes must hold"):
        interpolate_tables({ViewNode(0, 0): 1}, 10.0, 0.0)  # type: ignore[dict-item]


def test_an_azimuth_a_hair_below_north_is_north(clear: Lattice) -> None:
    """``-1e-15 % 360.0`` is 360.0, which is no azimuth."""
    assert interpolate_tables(clear, 10.0, -1e-15).geometry.view_azimuth_deg == 0.0


def test_interpolated_tables_say_so_and_are_not_cached(clear: Lattice, tmp_path: Path) -> None:
    between = _at(clear, 10.0, 0.0)  # even at a node
    assert INTERPOLATED_NOTE in between.approximation
    assert INTERPOLATED_NOTE not in clear[ViewNode(2, 0)].approximation
    with pytest.raises(CacheKeyError, match="interpolated"):
        TableCache(tmp_path).put(between, BACKEND)


def test_a_nodes_tables_are_not_stored_under_another_node(clear: Lattice, tmp_path: Path) -> None:
    cache = TableCache(tmp_path)
    cache.put(clear[ViewNode(2, 3)], BACKEND, (VIEW_LATTICE_VERSION, 2, 3))
    for other in ((2, 4), (3, 3)):
        with pytest.raises(CacheKeyError, match="not that of"):
            cache.put(clear[ViewNode(2, 3)], BACKEND, (VIEW_LATTICE_VERSION, *other))


@pytest.mark.parametrize("asymmetry", [0.86, -0.9, 0.95])
def test_views_of_a_sharper_aerosol_than_the_streams_resolve_are_refused(
    asymmetry: float,
) -> None:
    state = replace(STATE, aerosol_asymmetry=asymmetry)
    with pytest.raises(OutsideAnalyticValidityError, match="aerosol_asymmetry"):
        BACKEND.compute_views(state, BASE, GRID, [ViewNode(0, 0)])
    assert "asymmetry above 0.85" in BACKEND.compute(state, BASE, GRID).approximation


def test_at_an_asymmetry_of_085_nothing_is_refused_or_said() -> None:
    state = replace(STATE, aerosol_asymmetry=0.85)
    BACKEND.compute_views(state, BASE, GRID, [ViewNode(0, 0)])
    assert "asymmetry" not in BACKEND.compute(state, BASE, GRID).approximation


def test_with_gases_and_thin_aerosol_each_node_keeps_its_own_bound_on_t_d() -> None:
    """In thin air a slant diffuse transmittance exceeds ``1 - T_up`` of nadir: the bound must
    be the node's own."""
    backend, state = gas_backend(), replace(STATE, aod_550nm=0.02)
    nodes = [ViewNode(0, 0), ViewNode(14, 6)]
    for node, tables in backend.compute_views(state, BASE, GAS_GRID, nodes).items():
        direct = backend.compute(state, node.geometry(BASE), GAS_GRID)
        assert tables.transmittance_up_diffuse == pytest.approx(
            direct.transmittance_up_diffuse, rel=1e-10, abs=0
        )


def test_the_worst_place_away_from_the_sun_holds_the_stated_error() -> None:
    """View zenith 69, relative azimuth 170, sun 70, maritime aerosol, 2300 nm: the stated error
    is 0.2 percent; measured 0.074 here, and 0.40 without the nodes at azimuth 172.5."""
    state = replace(
        STATE,
        aod_550nm=0.1,
        aerosol_single_scattering_albedo=0.99,
        aerosol_asymmetry=0.76,
        angstrom_exponent=0.3,
    )
    low_sun = geometry(3000.0, sun_zenith=70.0)
    grid = SpectralGrid([2290.0, 2300.0])
    nodes = [node for node, _ in view_stencil(69.0, 170.0)]
    lattice = BACKEND.compute_views(state, low_sun, grid, nodes)
    between = interpolate_tables(lattice, 69.0, low_sun.solar_azimuth_deg + 170.0)
    direct = BACKEND.compute(
        state,
        replace(low_sun, view_zenith_deg=69.0, view_azimuth_deg=low_sun.solar_azimuth_deg + 170.0),
        grid,
    )
    np.testing.assert_allclose(
        between.path_radiance_w_m2_sr_nm, direct.path_radiance_w_m2_sr_nm, rtol=2e-3, atol=0
    )
