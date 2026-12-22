"""WP-1.14b: tables for a view between the nodes of the view lattice (ADR-0005)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from orss.atmosphere import (
    ALL_VIEW_NODES,
    AtmosphereState,
    AtmosphereTables,
    DiscreteOrdinatesBackend,
    SunViewGeometry,
    ViewNode,
    interpolate_tables,
    synthetic_solar_irradiance,
    view_stencil,
)
from orss.core import SpectralGrid
from orss.errors import InvalidGeometryError, OutsideAnalyticValidityError

BACKEND = DiscreteOrdinatesBackend(synthetic_solar_irradiance())
STATE = AtmosphereState(
    surface_pressure_hpa=1013.25,
    aod_550nm=0.5,
    angstrom_exponent=1.4,
    aerosol_single_scattering_albedo=0.82,
    aerosol_asymmetry=0.69,
)
GRID = SpectralGrid([450.0, 670.0, 1650.0])
SUN_AZIMUTH_DEG = 130.0
QUANTITIES = (
    "path_radiance_w_m2_sr_nm",
    "transmittance_up",
    "transmittance_up_diffuse",
    "two_way_direct_w_m2_nm",
    "two_way_sky_w_m2_sr_nm",
)


def _base(sun_zenith_deg: float = 60.0) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=sun_zenith_deg,
        solar_azimuth_deg=SUN_AZIMUTH_DEG,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
        sensor_altitude_m=3000.0,
    )


@pytest.fixture(scope="module")
def lattice() -> dict[ViewNode, AtmosphereTables]:
    return BACKEND.compute_views(STATE, _base(), GRID, ALL_VIEW_NODES)


def _at(
    lattice: dict[ViewNode, AtmosphereTables], zenith_deg: float, relative_deg: float
) -> AtmosphereTables:
    return interpolate_tables(lattice, zenith_deg, SUN_AZIMUTH_DEG + relative_deg)


@pytest.mark.parametrize(
    ("zenith_deg", "relative_deg"),
    [(0.3, 0.0), (2.0, 100.0), (33.0, 7.0), (47.5, 179.0), (70.0, 91.0), (69.9, 180.0)],
)
def test_weights_of_a_stencil_sum_to_one_and_stay_in_the_lattice(
    zenith_deg: float, relative_deg: float
) -> None:
    stencil = view_stencil(zenith_deg, relative_deg)
    assert sum(w for _, w in stencil) == pytest.approx(1.0, rel=0, abs=1e-12)
    assert len(stencil) <= 16
    assert [node for node, _ in stencil] == sorted({node for node, _ in stencil})


def test_at_a_node_the_stencil_is_that_node() -> None:
    for node in (ViewNode(1, 0), ViewNode(7, 5), ViewNode(14, 12)):
        stencil = view_stencil(node.view_zenith_deg, node.relative_azimuth_deg)
        assert stencil == ((node, 1.0),)


def test_the_two_sides_of_the_principal_plane_take_the_same_stencil() -> None:
    assert view_stencil(23.0, 52.0) == view_stencil(23.0, -52.0)
    assert view_stencil(23.0, 52.0) == view_stencil(23.0, 308.0)


def test_at_nadir_nothing_depends_on_the_azimuth(
    lattice: dict[ViewNode, AtmosphereTables],
) -> None:
    first = _at(lattice, 0.0, 0.0)
    for relative_deg in (31.0, 90.0, 180.0, 271.0):
        other = _at(lattice, 0.0, relative_deg)
        for name in QUANTITIES:
            np.testing.assert_array_equal(getattr(other, name), getattr(first, name))


def test_a_view_is_the_geometry_of_its_tables(
    lattice: dict[ViewNode, AtmosphereTables],
) -> None:
    tables = _at(lattice, 41.0, 100.0)
    assert tables.geometry.view_zenith_deg == 41.0
    assert tables.geometry.view_azimuth_deg == SUN_AZIMUTH_DEG + 100.0


def _logs(tables: AtmosphereTables) -> np.ndarray:
    """The logarithms of the view-dependent values that are not zero for every view (the sky
    coefficient of a basis can be)."""
    values = np.concatenate([np.ravel(getattr(tables, n)) for n in QUANTITIES])
    return np.asarray(np.log(values[values > 0.0]), dtype=np.float64)


def _slope(
    lattice: dict[ViewNode, AtmosphereTables],
    zenith_deg: float,
    relative_deg: float,
    step: tuple[float, float],
) -> np.ndarray:
    """Relative change of each value per degree from this view along ``step``."""
    here = _at(lattice, zenith_deg, relative_deg)
    there = _at(lattice, zenith_deg + step[0], relative_deg + step[1])
    result: np.ndarray = (_logs(there) - _logs(here)) / math.hypot(*step)
    return result


@pytest.mark.parametrize(
    ("zenith_deg", "relative_deg", "direction"),
    [(40.0, 52.0, (1.0, 0.0)), (38.0, 45.0, (0.0, 1.0)), (60.0, 135.0, (1.0, 0.0))],
)
def test_the_first_derivative_does_not_jump_at_a_node(
    lattice: dict[ViewNode, AtmosphereTables],
    zenith_deg: float,
    relative_deg: float,
    direction: tuple[float, float],
) -> None:
    """One-sided differences from a node: they differ by the second derivative times the step,
    so their difference halves with the step (a jump would not)."""

    def mismatch(h: float) -> float:
        ahead = _slope(lattice, zenith_deg, relative_deg, (direction[0] * h, direction[1] * h))
        behind = _slope(lattice, zenith_deg, relative_deg, (-direction[0] * h, -direction[1] * h))
        return float(np.max(np.abs(ahead + behind)))

    assert mismatch(0.005) < 0.6 * mismatch(0.01) + 1e-9
    assert mismatch(0.005) < 2e-4


def test_nothing_jumps_on_the_way_through_nadir(
    lattice: dict[ViewNode, AtmosphereTables],
) -> None:
    """Zenith h at azimuth a and at a + 180 lie on either side of nadir: the slope from nadir
    towards one is minus the slope towards the other."""
    nadir = _at(lattice, 0.0, 0.0)
    for relative_deg in (0.0, 40.0, 90.0):

        def mismatch(h: float, azimuth: float = relative_deg) -> float:
            one, two = _at(lattice, h, azimuth), _at(lattice, h, azimuth + 180.0)
            apart = _logs(one) + _logs(two) - 2.0 * _logs(nadir)
            return float(np.max(np.abs(apart)) / h)

        assert mismatch(0.01) < 0.6 * mismatch(0.02) + 1e-9
        assert mismatch(0.01) < 2e-4


@pytest.mark.parametrize(
    ("zenith_deg", "relative_deg"),
    # the backscatter direction (towards the sun), the most forward one, and views between nodes
    [(60.0, 0.0), (68.0, 179.0), (2.4, 67.0), (33.7, 112.3), (52.1, 8.9), (66.4, 143.0)],
)
def test_between_nodes_the_tables_are_near_a_direct_solution(
    lattice: dict[ViewNode, AtmosphereTables], zenith_deg: float, relative_deg: float
) -> None:
    """The stated bound without gas lines is 0.5 % for every view-dependent quantity up to 70
    degrees zenith."""
    between = _at(lattice, zenith_deg, relative_deg)
    direct = BACKEND.compute(STATE, between.geometry, GRID)
    for name in QUANTITIES:
        assert getattr(between, name) == pytest.approx(getattr(direct, name), rel=5e-3, abs=0)


def test_an_opaque_wavelength_stays_opaque_and_transmittance_within_bounds(
    lattice: dict[ViewNode, AtmosphereTables],
) -> None:
    """Zeros (an opaque gas band) have no logarithm; transmittances of exactly 0 and 1 with
    cubic weights, some negative, must not leave [0, 1]."""
    changed = {}
    for node, tables in lattice.items():
        up = tables.transmittance_up.copy()
        up[0] = 0.0
        up[1] = 1.0 if node.zenith_index % 2 else 0.0
        changed[node] = dataclasses.replace(
            tables,
            transmittance_up=up,
            transmittance_up_diffuse=np.zeros_like(up),
            two_way_direct_w_m2_nm=np.zeros_like(up),
            two_way_sky_w_m2_sr_nm=np.zeros_like(tables.two_way_sky_w_m2_sr_nm),
        )
    for zenith_deg in (1.0, 7.0, 12.5, 63.0):
        tables = _at(changed, zenith_deg, 20.0)
        assert tables.transmittance_up[0] == 0.0
        assert 0.0 <= tables.transmittance_up[1] <= 1.0
        assert np.all(tables.two_way_direct_w_m2_nm == 0.0)


def test_a_view_above_70_degrees_is_refused() -> None:
    with pytest.raises(OutsideAnalyticValidityError, match="view_zenith_deg"):
        view_stencil(70.1, 0.0)
    with pytest.raises(InvalidGeometryError, match="view_zenith_deg"):
        view_stencil(-1.0, 0.0)
    with pytest.raises(InvalidGeometryError, match="relative_azimuth_deg"):
        view_stencil(1.0, math.nan)


def test_missing_nodes_and_tables_of_another_air_are_refused(
    lattice: dict[ViewNode, AtmosphereTables],
) -> None:
    with pytest.raises(InvalidGeometryError, match="nodes must hold"):
        interpolate_tables({}, 10.0, 0.0)
    node = ViewNode(2, 0)
    with pytest.raises(InvalidGeometryError, match="needs the tables of"):
        interpolate_tables({node: lattice[node]}, 12.0, SUN_AZIMUTH_DEG)
    other = dataclasses.replace(lattice[node], state=dataclasses.replace(STATE, aod_550nm=0.4))
    mixed = {**lattice, ViewNode(3, 0): other}
    with pytest.raises(InvalidGeometryError, match="not those of that node"):
        interpolate_tables(mixed, 12.0, SUN_AZIMUTH_DEG)
