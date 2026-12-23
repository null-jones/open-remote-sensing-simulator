"""WP-1.14a (ADR-0005): tables of the view lattice from one set of solves.

Oracles: the closed forms of a homogeneous layer (direct transmittance, single scattering), the
symmetry of a plane-parallel atmosphere about the principal plane, and ``compute`` called for a
node's own view, which solves and evaluates one view at a time.
"""

import importlib.util
import math
import sys
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from orss.atmosphere import (
    ALL_VIEW_NODES,
    AtmosphereState,
    AtmosphereTables,
    DiscreteOrdinatesBackend,
    SunViewGeometry,
    TableCache,
    ViewNode,
    cache_key,
    synthetic_solar_irradiance,
)
from orss.atmosphere.analytic import (
    RAYLEIGH_SECOND_MOMENT,
    aerosol_optical_depth,
    rayleigh_optical_depth,
)
from orss.atmosphere.views import VIEW_LATTICE_VERSION, view_nodes
from orss.core import SpectralGrid
from orss.errors import InvalidGeometryError, OutsideAnalyticValidityError

SUN = synthetic_solar_irradiance()
BACKEND = DiscreteOrdinatesBackend(SUN)
STATE = AtmosphereState(
    surface_pressure_hpa=1013.25,
    aod_550nm=0.5,
    angstrom_exponent=1.4,
    aerosol_single_scattering_albedo=0.82,
    aerosol_asymmetry=0.69,
)
GRID = SpectralGrid([450.0, 670.0, 1650.0])
ONE_VIEW_KEY_ON_MAIN = "59cb6b5e301602ba7b4585cc06de684b34a3ce247cb2c95f6a3d57800ebc51b1"


def geometry(altitude: float | None = None, sun_zenith: float = 30.0) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=sun_zenith,
        solar_azimuth_deg=130.0,
        view_zenith_deg=12.0,
        view_azimuth_deg=200.0,
        earth_sun_distance_au=1.01,
        sensor_altitude_m=altitude,
    )


def assert_same(one: AtmosphereTables, other: AtmosphereTables, rel: float) -> None:
    """Every array equal to ``rel``; the floor covers terms that are zero to rounding."""
    first, second = one.to_arrays(), other.to_arrays()
    assert first.keys() == second.keys()
    for name, array in first.items():
        floor = 1e-13 * float(np.max(np.abs(array), initial=0.0))
        np.testing.assert_allclose(second[name], array, rtol=rel, atol=floor, err_msg=name)


def test_lattice_is_global_and_mirrors_the_principal_plane() -> None:
    assert len(ALL_VIEW_NODES) == 16 * 15
    assert {n.view_zenith_deg for n in ALL_VIEW_NODES} == {5.0 * i for i in range(16)}
    assert {n.relative_azimuth_deg for n in ALL_VIEW_NODES} == {
        7.5,
        172.5,
        *(15.0 * i for i in range(13)),
    }
    seen = ViewNode(4, 14).geometry(geometry())
    assert (seen.view_zenith_deg, seen.view_azimuth_deg) == (20.0, 310.0)
    assert (seen.solar_zenith_deg, seen.earth_sun_distance_au) == (30.0, 1.01)


@pytest.mark.parametrize("bad", [(16, 0), (0, 15), (-1, 0), (1.0, 0)])
def test_a_node_outside_the_lattice_is_refused(bad: tuple[int, int]) -> None:
    with pytest.raises(InvalidGeometryError, match="index"):
        ViewNode(*bad)


def test_requests_without_nodes_or_geometry_are_refused() -> None:
    with pytest.raises(InvalidGeometryError, match="at least one ViewNode"):
        view_nodes([])
    with pytest.raises(InvalidGeometryError, match="SunViewGeometry"):
        BACKEND.compute_views(STATE, None, GRID, ALL_VIEW_NODES)  # type: ignore[arg-type]
    with pytest.raises(OutsideAnalyticValidityError, match="solar_zenith_deg"):
        BACKEND.compute_views(STATE, geometry(sun_zenith=75.0), GRID, ALL_VIEW_NODES)


def test_upward_transmittance_is_the_slant_path_through_the_column() -> None:
    wavelength = GRID.wavelength_nm
    tau = rayleigh_optical_depth(wavelength, 1013.25) + aerosol_optical_depth(wavelength, 0.5, 1.4)
    for node, tables in BACKEND.compute_views(STATE, geometry(), GRID, ALL_VIEW_NODES).items():
        expected = np.exp(-tau / math.cos(math.radians(node.view_zenith_deg)))
        np.testing.assert_allclose(tables.transmittance_up, expected, rtol=1e-12, atol=0)


def test_a_thin_layer_scatters_once_into_every_node() -> None:
    """Molecules alone at 2200 nm (tau about 2e-4). Second-order scattering is of the order of
    ``tau / mu``, under 1e-3 at 75 degrees, hence ``rel=2e-3``."""
    state = replace_state(aod_550nm=0.0, surface_pressure_hpa=500.0)
    grid = SpectralGrid([2200.0, 2201.0])
    tau = rayleigh_optical_depth(grid.wavelength_nm, 500.0)
    base = geometry()
    mu0 = base.cos_solar_zenith
    irradiance = SUN.on_grid(grid).values / base.earth_sun_distance_au**2
    for node, tables in BACKEND.compute_views(state, base, grid, ALL_VIEW_NODES).items():
        mu = math.cos(math.radians(node.view_zenith_deg))
        sines = math.sqrt((1 - mu**2) * (1 - mu0**2))
        # sunlight going down to the view ray going up; 180 degrees is straight back
        cos_scatter = -(mu * mu0 + sines * math.cos(math.radians(node.relative_azimuth_deg)))
        phase = 1.0 + 5.0 * RAYLEIGH_SECOND_MOMENT * 0.5 * (3.0 * cos_scatter**2 - 1.0)
        path = (
            phase
            * irradiance
            * mu0
            / (4.0 * math.pi * (mu + mu0))
            * -np.expm1(-tau * (1.0 / mu + 1.0 / mu0))
        )
        np.testing.assert_allclose(tables.path_radiance_w_m2_sr_nm, path, rtol=2e-3, atol=0)


def replace_state(**changes: float) -> AtmosphereState:
    return replace(STATE, **changes)


#: Nodes within the single view's limit of 70 degrees: nadir, the sun's own zenith on both
#: sides (the solver's awkward case), a mid angle and the limit.
CHECKED = tuple(ViewNode(*n) for n in [(0, 0), (6, 0), (6, 14), (9, 5), (14, 11)])


@pytest.mark.parametrize("altitude", [None, 3000.0, 0.0])
def test_a_node_is_what_compute_gives_for_its_view(altitude: float | None) -> None:
    base = geometry(altitude)
    views = BACKEND.compute_views(STATE, base, GRID, CHECKED)
    assert tuple(views) == CHECKED
    for node, tables in views.items():
        direct = BACKEND.compute(STATE, node.geometry(base), GRID)
        assert tables.geometry == direct.geometry
        assert tables.approximation == direct.approximation
        assert_same(direct, tables, 1e-10)


def test_the_other_side_of_the_principal_plane_is_the_same() -> None:
    base = geometry(3000.0)
    node = ViewNode(8, 5)  # 40 degrees, 60 from the sun's azimuth
    tables = BACKEND.compute_views(STATE, base, GRID, [node])[node]
    mirrored = replace(node.geometry(base), view_azimuth_deg=(130.0 - 60.0) % 360.0)
    assert_same(BACKEND.compute(STATE, mirrored, GRID), tables, 1e-12)


def test_a_node_does_not_depend_on_the_others_asked_for() -> None:
    alone = BACKEND.compute_views(STATE, geometry(3000.0), GRID, [ViewNode(9, 4)])
    together = BACKEND.compute_views(STATE, geometry(3000.0), GRID, ALL_VIEW_NODES)
    assert alone[ViewNode(9, 4)].content_hash() == together[ViewNode(9, 4)].content_hash()


def synthetic_lines() -> ModuleType:
    """``gas/synthetic.py``, loaded by path (the suite uses importlib import mode)."""
    name = "gas_synthetic_lines"
    if name not in sys.modules:
        source = Path(__file__).parent / "gas" / "synthetic.py"
        spec = importlib.util.spec_from_file_location(name, source)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def gas_backend(
    workers: int = 1, first_nm: float = 938.0, strength: float = 1.0
) -> DiscreteOrdinatesBackend:
    """Invented lines of two gases in three 2 nm cells, so that the two-way, adjacency and
    coupling products of the gas path are all non-trivial. ``strength`` scales the lines."""
    syn = synthetic_lines()
    edges = first_nm + 2.0 * np.arange(4)
    points = [syn.uniform_points(low, high, 0.5) for low, high in pairwise(edges)]
    centre = 1e7 / (first_nm + 3.0)
    lines = {
        "H2O": [syn.Line(centre, strength * 4e-23, 0.07, 0.35, 0.7, 100.0, -0.01, 18.0)],
        "O2": [syn.Line(centre + 3.0, strength * 1e-24, 0.05, 0.05, 0.7, 50.0, 0.0, 32.0)],
    }
    table = syn.build_table(edges, [p for p, _ in points], [w for _, w in points], lines)
    return DiscreteOrdinatesBackend(SUN, gas_table=table, workers=workers)


GAS_GRID = SpectralGrid([939.0, 941.0, 943.0])


@pytest.mark.parametrize("altitude", [None, 3000.0])
def test_with_gases_a_node_is_what_compute_gives(altitude: float | None) -> None:
    backend = gas_backend()
    base = geometry(altitude)
    for node, tables in backend.compute_views(STATE, base, GAS_GRID, CHECKED[1:4]).items():
        direct = backend.compute(STATE, node.geometry(base), GAS_GRID)
        assert direct.line_products is not None
        assert tables.line_products is not None
        assert np.ptp(direct.transmittance_up) > 0.01  # the lines do absorb
        assert tables.line_products.gas_absorption == direct.line_products.gas_absorption
        assert_same(direct, tables, 1e-10)


def test_with_gases_a_node_is_what_compute_gives_below_the_table_near_400_nm() -> None:
    """Below a table that starts at 399.5 nm the added cells are clear apart from ozone
    (WP-1.9e); a node takes the same cells as a single view."""
    backend = gas_backend(first_nm=399.5)
    grid = SpectralGrid([390.0, 395.0, 400.0, 403.0])
    base = geometry(3000.0)
    node = ViewNode(9, 4)
    tables = backend.compute_views(STATE, base, grid, [node])[node]
    direct = backend.compute(STATE, node.geometry(base), grid)
    assert direct.line_products is not None
    assert tables.line_products is not None
    assert "taken as clear" in direct.line_products.gas_absorption
    assert tables.line_products.gas_absorption == direct.line_products.gas_absorption
    assert_same(direct, tables, 1e-10)


def test_with_gases_a_sensor_on_the_ground_sees_through_nothing() -> None:
    """The mean of a transmittance of 1 over a cell's points rounds to just above 1."""
    base = geometry(0.0)
    backend = gas_backend()
    single = backend.compute(STATE, base, GAS_GRID)
    nodes = backend.compute_views(STATE, base, GAS_GRID, CHECKED[:3])
    for tables in (single, *nodes.values()):
        assert np.all(tables.transmittance_up <= 1.0)
        np.testing.assert_allclose(tables.transmittance_up, 1.0, rtol=1e-12, atol=0)
        assert np.all(tables.transmittance_up_diffuse == 0.0)
        assert np.all(tables.path_radiance_w_m2_sr_nm == 0.0)


def test_worker_processes_give_the_same_node_tables() -> None:
    nodes = CHECKED[1:4]
    one = gas_backend().compute_views(STATE, geometry(3000.0), GAS_GRID, nodes)
    two = gas_backend(workers=2).compute_views(STATE, geometry(3000.0), GAS_GRID, nodes)
    assert [t.content_hash() for t in one.values()] == [t.content_hash() for t in two.values()]


def test_a_node_has_its_own_cache_key() -> None:
    node = ViewNode(2, 7)  # 10 degrees, 90 from the sun
    seen = node.geometry(geometry())
    args = ("name", "1", "module.Class", STATE, seen, GRID)
    one_view = cache_key(*args)
    keys = {
        one_view,
        cache_key(*args, (VIEW_LATTICE_VERSION, 2, 3)),
        cache_key(*args, (VIEW_LATTICE_VERSION + 1, 2, 3)),
        cache_key(*args, (VIEW_LATTICE_VERSION, 3, 2)),
    }
    assert len(keys) == 4
    # the key of a single view is what it was before the lattice (computed on main at 23a36d4)
    assert one_view == ONE_VIEW_KEY_ON_MAIN


def test_table_cache_stores_a_node_apart_from_the_single_view(tmp_path: Path) -> None:
    cache = TableCache(tmp_path)
    node = ViewNode(9, 4)
    entry = (VIEW_LATTICE_VERSION, 9, 4)
    base = geometry(3000.0)
    tables = BACKEND.compute_views(STATE, base, GRID, [node])[node]
    cache.put(tables, BACKEND, entry)
    assert cache.get(BACKEND, STATE, node.geometry(base), GRID) is None
    read = cache.get(BACKEND, STATE, node.geometry(base), GRID, entry)
    assert read is not None
    assert read.content_hash() == tables.content_hash()
