"""WP-1.4o: the reflected sky between the nodes, at every wavelength.

The oracle is the discrete-ordinates solver itself, asked directly for the radiance from each
direction with twice the streams of the tables and, with gas, at every representative point.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from orss.atmosphere import _sky_fit
from orss.atmosphere import discrete_ordinates as do
from orss.atmosphere.gas import (
    GasTable,
    cell_mean,
    cell_solar_irradiance,
    cells_to_grid,
    load_gas_table,
)
from orss.atmosphere.gas_tables import covering, gas_optical_depth
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    SunViewGeometry,
)
from orss.atmosphere.points import (
    ANCHOR_DEPTHS,
    ANCHOR_SCALE_HEIGHTS_M,
    ANCHOR_WAVELENGTHS_NM,
    SKY_SHAPE_ANCHORS,
    SKY_SHAPES_WITHOUT_GASES,
)
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid

SUN = synthetic_solar_irradiance()
BACKEND = do.default_backend(SUN)
GRID = SpectralGrid(np.arange(450.0, 2201.0, 5.0))
#: the wavelengths of the criterion, nm
WAVELENGTHS_NM = (450.0, 560.0, 670.0, 865.0, 1240.0, 1640.0, 2200.0)
REAL_TABLE = Path(
    os.environ.get("ORSS_GAS_TABLE")
    or Path(__file__).parents[2] / "data" / "hitran" / "gas_table.npz"
)


def state(aod: float = 0.1) -> AtmosphereState:
    return AtmosphereState(
        surface_pressure_hpa=1013.25,
        aod_550nm=aod,
        angstrom_exponent=1.4,
        aerosol_single_scattering_albedo=0.925,
        aerosol_asymmetry=0.70,
    )


def view(sza: float = 35.0) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=sza,
        solar_azimuth_deg=0.0,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
        sensor_altitude_m=None,
    )


def directions(count: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """The zenith and directions to 60 degrees from it that are no nodes."""
    rng = np.random.default_rng(np.random.SeedSequence(1401))
    zenith = np.concatenate([[0.0], rng.uniform(0.0, 60.0, count - 1)])
    return zenith, np.concatenate([[0.0], rng.uniform(0.0, 360.0, count - 1)])


def solved_function(
    backend: do.DiscreteOrdinatesBackend,
    air: AtmosphereState,
    sun: SunViewGeometry,
    wavelength_nm: float,
    absorption: np.ndarray | None,
    streams: int = 64,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The radiance of one solve, per unit extraterrestrial, at ``(zenith.size, azimuth.size)``
    directions given as zenith angles and azimuths from the sun, degrees."""
    fine = replace(backend, streams=streams, gas_table=None)
    profile, altitude = fine._case(air, sun)
    solver = do._Solver(fine, air, sun, profile, altitude, None)
    kept: list[tuple[object, float]] = []
    original = do.pydisort

    def spy(*args: object, **kwargs: object) -> object:
        out = original(*args, **kwargs)
        if args[5] == 0.0 and args[4] == 1.0:  # the run under the sun
            kept.append((out[4], float(args[0][-1])))
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(do, "pydisort", spy)
        solver.solve(wavelength_nm, absorption, sky=False)
    radiance, bottom = kept[0]

    def function(zenith_deg: np.ndarray, azimuth_deg: np.ndarray) -> np.ndarray:
        values = radiance(  # type: ignore[operator]
            -np.cos(np.radians(zenith_deg)), bottom, np.radians(azimuth_deg)
        )
        return np.asarray(np.reshape(values, (zenith_deg.size, azimuth_deg.size)))

    return function


def solved_sky(
    backend: do.DiscreteOrdinatesBackend,
    air: AtmosphereState,
    sun: SunViewGeometry,
    wavelength_nm: float,
    absorption: np.ndarray | None,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
) -> np.ndarray:
    """The radiance of one solve towards each direction, per unit extraterrestrial."""
    function = solved_function(backend, air, sun, wavelength_nm, absorption)
    values = function(zenith_deg, azimuth_deg)
    return np.asarray(values[np.arange(zenith_deg.size), np.arange(zenith_deg.size)])


def binned_truth(
    backend: do.DiscreteOrdinatesBackend,
    air: AtmosphereState,
    sun: SunViewGeometry,
    grid: SpectralGrid,
) -> np.ndarray:
    """``(bins, grid)`` the sky averaged over the 13 by 19 folded bins that light matt
    surfaces, every point of the table solved."""
    assert backend.gas_table is not None
    plain = replace(backend, gas_table=None)
    profile, altitude = plain._case(air, sun)
    solver = do._Solver(plain, air, sun, profile, altitude, None)
    optical = gas_optical_depth(backend, air, sun, grid)
    table = covering(backend.gas_table, grid)
    centres = 0.5 * (table.cell_edges_nm[:-1] + table.cell_edges_nm[1:])
    solar = cell_solar_irradiance(table, backend.solar_1au)[optical.point_cell]
    points = np.array(
        [
            solver.solve(float(centre), depth).sky_bins.ravel()
            for centre, depth in zip(
                centres[optical.point_cell], optical.optical_depth.T, strict=True
            )
        ]
    )
    means = cell_mean(optical, (solar[:, None] * points).T)
    full = np.zeros((means.shape[0], table.n_cells))
    full[:, np.unique(optical.point_cell)] = means
    return np.asarray(cells_to_grid(table, full, grid))


def mirrored(
    tables: AtmosphereTables, index: int, zenith: np.ndarray, azimuth: np.ndarray
) -> np.ndarray:
    values = [getattr(b, "evaluate_mirror", b.evaluate)(zenith, azimuth) for b in tables.sky_bases]
    return np.asarray(tables.sky_radiance_coeff_w_m2_sr_nm[:, index] @ np.stack(values))


def gas_truth(
    backend: do.DiscreteOrdinatesBackend,
    air: AtmosphereState,
    sun: SunViewGeometry,
    grid: SpectralGrid,
    zenith: np.ndarray,
    azimuth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(directions, grid)`` sky radiance, every point of the table solved, and the
    transmittance of the gases straight down on ``grid``."""
    assert backend.gas_table is not None
    optical = gas_optical_depth(backend, air, sun, grid)
    table = covering(backend.gas_table, grid)
    centres = 0.5 * (table.cell_edges_nm[:-1] + table.cell_edges_nm[1:])
    solar = cell_solar_irradiance(table, backend.solar_1au)[optical.point_cell]
    points = np.array(
        [
            solved_sky(backend, air, sun, float(centre), depth, zenith, azimuth)
            for centre, depth in zip(
                centres[optical.point_cell], optical.optical_depth.T, strict=True
            )
        ]
    )
    used = np.unique(optical.point_cell)

    def to_grid(values: np.ndarray) -> np.ndarray:
        means = cell_mean(optical, values)
        full = np.zeros((means.shape[0], table.n_cells))
        full[:, used] = means
        return np.asarray(cells_to_grid(table, full, grid))

    radiance = to_grid((solar[:, None] * points).T)
    through = np.exp(-optical.optical_depth.sum(axis=0))[None, :]
    return radiance, to_grid(through)[0] / to_grid(np.ones_like(through))[0]


def synthetic_lines() -> ModuleType:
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


def made_up_table(wavelength_nm: float, strength: float = 1.0) -> GasTable:
    """Invented lines of two gases in three 2 nm cells about ``wavelength_nm``; at strength 1
    they pass about nine tenths of the light in the middle cell."""
    syn = synthetic_lines()
    edges = wavelength_nm - 3.0 + 2.0 * np.arange(4)
    points = [syn.uniform_points(low, high, 0.5) for low, high in pairwise(edges)]
    centre = 1e7 / wavelength_nm
    # about 1 nm wide, so that the lines absorb across the middle bin at every wavelength
    width = centre / wavelength_nm
    lines = {
        "H2O": [syn.Line(centre, strength * 7e-24 * width, width, width, 0.7, 100.0, 0.0, 18.0)],
        "O2": [
            syn.Line(centre + width, strength * 3.5e-26 * width, width, width, 0.7, 50.0, 0.0, 32.0)
        ],
    }
    table = syn.build_table(edges, [p for p, _ in points], [w for _, w in points], lines)
    assert isinstance(table, GasTable)
    return table


# -- against the solver --------------------------------------------------------------------------

#: Bounds loosened for the wall rows of the fit, each for one test state and wavelength, as
#: ``(bound, today)``. The walls gain far more there than the mirrored sky loses; ``today`` is
#: the same test's error with the sky of integrate/sixth (fef33cd1) before this work, and the
#: new sky has to stay nearer to the solver than that. A bound comes from cases other than the
#: test's own, the worst mirrored error over an independent reviewer's random states and sun
#: sweep and a third comparison of the branch, in the wavelength range and transmittance,
#: rounded up:
#: 1500 to 1750 nm outside bands: 6.1 %, so 7 %;
#: 900 to 1000 nm (transmittance over 0.6): 8.1 %, so 9 %;
#: 2050 to 2450 nm outside bands: 11.5 % (the sweep, sun 70, AOD 0.05), so 12 %.
#: Below 1000 nm two states only: 560 nm was 2.87 % before the rows, 3.47 % with them and
#: 3.77 % today; 412 nm was 4.22 %, 4.56 % and 19.9 %.
#: A state is (kind, sun zenith, AOD, nm).
LOOSENED: dict[tuple[str, float, float, float], tuple[float, float]] = {
    ("made", 35.0, 0.1, 1640.0): (0.07, 0.3779),
    ("made", 35.0, 0.1, 2200.0): (0.12, 0.4766),
    ("real", 20.0, 0.1, 2200.0): (0.12, 0.2189),
    ("real", 35.0, 0.1, 2200.0): (0.12, 0.5235),
    ("real", 60.0, 0.1, 1640.0): (0.07, 0.8725),
    ("real", 60.0, 0.1, 2200.0): (0.12, 1.1227),
    ("real", 60.0, 0.6, 2200.0): (0.12, 0.6806),
    ("real", 70.0, 0.1, 560.0): (0.04, 0.0377),
    ("real", 70.0, 0.1, 1640.0): (0.07, 1.0480),
    ("real", 70.0, 0.1, 2200.0): (0.12, 1.3835),
    ("real", 70.0, 0.6, 2200.0): (0.12, 0.8415),
    ("seen", 45.0, 0.3, 2350.0): (0.12, 0.4503),
    ("seen", 70.0, 0.3, 412.0): (0.05, 0.1988),
    ("seen", 70.0, 0.3, 940.0): (0.09, 0.1350),
    ("seen", 70.0, 0.3, 2350.0): (0.12, 0.8702),
}


def check_sky(key: tuple[str, float, float, float], error: float, bound: float) -> None:
    """``error`` is within ``bound``, or within the loosened one of :data:`LOOSENED` and then
    nearer than today's sky as well."""
    if key in LOOSENED:
        bound, today = LOOSENED[key]
        assert error < today, (key, error, today)
    assert error < bound, (key, error)


@pytest.mark.parametrize(("sza", "aod"), [(35.0, 0.1), (70.0, 0.6)])
def test_wp14o_sky_without_a_gas_table_matches_an_independent_solve(sza: float, aod: float) -> None:
    """Criterion 1 without gas: within 3 % to 60 degrees."""
    tables = BACKEND.compute(state(aod), view(sza), GRID)
    zenith, azimuth = directions()
    worst = {}
    for wavelength in WAVELENGTHS_NM:
        i = int(np.argmin(np.abs(GRID.wavelength_nm - wavelength)))
        truth = solved_sky(BACKEND, state(aod), view(sza), wavelength, None, zenith, azimuth)
        found = mirrored(tables, i, zenith, azimuth) / tables.solar_irradiance_toa_w_m2_nm[i]
        worst[wavelength] = float(np.abs(found / truth - 1.0).max())
    assert max(worst.values()) < 0.03, worst


def _made_up_errors(wavelength: float, strength: float) -> tuple[float, float]:
    """The worst error to 60 degrees with a made-up table, and the gases' transmittance."""
    backend = replace(BACKEND, gas_table=made_up_table(wavelength, strength))
    grid = SpectralGrid([wavelength - 1.0, wavelength, wavelength + 1.0])
    zenith, azimuth = directions(60)
    tables = backend.compute(state(), view(), grid)
    truth, through = gas_truth(backend, state(), view(), grid, zenith, azimuth)
    found = mirrored(tables, 1, zenith, azimuth)
    return float(np.abs(found / truth[:, 1] - 1.0).max()), float(through[1])


@pytest.mark.parametrize("wavelength", WAVELENGTHS_NM)
def test_wp14o_sky_with_a_made_up_gas_table_matches_an_independent_solve(
    wavelength: float,
) -> None:
    """Criterion 1 with gas, in the default run. Lines that take a tenth of the light at every
    point cost more than a real band does: 5.0 % at 450 nm, 3.6 % at 1640 and 4.1 % at 2200,
    under 3 % at the other four."""
    error, through = _made_up_errors(wavelength, 1.0)
    assert 0.7 < through < 0.97, through
    bound = {450.0: 0.055, 560.0: 0.035}.get(wavelength, 0.03)
    check_sky(("made", 35.0, 0.1, wavelength), error, bound)


@pytest.mark.parametrize("wavelength", [450.0, 1640.0])
def test_wp14o_where_every_point_absorbs_alike_the_error_stays_within_13_percent(
    wavelength: float,
) -> None:
    """A hard case: about half the light absorbed, at every point to a like degree, which no
    band of a real table does. Measured: 10 % at 450 nm, 6 % at 1640."""
    error, through = _made_up_errors(wavelength, 6.0)
    assert through < 0.6
    assert error < 0.13


@pytest.mark.external
@pytest.mark.skipif(not REAL_TABLE.is_file(), reason="no gas table built here")
@pytest.mark.parametrize("wavelength", WAVELENGTHS_NM)
@pytest.mark.parametrize("aod", [0.1, 0.6])
@pytest.mark.parametrize("sza", [20.0, 35.0, 60.0, 70.0])
def test_wp14o_sky_with_the_real_gas_table_matches_an_independent_solve(
    sza: float, aod: float, wavelength: float
) -> None:
    """Criterion 1 with the real table: within 3 % to 60 degrees, but for the states of
    :data:`LOOSENED` (up to 10 % at 2200 nm with a low sun). Every wavelength of the criterion
    is outside the deep bands (transmittance above 5 %)."""
    backend = replace(BACKEND, gas_table=load_gas_table(REAL_TABLE))
    zenith, azimuth = directions()
    grid = SpectralGrid([wavelength - 1.0, wavelength, wavelength + 1.0])
    tables = backend.compute(state(aod), view(sza), grid)
    truth, through = gas_truth(backend, state(aod), view(sza), grid, zenith, azimuth)
    assert through[1] > 0.05
    found = mirrored(tables, 1, zenith, azimuth)
    error = float(np.abs(found / truth[:, 1] - 1.0).max())
    check_sky(("real", sza, aod, wavelength), error, 0.03)


#: The first cases that had no say in the choice of the eight shapes, nm. The two shapes of
#: deep absorption were added after them, so they count as seen.
HELD_OUT_NM = (412.0, 490.0, 610.0, 740.0, 762.0, 780.0, 940.0, 1020.0, 1130.0)
HELD_OUT_INFRARED_NM = (1300.0, 1550.0, 1700.0, 2100.0, 2350.0)


@pytest.mark.parametrize(("sza", "aod"), [(45.0, 0.3), (70.0, 0.02)])
def test_wp14o_seen_wavelengths_without_a_gas_table(sza: float, aod: float) -> None:
    """Measured: at most 3.0 %."""
    held = HELD_OUT_NM + HELD_OUT_INFRARED_NM
    grid = SpectralGrid(np.arange(400.0, 2401.0, 2.0))
    tables = BACKEND.compute(state(aod), view(sza), grid)
    zenith, azimuth = directions()
    worst = {}
    for wavelength in held:
        i = int(np.argmin(np.abs(grid.wavelength_nm - wavelength)))
        truth = solved_sky(
            BACKEND, state(aod), view(sza), float(grid.wavelength_nm[i]), None, zenith, azimuth
        )
        found = mirrored(tables, i, zenith, azimuth) / tables.solar_irradiance_toa_w_m2_nm[i]
        worst[wavelength] = float(np.abs(found / truth - 1.0).max())
    assert max(worst.values()) < 0.035, worst


@pytest.mark.external
@pytest.mark.skipif(not REAL_TABLE.is_file(), reason="no gas table built here")
@pytest.mark.parametrize("wavelength", HELD_OUT_NM + HELD_OUT_INFRARED_NM)
@pytest.mark.parametrize(("sza", "aod"), [(0.0, 0.02), (45.0, 0.3), (70.0, 0.3)])
def test_wp14o_seen_wavelengths_and_the_1130_nm_band_with_the_real_table(
    sza: float, aod: float, wavelength: float
) -> None:
    """Measured to 60 degrees: at most 4.5 %, and 8 % at 1130 nm, where the gases pass a
    fifth of the light, but for the states of :data:`LOOSENED` (up to 9.5 % at 2350 nm) and
    one case: with the sun at 70 degrees 1130 nm is 29 %.

    That one is a known limit, accepted: the two shapes of deep absorption, without which
    walls inside gas bands are lit up to half wrong, fit the sky of this band at a low sun
    badly (eight shapes: 10 %). No one list of shapes does both."""
    if wavelength == 2350.0 and aod < 0.1:
        pytest.skip("the sky is under a hundredth of its near-infrared brightness")
    backend = replace(BACKEND, gas_table=load_gas_table(REAL_TABLE))
    zenith, azimuth = directions()
    grid = SpectralGrid([wavelength - 1.0, wavelength, wavelength + 1.0])
    tables = backend.compute(state(aod), view(sza), grid)
    truth, through = gas_truth(backend, state(aod), view(sza), grid, zenith, azimuth)
    assert through[1] > 0.05
    found = mirrored(tables, 1, zenith, azimuth)
    error = float(np.abs(found / truth[:, 1] - 1.0).max())
    bound = 0.045
    if wavelength == 1130.0:
        bound = 0.35 if sza == 70.0 else 0.15
    check_sky(("seen", sza, aod, wavelength), error, bound)


# -- the light on walls --------------------------------------------------------------------------

#: the azimuths from the sun that the walls of the check face, degrees: the last two are turned
#: away from it and get no direct sun
WALL_FACING_DEG = (0.0, 135.0, 180.0)


def wall_quadrature() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(zenith, azimuth, weights)``: Gauss points over the upper hemisphere and the weights
    ``(walls, zenith, azimuth)`` giving the irradiance of each wall from a sky that is
    symmetric about the sun's vertical plane, so that azimuth runs from 0 to 180 degrees."""

    def composite(edges: np.ndarray, points: int) -> tuple[np.ndarray, np.ndarray]:
        x, w = np.polynomial.legendre.leggauss(points)
        half = 0.5 * np.diff(edges)
        middle = edges[:-1] + half
        return (middle[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()

    zenith, zenith_w = composite(np.radians([0, 15, 30, 45, 60, 75, 85, 90.0]), 7)
    azimuth, azimuth_w = composite(np.radians(np.arange(0.0, 181.0, 22.5)), 5)
    facing = np.stack(
        [
            (np.clip(np.cos(azimuth - a), 0.0, None) + np.clip(np.cos(-azimuth - a), 0.0, None))
            * azimuth_w
            for a in np.radians(WALL_FACING_DEG)
        ]
    )
    weights = np.einsum("t,ap->atp", zenith_w * np.sin(zenith) ** 2, facing)
    return np.degrees(zenith), np.degrees(azimuth), weights


def wall_bin_weights() -> np.ndarray:
    """``(walls, 13 * 19)``: the same irradiance from the folded bins of a matt sky."""
    edges = np.radians(_sky_fit.SKY_ZENITH_EDGES_DEG)
    up = np.diff(edges / 2.0 - np.sin(2.0 * edges) / 4.0)  # integral of sin^2
    fine = (np.arange(3600) + 0.5) / 10.0 - 5.0  # bin 0 is centred on azimuth 0
    rows = []
    for a in WALL_FACING_DEG:
        clipped = np.clip(np.cos(np.radians(fine - a)), 0.0, None) * math.radians(0.1)
        full = np.outer(up, clipped.reshape(36, 100).sum(axis=1))
        rows.append(_sky_fit._fold(full).ravel())
    return np.stack(rows)


def wall_errors(
    backend: do.DiscreteOrdinatesBackend,
    air: AtmosphereState,
    sun: SunViewGeometry,
    wavelength_nm: float,
) -> tuple[np.ndarray, float]:
    """The signed error of the sky light on each wall of :data:`WALL_FACING_DEG`, as a share
    of the sky and direct sun it receives, against the solver with 32 streams at every point
    of the table, and the transmittance of the gases straight down."""
    assert backend.gas_table is not None
    grid = SpectralGrid([wavelength_nm - 1.0, wavelength_nm, wavelength_nm + 1.0])
    tables = backend.compute(air, sun, grid)
    zenith, azimuth, weights = wall_quadrature()
    optical = gas_optical_depth(backend, air, sun, grid)
    table = covering(backend.gas_table, grid)
    centres = 0.5 * (table.cell_edges_nm[:-1] + table.cell_edges_nm[1:])
    solar = cell_solar_irradiance(table, backend.solar_1au)[optical.point_cell]
    points = np.array(
        [
            np.einsum(
                "atp,tp->a",
                weights,
                solved_function(backend, air, sun, float(centre), depth, streams=32)(
                    zenith, azimuth
                ),
            )
            for centre, depth in zip(
                centres[optical.point_cell], optical.optical_depth.T, strict=True
            )
        ]
    )

    def to_grid(values: np.ndarray) -> np.ndarray:
        means = cell_mean(optical, values)
        full = np.zeros((means.shape[0], table.n_cells))
        full[:, np.unique(optical.point_cell)] = means
        return np.asarray(cells_to_grid(table, full, grid))[:, 1]

    truth = to_grid((solar[:, None] * points).T)
    through = np.exp(-optical.optical_depth.sum(axis=0))[None, :]
    fitted = tables.sky_radiance_coeff_w_m2_sr_nm[:, 1] @ np.stack(
        [
            np.broadcast_to(getattr(b, "table", 1.0), (13, 36))[:, :19].ravel()
            for b in tables.sky_bases
        ]
    )
    towards = np.cos(np.radians(WALL_FACING_DEG)) * math.sin(math.radians(sun.solar_zenith_deg))
    total = truth + np.clip(towards, 0.0, None) * tables.direct_irradiance_normal_w_m2_nm[1]
    error = (wall_bin_weights() @ fitted - truth) / total
    return error, float(to_grid(through)[0] / to_grid(np.ones_like(through))[0])


def _check_walls(table: GasTable, sza: float, wavelength: float, shaded_bound: float) -> None:
    error, through = wall_errors(
        replace(BACKEND, gas_table=table), state(0.05), view(sza), wavelength
    )
    assert 0.6 < through < 0.85, through  # partly absorbed, which is what the rows are for
    assert abs(error[0]) < 0.005, error  # the wall facing the sun
    assert np.abs(error[1:]).max() < shaded_bound, error


@pytest.mark.parametrize("sza", [35.0, 60.0])
@pytest.mark.parametrize("wavelength", [720.0, 940.0])
def test_wp14o_light_on_walls_in_clear_air_matches_the_solver(
    wavelength: float, sza: float
) -> None:
    """Walls facing the sun and turned from it, in clear air (AOD 0.05), where a made-up table
    lets two thirds of the light through. Without the wall rows of the fit the walls turned
    away are 16 to 22 % too bright; with them they are within 5.1 % and the sunlit wall within
    0.1 %. The bounds leave room for other linear algebra libraries."""
    _check_walls(made_up_table(wavelength, 3.0), sza, wavelength, 0.07)


@pytest.mark.external
@pytest.mark.skipif(not REAL_TABLE.is_file(), reason="no gas table built here")
@pytest.mark.parametrize("sza", [35.0, 60.0])
@pytest.mark.parametrize("wavelength", [720.0, 940.0])
def test_wp14o_light_on_walls_in_clear_air_with_the_real_table(
    wavelength: float, sza: float
) -> None:
    """The same with the real table, which passes 80 % at 720 nm and 68 % at 940. Measured:
    turned from the sun within 4.4 %, without the wall rows 11 to 18 %."""
    _check_walls(load_gas_table(REAL_TABLE), sza, wavelength, 0.06)


def test_wp14o_walls_in_deep_absorption_are_held_by_the_deep_shapes() -> None:
    """Made-up lines that pass 3 % at 2200 nm, sun 20 degrees: the walls turned from the sun are
    within 4.1 % of all their light. With the two deepest shapes of the list one absorption
    depth shallower they are 15 to 19 % out."""
    backend = replace(BACKEND, gas_table=made_up_table(2200.0, 30.0))
    error, through = wall_errors(backend, state(0.05), view(20.0), 2200.0)
    assert through < 0.1
    assert np.abs(error[1:]).max() < 0.08, error


def test_wp14o_the_first_shape_alone_is_the_clear_near_infrared_sky() -> None:
    """With one shape, the first of the list, 2200 nm is 4.0 % out to 60 degrees; with a first
    anchor one step to shorter wavelengths, which the whole list hides, it is 10 %."""
    backend = replace(BACKEND, sky_shapes=1)
    zenith, azimuth = directions()
    grid = SpectralGrid([2199.0, 2200.0, 2201.0])
    tables = backend.compute(state(), view(), grid)
    truth = solved_sky(backend, state(), view(), 2200.0, None, zenith, azimuth)
    found = mirrored(tables, 1, zenith, azimuth) / tables.solar_irradiance_toa_w_m2_nm[1]
    assert np.abs(found / truth - 1.0).max() < 0.065


# -- cases drawn before they were run ----------------------------------------------------------
#
# 18 states and 21 wavelengths drawn from SeedSequence(2026122401), written down, then run once
# against 64 streams; these are four of the states. They count as seen from that run on. Each
# error below is pinned on both sides, to 15 % of itself, so that a change of the list or of the
# fit that moves it, either way, is seen; the margin is for other linear algebra libraries.

#: name: (sun zenith, AOD, Angstrom, albedo, asymmetry, hPa, sensor m, water cm, ozone DU,
#: gas profile)
DRAWN = {
    "clear": (46.4, 0.030, 0.3, 0.99, 0.706, 937.0, None, 4.18, 322.0, "us_standard_1976"),
    "hazy": (48.5, 0.640, 0.3, 0.99, 0.750, 996.9, None, 4.13, 341.0, "midlatitude_summer"),
    "peaked": (7.6, 0.678, 0.3, 0.99, 0.850, 800.7, 2164.0, 2.79, 386.0, "tropical"),
    "desert": (50.7, 0.117, 0.2, 0.945, 0.850, 1020.6, 2568.0, 3.74, 393.0, "tropical"),
}


#: (state, wavelength in nm): the worst error to 60 degrees, a fraction
MEASURED_WITHOUT_GAS = {
    ("clear", 666.0): 0.0133,
    ("peaked", 2213.0): 0.0411,
}
#: the same with the real gas table, which also passes 1453 nm, the hole
MEASURED_WITH_GAS = {
    ("hazy", 951.0): 0.0508,
    ("desert", 951.0): 0.0626,
    ("clear", 1453.0): 0.282,
    ("desert", 1453.0): 0.461,
    ("hazy", 1453.0): 0.225,
}


#: (state, wavelength): the worst error of the light on walls and canyons, a fraction of all
#: they receive; measured, pinned like the sky's
MEASURED_WALLS = {
    ("hazy", 951.0): 0.0184,
    ("desert", 951.0): 0.0609,
    ("clear", 1453.0): 0.0946,
    ("desert", 1453.0): 0.1716,
    ("hazy", 1453.0): 0.0749,
}
#: the sky's error of the same states with the sky of integrate/sixth (fef33cd1) before this work
DRAWN_TODAY = {
    ("hazy", 951.0): 0.0566,
    ("desert", 951.0): 0.1515,
    ("clear", 1453.0): 0.9698,
    ("desert", 1453.0): 0.9074,
    ("hazy", 1453.0): 0.1948,
}


def drawn(
    name: str, gas: GasTable | None = None
) -> tuple[do.DiscreteOrdinatesBackend, AtmosphereState, SunViewGeometry]:
    sza, aod, angstrom, albedo, asymmetry, pressure, altitude, water, ozone, profile = DRAWN[name]
    backend = BACKEND
    if gas is not None:
        backend = replace(
            backend, gas_table=gas, water_vapour_cm=water, ozone_du=ozone, gas_profile=profile
        )
    air = AtmosphereState(
        surface_pressure_hpa=pressure,
        aod_550nm=aod,
        angstrom_exponent=angstrom,
        aerosol_single_scattering_albedo=albedo,
        aerosol_asymmetry=asymmetry,
    )
    sun = replace(view(sza), sensor_altitude_m=altitude)
    return backend, air, sun


def test_wp14o_the_list_and_the_fit_are_those_the_bounds_were_measured_with() -> None:
    assert SKY_SHAPE_ANCHORS[:10] == (
        (11, 0, 0),
        (4, 0, 0),
        (6, 0, 0),
        (3, 0, 0),
        (12, 0, 0),
        (7, 3, 2),
        (8, 0, 0),
        (12, 3, 0),
        (7, 5, 2),
        (12, 5, 0),
    )
    assert (BACKEND.sky_shapes, SKY_SHAPES_WITHOUT_GASES) == (10, 8)
    assert np.array_equal(_sky_fit.FIT_ZENITH, (1, 4, 7, 10, 13, 16, 19, 22, 25))
    assert np.array_equal(_sky_fit.FIT_AZIMUTH, tuple(range(0, 57, 4)))


def drawn_error(name: str, wavelength: float) -> float:
    """The worst error to 60 degrees without a gas table."""
    backend, air, sun = drawn(name)
    grid = SpectralGrid([wavelength - 1.0, wavelength, wavelength + 1.0])
    tables = backend.compute(air, sun, grid)
    zenith, azimuth = directions()
    truth = solved_sky(backend, air, sun, wavelength, None, zenith, azimuth)
    found = mirrored(tables, 1, zenith, azimuth) / tables.solar_irradiance_toa_w_m2_nm[1]
    return float(np.abs(found / truth - 1.0).max())


@pytest.mark.parametrize(("name", "wavelength"), sorted(MEASURED_WITHOUT_GAS))
def test_wp14o_drawn_cases_without_a_gas_table(name: str, wavelength: float) -> None:
    measured = MEASURED_WITHOUT_GAS[name, wavelength]
    assert drawn_error(name, wavelength) == pytest.approx(measured, rel=0.15, abs=0)


def drawn_gas_errors(name: str, wavelength: float, table: GasTable) -> tuple[float, float, float]:
    """With the gas table: the worst error of the sky to 60 degrees, the worst error of the
    light on walls and canyons as a share of all they receive, and the gases' transmittance."""
    backend, air, sun = drawn(name, table)
    grid = SpectralGrid([wavelength - 1.0, wavelength, wavelength + 1.0])
    tables = backend.compute(air, sun, grid)
    zenith, azimuth = directions()
    truth, through = gas_truth(backend, air, sun, grid, zenith, azimuth)
    error = float(np.abs(mirrored(tables, 1, zenith, azimuth) / truth[:, 1] - 1.0).max())
    receivers = _sky_fit._receivers()
    bins = binned_truth(backend, air, sun, grid)[:, 1]
    fitted = tables.sky_radiance_coeff_w_m2_sr_nm[:, 1] @ np.stack(
        [
            np.broadcast_to(getattr(b, "table", 1.0), (13, 36))[:, :19].ravel()
            for b in tables.sky_bases
        ]
    )
    # direct sun: walls by the cosine to the sun, which is none for a wall turned from it, and
    # floors by the sun's height
    zen = math.radians(sun.solar_zenith_deg)
    towards = np.cos(np.radians([0.0, 45.0, 90.0, 135.0, 180.0])) * math.sin(zen)
    direct = np.concatenate([np.repeat(np.clip(towards, 0.0, None), 2), np.full(6, math.cos(zen))])
    total = receivers @ bins + direct * tables.direct_irradiance_normal_w_m2_nm[1]
    wall = float(np.abs(receivers @ (fitted - bins) / total).max())
    return error, wall, float(through[1])


#: The 1.4 um water vapour band, where the gases pass an eighth of the light and the sky is
#: 1 to 2 % of its near-infrared brightness: no shape of the list follows it.
HOLE_NM = 1453.0


@pytest.mark.external
@pytest.mark.skipif(not REAL_TABLE.is_file(), reason="no gas table built here")
@pytest.mark.parametrize(("name", "wavelength"), sorted(MEASURED_WITH_GAS))
def test_wp14o_drawn_cases_with_the_real_table_and_the_hole_at_1453_nm(
    name: str, wavelength: float
) -> None:
    measured = MEASURED_WITH_GAS[name, wavelength]
    error, wall, through = drawn_gas_errors(name, wavelength, load_gas_table(REAL_TABLE))
    if wavelength == HOLE_NM:
        assert through < 0.2
    assert error == pytest.approx(measured, rel=0.15, abs=0)
    assert wall == pytest.approx(MEASURED_WALLS[name, wavelength], rel=0.15, abs=0)
    # in the hole the hazy state is farther from the solver than today's sky (23 against 19 %)
    if (name, wavelength) != ("hazy", HOLE_NM):
        assert error < DRAWN_TODAY[name, wavelength]


# -- nothing depends on what is asked for --------------------------------------------------------


def test_wp14o_three_bands_and_two_hundred_have_the_same_shapes() -> None:
    """Criterion 2, without gas. The coefficients are splined between the wavelengths solved,
    so they agree to the spline's error, far inside the 3 % of the sky itself."""
    few = SpectralGrid([864.0, 865.0, 866.0])
    many = SpectralGrid([*np.arange(400.0, 2400.0, 10.0).tolist(), 2400.0])
    many = SpectralGrid(np.union1d(many.wavelength_nm, [865.0]))
    assert many.wavelength_nm.size > 200
    a = BACKEND.compute(state(), view(), few)
    b = BACKEND.compute(state(), view(), many)
    assert a.sky_bases == b.sky_bases
    i = int(np.flatnonzero(many.wavelength_nm == 865.0)[0])
    zenith, azimuth = directions()
    assert mirrored(a, 1, zenith, azimuth) == pytest.approx(
        mirrored(b, i, zenith, azimuth), rel=5e-3, abs=0
    )


def test_wp14o_with_gas_neither_the_request_nor_the_workers_change_a_wavelength() -> None:
    """Criterion 2 with gas: the same shapes and, to rounding, the same coefficients."""
    backend = replace(BACKEND, gas_table=made_up_table(940.0))
    one = SpectralGrid([939.0, 940.0, 941.0])
    more = SpectralGrid([937.0, 939.0, 940.0, 941.0, 943.0])
    a = backend.compute(state(), view(), one)
    b = backend.compute(state(), view(), more)
    assert a.sky_bases == b.sky_bases
    # the end bins of a grid are as wide as their neighbour, so only the middle one is the same
    assert a.sky_radiance_coeff_w_m2_sr_nm[:, 1] == pytest.approx(
        b.sky_radiance_coeff_w_m2_sr_nm[:, 2], rel=1e-9, abs=1e-12
    )
    spread = replace(backend, workers=2).compute(state(), view(), one)
    assert spread.sky_bases == a.sky_bases
    assert spread.sky_radiance_coeff_w_m2_sr_nm == pytest.approx(
        a.sky_radiance_coeff_w_m2_sr_nm, rel=1e-9, abs=1e-12
    )


def test_wp14o_fewer_shapes_are_the_first_of_the_list() -> None:
    grid = SpectralGrid([560.0, 865.0])
    default = BACKEND.compute(state(), view(), grid)
    three = replace(BACKEND, sky_shapes=3).compute(state(), view(), grid)
    assert three.sky_bases[:4] == default.sky_bases[:4]
    assert three.sky_bases[4:] == default.sky_bases[-4:]  # the ground-lit shapes (WP-1.4p)


def test_wp14o_ten_shapes_with_a_gas_table_and_eight_without() -> None:
    """The two shapes of deep absorption are for gases only."""
    grid = SpectralGrid([939.0, 941.0])
    # and four more for the light the ground throws back (WP-1.4p)
    assert len(BACKEND.compute(state(), view(), grid).sky_bases) == 1 + 8 + 4
    with_gas = replace(BACKEND, gas_table=made_up_table(940.0)).compute(state(), view(), grid)
    assert len(with_gas.sky_bases) == 1 + 10 + 4


def test_wp14o_the_list_names_anchors_and_names_each_once() -> None:
    assert len(set(SKY_SHAPE_ANCHORS)) == len(SKY_SHAPE_ANCHORS) == 12
    for p, q, r in SKY_SHAPE_ANCHORS:
        assert 0 <= p < len(ANCHOR_WAVELENGTHS_NM)
        assert 0 <= q < len(ANCHOR_DEPTHS)
        assert 0 <= r < len(ANCHOR_SCALE_HEIGHTS_M)
        assert q > 0 or r == 0  # without absorption the profiles are one anchor


# -- the diffuse irradiance ----------------------------------------------------------------------


def test_wp14o_the_diffuse_irradiance_is_the_solvers() -> None:
    """Criterion 4: the shapes' coefficients times pi sum to what the solver gives."""
    wavelengths = np.array(WAVELENGTHS_NM)
    layers = BACKEND.layer_boundaries_m(state(), view()).size - 1
    points = BACKEND.solve_points(state(), view(), wavelengths, np.zeros((7, layers)))
    assert math.pi * points.sky_coeff.sum(axis=0) == pytest.approx(
        points.diffuse_irradiance, rel=1e-12, abs=0
    )
    tables = BACKEND.compute(state(), view(), SpectralGrid(wavelengths))
    solver = do._Solver(BACKEND, state(), view(), *BACKEND._case(state(), view()), None)
    expected = [solver.solve(float(w), sky=False).diffuse_irradiance for w in wavelengths]
    found = math.pi * tables.sky_radiance_coeff_w_m2_sr_nm.sum(axis=0)
    assert found / tables.solar_irradiance_toa_w_m2_nm == pytest.approx(expected, rel=1e-12, abs=0)
